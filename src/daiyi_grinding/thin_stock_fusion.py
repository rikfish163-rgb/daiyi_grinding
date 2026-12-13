"""Combine thin-stock image probabilities only where independent RGB-D samples correspond."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .company_evaluation import save_evaluation
from .learned_defects import file_sha256
from .thin_stock_detector import (
    ThinStockDetector,
    candidate_points,
    filtered_mask,
    load_frame,
    valid_depth,
)


def fuse_measured(anchor, probability, others):
    """Fuse other views on measured anchor pixels, with z-occlusion and resolution weighting.

    Each element of others is (frame, foreground probability, eligible). The
    correspondence tolerance is optical depth in metres, never a workpiece tolerance.
    """
    valid = valid_depth(anchor.depth)
    yy, xx = np.nonzero(valid)
    z = anchor.depth[yy, xx].astype(np.float32)
    p = probability[yy, xx].astype(np.float32)
    if not len(z):
        return np.zeros_like(probability), 0
    rays = np.column_stack(
        (
            (xx - anchor.K[0, 2]) * z / anchor.K[0, 0],
            (yy - anchor.K[1, 2]) * z / anchor.K[1, 1],
            z,
        )
    ).astype(np.float32)
    weight_sum = np.zeros_like(z)
    weighted = np.zeros_like(z)
    for frame, other, eligible in others:
        if not eligible:
            continue
        if (
            anchor.instance
            and frame.instance
            and anchor.instance != frame.instance
        ):
            raise ValueError(
                "Multi-view scans belong to different workpiece instances"
            )
        same = (
            anchor.depth.shape == frame.depth.shape
            and np.array_equal(anchor.K, frame.K)
            and np.allclose(anchor.pose, frame.pose, rtol=0, atol=1e-10)
        )
        if same:
            ix = xx
            iy = yy
            expected = z
            inside = np.ones(z.shape, bool)
        else:
            rotation = frame.pose[:3, :3].T @ anchor.pose[:3, :3]
            offset = frame.pose[:3, :3].T @ (
                anchor.pose[:3, 3] - frame.pose[:3, 3]
            )
            xyz = rays @ rotation.astype(np.float32).T + offset.astype(
                np.float32
            )
            expected = xyz[:, 2]
            safe = np.where(expected > 0.03, expected, 1.0)
            ix = np.rint(
                frame.K[0, 0] * xyz[:, 0] / safe + frame.K[0, 2]
            ).astype(np.int32)
            iy = np.rint(
                frame.K[1, 1] * xyz[:, 1] / safe + frame.K[1, 2]
            ).astype(np.int32)
            h, w = frame.depth.shape
            inside = (
                (expected > 0.05) & (ix >= 0) & (iy >= 0) & (ix < w) & (iy < h)
            )
            ix = np.clip(ix, 0, w - 1)
            iy = np.clip(iy, 0, h - 1)
        measured = frame.depth[iy, ix]
        tol = 0.0015 + 0.001 * np.maximum(expected, 0.0)
        agrees = (
            inside
            & valid_depth(measured)
            & (np.abs(measured - expected) <= tol)
        )
        # Downweight overview pixels when transferring evidence to a close-up.
        weight = (
            np.clip(
                (frame.K[0, 0] / anchor.K[0, 0])
                * z
                / np.maximum(expected, 0.05),
                0.15,
                1.6,
            )
            ** 2
        )
        weight = np.where(agrees, weight, 0).astype(np.float32)
        weight_sum += weight
        weighted += other[iy, ix] * weight
    out = np.zeros_like(probability, dtype=np.float32)
    out[yy, xx] = (p + weighted) / (1 + weight_sum)
    return out, int(np.count_nonzero(weight_sum))


def fuse_scan_views(frames, probabilities, eligible):
    results = []
    supported = []
    for i, (frame, prob) in enumerate(zip(frames, probabilities, strict=True)):
        if not eligible[i]:
            results.append(np.zeros_like(prob))
            supported.append(0)
            continue
        value, count = fuse_measured(
            frame,
            prob,
            [
                (f, p, ok)
                for j, (f, p, ok) in enumerate(
                    zip(frames, probabilities, eligible, strict=True)
                )
                if j != i
            ],
        )
        results.append(value)
        supported.append(count)
    return results, supported


def choose_maps(
    mode, primary_frames, primary_probabilities, eligible, repeats=()
):
    """One or more calibrated viewpoints and optionally two independent retakes per view."""
    if mode not in ("single", "views", "repeat", "repeat_views"):
        raise ValueError("Unknown fusion mode")
    maps = list(primary_probabilities)
    coverage = [0] * len(maps)
    if mode.startswith("repeat"):
        if len(repeats) != 2:
            raise ValueError(
                "This frozen repeat policy requires exactly three measured exposures"
            )
        for i, frame in enumerate(primary_frames):
            if eligible[i]:
                other = [
                    (frames[i], probs[i], ok[i])
                    for frames, probs, ok in repeats
                ]
                maps[i], coverage[i] = fuse_measured(frame, maps[i], other)
    if mode.endswith("views"):
        maps, coverage = fuse_scan_views(primary_frames, maps, eligible)
    return maps, coverage


def register_exposure(frame, seen):
    """Reject a duplicated raw capture, including when copied to another filename."""
    digest = hashlib.sha256()
    for value in (frame.K, frame.pose, frame.depth, frame.rgb):
        digest.update(np.ascontiguousarray(value).view(np.uint8))
    identity = digest.digest()
    if identity in seen:
        raise ValueError("Repeated exposure contains a duplicate measurement")
    seen.add(identity)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--method", choices=("learned", "height"), default="learned")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--policy", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    request = json.loads(a.manifest.read_text())
    instance = request["instance"]
    revision = request["post_revision"]
    views = request["views"]
    if (
        not instance
        or not revision
        or not views
        or len({v["id"] for v in views}) != len(views)
    ):
        raise ValueError("Expected identified same-part post-grind views")
    shots = {len(v["after"]) for v in views}
    if shots not in ({1}, {3}):
        raise ValueError(
            "Provide one or three actual exposures for every viewpoint"
        )
    repeat = shots == {3}
    budget = ("three_exposures" if repeat else "one_exposure") + (
        "_multiview" if len(views) > 1 else "_singleview"
    )
    model = None
    if a.method == "learned":
        if a.checkpoint is None or a.policy is None:
            p.error(
                "Learned reinspection needs the frozen checkpoint and acquisition policy"
            )
        policy = json.loads(a.policy.read_text())
        if file_sha256(a.checkpoint) != policy["model_sha256"]:
            raise ValueError("Fusion policy and checkpoint do not match")
        choice = policy["budgets"][budget]
        model = ThinStockDetector(a.checkpoint, a.device)
    else:
        from .thin_stock_height import corroborated_masks, height_evidence

        if len(views) < 2:
            p.error(
                "Corroborated height measurements need at least two calibrated viewpoints"
            )
        choice = dict(
            mode="height_confirmed",
            threshold=0.5,
            min_area=3,
            correspondence_margin_px=2,
        )
    captures = []

    def frame(path):
        return load_frame(a.manifest.parent / path, instance)

    priors = [frame(v["before"]) for v in views]
    seen = set()
    for n in range(3 if repeat else 1):
        frames = []
        probs = []
        eligible = []
        for v, prior in zip(views, priors, strict=True):
            measurement = v["after"][n]
            if measurement["post_revision"] != revision:
                raise ValueError(
                    "Mixed post-process revisions in a fusion request"
                )
            current = frame(measurement["path"])
            register_exposure(current, seen)
            if model is not None:
                prob, status = model.probabilities(prior, current)
                usable = status["eligible"]
            else:
                metric, obs = height_evidence(prior, current)
                prob = np.where(obs.stable_reference, metric, 0)
                usable = bool((obs.stable_reference & obs.usable).any())
            frames.append(current)
            probs.append(prob)
            eligible.append(usable)
        captures.append((frames, probs, eligible))
    if model is None:
        masks = corroborated_masks(captures)
        coverage = [None] * len(masks)
    else:
        maps, coverage = choose_maps(choice["mode"], *captures[0], captures[1:])
        masks = [
            filtered_mask(prob, choice["threshold"], choice["min_area"])
            for prob in maps
        ]
    a.output.mkdir(parents=True, exist_ok=False)
    counts = []
    for i, mask in enumerate(masks):
        file = f"view_{i:02d}.png"
        Image.fromarray(mask.astype(np.uint8) * 255).save(a.output / file)
        points_file = f"view_{i:02d}_points.npz"
        np.savez_compressed(
            a.output / points_file, **candidate_points(captures[0][0][i], mask)
        )
        counts.append(
            dict(
                view_id=views[i]["id"],
                file=file,
                points_file=points_file,
                status="measured" if captures[0][2][i] else "abstain",
                candidate_pixels=int(mask.sum()),
                cross_frame_supported_pixels=coverage[i],
            )
        )
    save_evaluation(
        a.output / "result.json",
        {
            "instance": instance,
            "post_revision": revision,
            "policy": choice,
            "views": counts,
            "physical_release": False,
        },
    )


if __name__ == "__main__":
    main()
