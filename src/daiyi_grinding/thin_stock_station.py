"""Evaluate post-grind candidates on a second renderer and saved integrated ESTUN runs."""

import argparse
import collections
import dataclasses
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .company_evaluation import (
    class_prediction,
    observation_status,
    save_evaluation,
)
from .learned_defects import LearnedDetector, file_sha256
from .thin_stock_detector import (
    ThinStockDetector,
    filtered_mask,
    load_frame,
    valid_depth,
)
from .thin_stock_fusion import choose_maps
from .thin_stock_height import corroborated_masks, height_evidence
from .thin_stock_training import f1


def stress_reference(frame):
    """Fractional pixel CAD offset and a sloped axial bias in a fixed stress condition."""
    z = frame.nominal.astype(np.float32)
    v = valid_depth(z).astype(np.float32)
    transform = np.array([[1.0, 0.0, 1.25], [0.0, 1.0, -0.85]], np.float32)
    w = cv2.warpAffine(v, transform, z.shape[::-1])
    nom = cv2.warpAffine(
        np.where(v > 0, z, 0), transform, z.shape[::-1]
    ) / np.maximum(w, 0.001)
    x = np.linspace(-1, 1, z.shape[1], dtype=np.float32)
    nom += 0.00042 + x * 0.00023
    nom[w < 0.995] = np.nan
    return dataclasses.replace(frame, nominal=nom)


def _native_group(
    records, before, network, former, policy, stressed, include_old=True
):
    primary = []
    repeats = []
    old_masks = []
    guarded = []
    for shot in range(len(records)):
        frames = []
        maps = []
        height_maps = []
        stable_maps = []
        usable = []
        height_usable = []
        for row, prior in zip(records[shot], before, strict=True):
            frame = load_frame(row["current"], row["instance"])
            if stressed:
                frame = stress_reference(frame)
            pred, info = network.probabilities(prior, frame)
            metric, report = height_evidence(prior, frame)
            frames.append(frame)
            maps.append(pred)
            height_maps.append(metric)
            stable_maps.append(np.where(report.stable_reference, metric, 0.0))
            usable.append(info["eligible"])
            height_usable.append(bool(report.usable.any()))
            if shot == 0 and include_old:
                if observation_status(frame.depth, frame.nominal)["eligible"]:
                    scores = former.probabilities(
                        frame.rgb,
                        frame.depth,
                        frame.nominal,
                        frame.K.astype(np.float32),
                    )
                    old_masks.append(
                        class_prediction(scores, former.threshold) > 0
                    )
                else:
                    old_masks.append(np.zeros(frame.depth.shape, bool))
        primary.append((frames, maps, usable))
        repeats.append((frames, height_maps, height_usable))
        guarded.append((frames, stable_maps, height_usable))
    result = {}
    if include_old:
        result["original_single"] = old_masks
    if len(records) == 1:
        budgets = ("one_exposure_multiview",)
    else:
        budgets = (
            "one_exposure_singleview",
            "one_exposure_multiview",
            "three_exposures_multiview",
        )
    for budget in budgets:
        selected = policy["budgets"][budget]
        maps, _ = choose_maps(selected["mode"], *primary[0], primary[1:])
        result["learned_" + budget] = [
            filtered_mask(m, selected["threshold"], selected["min_area"])
            for m in maps
        ]
    for name, mode in (
        ("height_single", "single"),
        ("height_multiview", "repeat_views" if len(records) > 1 else "views"),
    ):
        maps, _ = choose_maps(mode, *repeats[0], repeats[1:])
        result[name] = [filtered_mask(m, 0.5, 3) for m in maps]
    result["height_confirmed"] = corroborated_masks(guarded)
    return result


def _add(c, truth, pred):
    hit = int((truth & pred).sum())
    pos = int(truth.sum())
    alarm = int(pred.sum())
    c.update(
        views=1,
        tp=hit,
        positive=pos,
        predicted=alarm,
        fp=alarm - hit,
        fn=pos - hit,
        pixels=pred.size,
        visible_views=int(pos > 0),
        hit_views=int(hit > 0),
        alarmed_views=int(alarm > 0),
    )


def run_native(source, checkpoint, former_path, policy_path, output, device):
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if output.exists():
        raise FileExistsError(output)
    data = json.loads((source / "index.json").read_text())
    groups = collections.defaultdict(dict)
    for row in data["records"]:
        groups[row["family"], row["state"]][row["view_id"], row["exposure"]] = (
            row
        )
    output.mkdir(parents=True)
    network = ThinStockDetector(checkpoint, device)
    former = LearnedDetector(former_path, device=device)
    policy = json.loads(policy_path.read_text())
    if file_sha256(checkpoint) != policy["model_sha256"]:
        raise ValueError("Policy weight mismatch")
    manifest = []
    totals = collections.defaultdict(collections.Counter)
    for (family, state), group in sorted(groups.items()):
        if state == "pre":
            continue
        before_rows = groups[family, "pre"]
        view_ids = sorted(v for v, n in group if n == 0)
        priors = [
            load_frame(
                before_rows[v, 0]["current"], before_rows[v, 0]["instance"]
            )
            for v in view_ids
        ]
        exposures = [[group[v, n] for v in view_ids] for n in range(3)]
        for condition in ("nominal", "cad_offset"):
            before = (
                [stress_reference(f) for f in priors]
                if condition == "cad_offset"
                else priors
            )
            result = _native_group(
                exposures,
                before,
                network,
                former,
                policy,
                condition == "cad_offset",
            )
            # Publish predictions before opening any post labels.
            where = output / condition / family / state
            where.mkdir(parents=True)
            for mode, masks in result.items():
                paths = []
                for row, mask in zip(exposures[0], masks, strict=True):
                    path = where / (mode + "_" + row["view_id"] + ".png")
                    Image.fromarray(mask.astype(np.uint8) * 255).save(path)
                    paths.append(path)
                for row, path in zip(exposures[0], paths, strict=True):
                    mask = np.array(Image.open(path)) > 0
                    truth = np.array(Image.open(row["label"])) > 0
                    for fam in (family, "all"):
                        _add(
                            totals["/".join((condition, mode, fam, state))],
                            truth,
                            mask,
                        )
                    manifest.append(
                        dict(
                            condition=condition,
                            method=mode,
                            family=family,
                            state=state,
                            view_id=row["view_id"],
                            file=str(path),
                            sha256=file_sha256(path),
                            tp=int((truth & mask).sum()),
                            predicted=int(mask.sum()),
                            positive=int(truth.sum()),
                            pixels=truth.size,
                        )
                    )
            print(family, state, condition, flush=True)
    result = {}
    for k, v in totals.items():
        result[k] = dict(
            v,
            f1=f1(v["tp"], v["predicted"], v["positive"]),
            recall=v["tp"] / v["positive"] if v["positive"] else None,
            precision=v["tp"] / v["predicted"] if v["predicted"] else None,
        )
    save_evaluation(
        output / "scores.json",
        dict(
            groups=result,
            primary_label_views=len(
                {
                    (r["family"], r["state"], r["view_id"])
                    for r in data["records"]
                    if r["state"] != "pre"
                }
            ),
            source_sha256=file_sha256(source / "index.json"),
            policy_sha256=file_sha256(policy_path),
            model_sha256=file_sha256(checkpoint),
            protocol="six camera angles, primary observed labels; unopened raw labels during inference. Static planted stock and moving simulated turntable only.",
        ),
    )
    save_evaluation(output / "predictions.json", manifest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("source", "checkpoint", "original", "policy", "output"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    run_native(a.source, a.checkpoint, a.original, a.policy, a.output, a.device)


if __name__ == "__main__":
    main()
