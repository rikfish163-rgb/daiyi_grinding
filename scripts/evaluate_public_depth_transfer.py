"""Test a synthetic-trained depth-only baseline on the author's 3D-ADAM release.

Fit uses only synthetic training/validation splits. Evaluation streams the
official prepared Nano archive; normalized depth does not provide metric XYZ.
"""

import argparse
import csv
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

BINS = 16


def features(depth, maximum=256):
    """Compute unit-invariant local surface contrasts without a nominal CAD."""
    size = np.asarray(depth.shape[::-1])
    scaled = tuple(
        np.maximum(1, np.rint(size * min(1, maximum / max(size)))).astype(int)
    )
    z = cv2.resize(
        depth.astype(np.float32, copy=False),
        scaled,
        interpolation=cv2.INTER_NEAREST,
    )
    good = np.isfinite(z) & (z > 0)
    if not good.any():
        return np.zeros(z.shape, dtype=np.int32), good
    lo, hi = np.percentile(z[good], [2, 98])
    denominator = max(float(hi - lo), np.finfo(np.float32).eps)
    z = np.where(good, (z - lo) / denominator, 0).astype(np.float32)
    weights = good.astype(np.float32)
    smoothed = []
    for sigma in (1.4, 3.0, 6.5):
        mass = cv2.GaussianBlur(weights, (0, 0), sigma)
        numerator = cv2.GaussianBlur(z, (0, 0), sigma)
        smoothed.append(numerator / np.maximum(mass, 1e-7))
    # Normalization removes the incompatible raw-depth scale across cameras.
    contrasts = [
        np.abs(z - smoothed[0]),
        np.abs(smoothed[0] - smoothed[1]),
        np.abs(smoothed[1] - smoothed[2]),
    ]
    code = np.zeros(z.shape, dtype=np.int32)
    for contrast in contrasts:
        level = np.minimum(
            15, np.floor(np.log1p(contrast * 300) / np.log(1.42))
        ).astype(np.int32)
        code = code * BINS + level
    return code, good


def images_for_fit(dataset, split, count):
    """Select whole synthetic cases by a stable hash, balancing source families."""
    families = defaultdict(set)
    with (dataset / (split + ".jsonl")).open() as stream:
        for line in stream:
            row = json.loads(line)
            families[row["family_id"]].add(row["case_id"])
    selected = set()
    for case_ids in families.values():
        ranked = sorted(
            case_ids,
            key=lambda k: hashlib.sha256(("20261202/" + k).encode()).digest(),
        )
        selected.update(ranked[:count])
    with (dataset / (split + ".jsonl")).open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["case_id"] in selected and row["state_id"] in {
                "pre",
                "normal",
            }:
                yield row


def score_raster(code, valid, model, depth):
    """Restore scores to sensor resolution, retaining its actual missing pixels."""
    grid = np.where(valid, model[code], 0).astype(np.uint8)
    scores = cv2.resize(
        grid, depth.shape[::-1], interpolation=cv2.INTER_NEAREST
    )
    scores[~np.isfinite(depth) | (depth <= 0)] = 0
    return scores


def curves(h):
    tp = np.cumsum(h[1, ::-1], dtype=np.int64)[::-1]
    fp = np.cumsum(h[0, ::-1], dtype=np.int64)[::-1]
    positives = int(h[1].sum())
    recall = tp / max(positives, 1)
    precision = np.divide(
        tp, tp + fp, out=np.zeros(256, dtype=float), where=tp + fp > 0
    )
    f1 = np.divide(
        2 * tp,
        positives + tp + fp,
        out=np.zeros(256, dtype=float),
        where=positives + tp + fp > 0,
    )
    ap = (
        float(np.sum((recall - np.r_[recall[1:], 0]) * precision))
        if positives
        else None
    )
    return tp, fp, f1, ap


def scored_counts(hist, threshold):
    tp, fp, f1, ap = curves(hist)
    pos, neg = int(hist[1].sum()), int(hist[0].sum())
    return dict(
        tp=int(tp[threshold]),
        fp=int(fp[threshold]),
        fn=pos - int(tp[threshold]),
        tn=neg - int(fp[threshold]),
        f1=float(f1[threshold]) if pos or fp[threshold] else None,
        precision=float(tp[threshold] / (tp[threshold] + fp[threshold]))
        if tp[threshold] + fp[threshold]
        else None,
        recall=float(tp[threshold] / pos) if pos else None,
        false_positive_pixel_fraction=float(fp[threshold] / neg)
        if neg
        else None,
        pixel_ap=ap,
    )


def histogram(scores, labels):
    return np.bincount(
        scores.ravel().astype(np.int32) + 256 * labels.ravel().astype(np.int32),
        minlength=512,
    ).reshape(2, 256)


def fit(dataset, output, per_family):
    if per_family < 1:
        raise ValueError("At least one case per family is required")
    manifest_hash = hashlib.sha256(
        (dataset / "manifest.json").read_bytes()
    ).hexdigest()
    audit = json.loads((dataset / "audit.json").read_text())
    manifest = json.loads((dataset / "manifest.json").read_text())
    if (
        audit.get("passed") is not True
        or manifest.get("complete") is not True
        or audit.get("manifest_sha256") != manifest_hash
        or audit["record_files_checked"] != manifest["total_samples"]
    ):
        raise ValueError(
            "Expected a complete synthetic dataset with its matching audit"
        )
    counts = np.zeros((2, BINS**3), dtype=np.int64)
    lookup = None
    selected = {}
    for split in ("train", "val"):
        rows = list(images_for_fit(dataset, split, per_family))
        selected[split] = [r["sample_id"] for r in rows]
        if split == "val":
            validation = np.zeros((2, 256), dtype=np.int64)
        for row in rows:
            with np.load(
                dataset / row["directory"] / "arrays.npz", allow_pickle=False
            ) as arrays:
                z, truth = arrays["depth_m"], arrays["defect_mask"].astype(bool)
            code, valid = features(z)
            if split == "train":
                label = cv2.resize(
                    truth.astype(np.uint8),
                    code.shape[::-1],
                    interpolation=cv2.INTER_NEAREST,
                )
                counts += np.bincount(
                    code[valid] + label[valid].astype(np.int32) * BINS**3,
                    minlength=2 * BINS**3,
                ).reshape(counts.shape)
            else:
                validation += histogram(
                    score_raster(code, valid, lookup, z), truth
                )
        if split == "train":
            if (counts.sum(axis=1) == 0).any():
                raise ValueError("Both synthetic classes are required")
            density = (
                gaussian_filter(
                    counts.reshape(2, BINS, BINS, BINS).astype(float),
                    sigma=(0, 0.7, 0.7, 0.7),
                ).reshape(counts.shape)
                + 1
            )
            density /= density.sum(axis=1, keepdims=True)
            lookup = np.rint(255 * density[1] / density.sum(axis=0)).astype(
                np.uint8
            )
    _, _, f1, _ = curves(validation)
    threshold = int(1 + np.argmax(f1[1:]))
    np.savez_compressed(
        output / "frozen_depth_model.npz",
        lookup=lookup,
        threshold=threshold,
        counts=counts,
    )
    result = dict(
        synthetic_case_selection="12 cases per family or --cases-per-family; stable SHA-256 sort, all pre/normal views",
        cases_per_family=per_family,
        samples={k: len(v) for k, v in selected.items()},
        threshold=threshold,
        validation=scored_counts(validation, threshold),
        public_data_read_for_fit=False,
        source_audit_sha256=hashlib.sha256(
            (dataset / "audit.json").read_bytes()
        ).hexdigest(),
        source_manifest_sha256=manifest_hash,
    )
    (output / "fit.json").write_text(json.dumps(result, indent=2))
    (output / "fit_sample_ids.json").write_text(json.dumps(selected))
    return result


def decode(stream):
    result = cv2.imdecode(
        np.frombuffer(stream, dtype=np.uint8), cv2.IMREAD_UNCHANGED
    )
    if result is None:
        raise ValueError("Archive contains an unreadable raster")
    return result


def evaluate(archive, model_file, output):
    with np.load(model_file, allow_pickle=False) as model:
        lookup, threshold = model["lookup"], int(model["threshold"])
    totals = defaultdict(lambda: np.zeros((2, 256), dtype=np.int64))
    records = []
    per_family = Counter()
    seen = set()
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
        if len(names) != len(zf.infolist()):
            raise ValueError("Duplicate archive member paths")
        files = sorted(
            x
            for x in names
            if "/xyz/" in x
            and x.lower().endswith((".tiff", ".tif"))
            and not any(p.startswith((".", "__MACOSX")) for p in Path(x).parts)
        )
        if not files:
            raise ValueError("Archive contains no prepared depth observations")
        for name in files:
            parts = Path(name).parts
            family, split, anomaly = parts[-5:-2]
            if split not in {"train", "test", "validation"}:
                raise ValueError("Unexpected publisher split: " + name)
            prefix = name.rsplit("/xyz/", 1)[0]
            stem = Path(name).stem
            mask_file = prefix + "/ground_truth/" + stem + ".png"
            rgb_file = prefix + "/rgb/" + stem + ".png"
            if rgb_file not in names:
                raise ValueError("Missing paired RGB: " + name)
            if anomaly != "good" and mask_file not in names:
                raise ValueError("Missing author mask: " + name)
            per_family[family, split] += 1
            if split == "train":
                continue
            img = decode(zf.read(name))
            if img.ndim == 3:
                if (
                    img.shape[2] != 3
                    or not np.array_equal(
                        img[:, :, 0], img[:, :, 1], equal_nan=True
                    )
                    or not np.array_equal(
                        img[:, :, 0], img[:, :, 2], equal_nan=True
                    )
                ):
                    raise ValueError(
                        "Unexpected prepared channel convention " + name
                    )
                img = np.ascontiguousarray(img[:, :, 0])
            if img.ndim != 2 or img.dtype.kind != "f":
                raise ValueError("Expected normalized floating depth")
            if anomaly == "good":
                gt = np.zeros(img.shape, bool)
            else:
                gt = decode(zf.read(mask_file))
                if gt.ndim == 3:
                    gt = gt.any(axis=2)
                gt = gt > 0
            if img.shape != gt.shape:
                raise ValueError("Author mask and depth differ: " + name)
            key = (
                img.shape,
                hashlib.sha256(img.tobytes()).digest(),
                hashlib.sha256(gt.tobytes()).digest(),
            )
            duplicate = key in seen
            seen.add(key)
            code, valid = features(img)
            scores = score_raster(code, valid, lookup, img)
            counts = histogram(scores, gt)
            if not duplicate:
                for group in (
                    "all",
                    f"family/{family}",
                    f"split/{split}",
                    "normal" if anomaly == "good" else "anomalous",
                    f"defect/{anomaly}",
                ):
                    totals[group] += counts
            records.append(
                dict(
                    archive_path=name,
                    split=split,
                    family=family,
                    anomaly=anomaly,
                    duplicate_raster_and_mask=duplicate,
                    positives=int(gt.sum()),
                    positives_at_missing_depth=int(
                        np.count_nonzero(gt & (~np.isfinite(img) | (img <= 0)))
                    ),
                    valid_depth=int(
                        np.count_nonzero(np.isfinite(img) & (img > 0))
                    ),
                    **scored_counts(counts, threshold),
                )
            )
    if not records:
        raise ValueError("Archive contains no validation or test observations")
    with (output / "public_scores.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    h = hashlib.sha256(model_file.read_bytes()).hexdigest()
    result = dict(
        public_source="pmchard/3D-ADAM_anomalib",
        source_domain="FDM printed parts; MechMind-Nano single-camera prepared depth",
        license="CC BY-NC-SA 4.0, external noncommercial research evaluation only",
        frozen_model_sha256=h,
        threshold=threshold,
        archive_depth_records=len(files),
        observations_per_family_split={
            f"{k[0]}/{k[1]}": v for k, v in sorted(per_family.items())
        },
        public_train_observations_used=0,
        scored_records=len(records),
        unique_scored_raster_mask_pairs=len(seen),
        unique_positives_at_missing_depth=sum(
            row["positives_at_missing_depth"]
            for row in records
            if not row["duplicate_raster_and_mask"]
        ),
        missing_depth_handling="score zero; positive pixels remain in full raster recall denominator",
        all_foreground_labels_are_any_surface_anomaly=True,
        physical_casting_accuracy_measured=False,
        metrics={
            k: scored_counts(h, threshold) for k, h in sorted(totals.items())
        },
    )
    (output / "public_result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
    return {
        k: v
        for k, v in result.items()
        if k not in ("metrics", "observations_per_family_split")
    } | {"overall": result["metrics"]["all"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    train = command.add_parser("fit")
    train.add_argument("--dataset", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--cases-per-family", type=int, default=12)
    test = command.add_parser("score")
    test.add_argument("--archive", type=Path, required=True)
    test.add_argument("--model", type=Path, required=True)
    test.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    if args.command == "fit":
        result = fit(args.dataset, args.output, args.cases_per_family)
    else:
        result = evaluate(args.archive, args.model, args.output)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
