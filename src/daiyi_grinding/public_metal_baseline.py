"""Fixed, image-group-disjoint CPU baselines for acquired industrial data.

This module measures image-level anomaly decisions. It provides no burr
segmentation, physical specimen identity, millimetre accuracy or robot motion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from . import public_metal_data as data

PROTOCOL = {
    "schema": "daiyi-public-fixed-image-holdout-v1",
    "seed": "daiyi-public-metal-20261202-v1",
    "near_duplicate_phash_hamming_max": 4,
    "near_duplicate_gray_mae_max": 1.0 / 255,
    "near_duplicate_gray_correlation_min": 0.9995,
    "duplicate_variants": "full_and_central_80_percent_crop_D4",
    "casting_split": "group_hash_70_15_15_original_512_only",
    "btad_split": "publisher_test_preserved_train_overlap_purged_hash_10pct_val",
    "conflicting_label_groups": "exclude_and_report",
    "duplicate_weighting": "one_representative_per_image_family",
    "btad_method": "nearest_normal_hog_and_grayscale",
    "btad_threshold": "99pct_normal_validation_distance",
    "casting_method": "linear_logistic_HOG_and_gray_fixed_L2_1",
    "casting_threshold": "validation_max_f1_tie_closest_0.5",
    "threshold_selection_uses_test_labels": False,
    "features": "64x64_HOG_16block_8stride_8cell_9bins_plus_16x16_gray",
    "physical_specimen_disjointness": "unverifiable_missing_publisher_ids",
    "crop_coverage_limit": "central_80pct_and_D4_only_arbitrary_crops_unknown",
    "cpu_threads": 1,
    "gpu_used": False,
}


def gray_signature(path):
    """Compute signatures for a declared, bounded family of image transforms."""
    import cv2

    cv2.setNumThreads(1)
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"))
    height, width = gray.shape
    cropped = gray[
        height // 10 : height - height // 10,
        width // 10 : width - width // 10,
    ]
    variants = []
    hashes = []
    for array in (gray, cropped):
        small = cv2.resize(array, (64, 64), interpolation=cv2.INTER_AREA)
        for reflect in (False, True):
            mirrored = np.fliplr(small) if reflect else small
            for turns in range(4):
                transformed = np.ascontiguousarray(np.rot90(mirrored, turns))
                variants.append(transformed)
                dct = cv2.dct(
                    cv2.resize(transformed, (32, 32)).astype(np.float32)
                )[:8, :8].ravel()
                bits = dct > np.median(dct[1:])
                bits[0] = False
                hashes.append(
                    int.from_bytes(np.packbits(bits).tobytes(), "little")
                )
    return np.asarray(variants), np.asarray(hashes, dtype=np.uint64)


class Components:
    """Keep transitive image families together before choosing any splits."""

    def __init__(self, count):
        self.parents = list(range(count))

    def find(self, item):
        while self.parents[item] != item:
            self.parents[item] = self.parents[self.parents[item]]
            item = self.parents[item]
        return item

    def join(self, left, right):
        left, right = self.find(left), self.find(right)
        self.parents[max(left, right)] = min(left, right)


def duplicate_families(rows, root):
    """Group exact and conservative near duplicates using image bytes only.

    Test labels and model scores are never used in pair discovery. D4 covers
    quarter turns and mirrors; one full view is also compared with an 80%
    central crop. Different physical views cannot be linked reliably here.
    """
    rows = sorted(rows, key=lambda row: row["record_id"])
    signatures = [gray_signature(Path(root) / row["path"]) for row in rows]
    variants = np.asarray([item[0] for item in signatures])
    hashes = np.asarray([item[1] for item in signatures])
    components = Components(len(rows))
    matches = []
    exact_seen = {}
    for index, row in enumerate(rows):
        key = row["pixel_sha256"]
        if key in exact_seen:
            other = exact_seen[key]
            components.join(other, index)
            matches.append(
                {
                    "left": rows[other]["record_id"],
                    "right": row["record_id"],
                    "reason": "decoded_pixel_identical",
                }
            )
        exact_seen[key] = index
    popcount = np.asarray(
        [value.bit_count() for value in range(256)], dtype=np.uint8
    )
    # Rotating either image gives equivalent D4 comparisons. Restrict the
    # left side to identity full/cropped views to avoid redundant pair work.
    for left_variant in (0, 8):
        for right_variant in range(16):
            xor = np.bitwise_xor(
                hashes[:, left_variant, None], hashes[None, :, right_variant]
            )
            distances = popcount[
                xor.view(np.uint8).reshape(len(rows), len(rows), 8)
            ].sum(axis=2, dtype=np.uint16)
            lefts, rights = np.where(np.triu(distances <= 4, k=1))
            for left, right in zip(lefts.tolist(), rights.tolist()):
                if components.find(left) == components.find(right):
                    continue
                a = variants[left, left_variant].ravel().astype(np.float64)
                b = variants[right, right_variant].ravel().astype(np.float64)
                mae = float(np.mean(np.abs(a - b))) / 255
                if mae > PROTOCOL["near_duplicate_gray_mae_max"]:
                    continue
                a -= a.mean()
                b -= b.mean()
                norm = np.linalg.norm(a) * np.linalg.norm(b)
                correlation = float(a @ b / norm) if norm else 0.0
                if (
                    correlation
                    < PROTOCOL["near_duplicate_gray_correlation_min"]
                ):
                    continue
                components.join(left, right)
                matches.append(
                    {
                        "left": rows[left]["record_id"],
                        "right": rows[right]["record_id"],
                        "reason": "conservative_image_transform_match",
                        "gray_mae_0_1": mae,
                        "gray_correlation": correlation,
                        "left_variant": left_variant,
                        "right_variant": right_variant,
                        "phash_hamming": int(distances[left, right]),
                    }
                )
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[components.find(index)].append(row["record_id"])
    identities = {}
    for members in groups.values():
        identity = hashlib.sha256(min(members).encode()).hexdigest()
        identities.update({member: identity for member in members})
    return identities, matches


def split_rows(rows, groups, dataset):
    """Preserve test families and exclude train copies before fitting anything."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[groups[row["record_id"]]].append(row)
    planned = []
    for group, members in sorted(grouped.items()):
        members = sorted(members, key=lambda row: row["record_id"])
        labels = {row["label"] for row in members}
        role = "excluded_conflicting_labels"
        representative = None
        if len(labels) == 1:
            digest = hashlib.sha256(
                (PROTOCOL["seed"] + group).encode()
            ).hexdigest()
            bucket = int(digest, 16) % 100
            if dataset == "kaggle_casting":
                role = "train" if bucket < 70 else "validation"
                if bucket >= 85:
                    role = "test"
                representative = members[0]
            elif dataset == "btad":
                tests = [r for r in members if r["source_split"] == "test"]
                if tests:
                    role, representative = "test", tests[0]
                else:
                    role = "validation" if bucket < 10 else "train"
                    representative = members[0]
            else:
                raise ValueError(f"Unsupported dataset: {dataset}")
        for row in members:
            assigned = role
            if representative is not None and row is not representative:
                assigned = "excluded_duplicate"
                if role == "test" and row["source_split"] == "train":
                    assigned = "excluded_train_overlap_test"
            planned.append(
                {
                    **row,
                    "image_family": group,
                    "evaluation_role": assigned,
                }
            )
    assert_no_overlap(planned)
    return sorted(planned, key=lambda row: row["record_id"])


def assert_no_overlap(rows):
    """Fail closed on duplicate image families or decoded bytes across roles."""
    used = [
        r
        for r in rows
        if r["evaluation_role"] in ("train", "validation", "test")
    ]
    for field in ("image_family", "pixel_sha256", "sha256"):
        seen = {}
        for row in used:
            key = row[field]
            role = row["evaluation_role"]
            if key in seen and seen[key] != role:
                raise ValueError(f"Evaluation leakage in {field}: {key}")
            seen[key] = role


def features(path):
    """Use fixed HOG and intensity descriptors without labels or file names."""
    import cv2

    cv2.setNumThreads(1)
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"))
    gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    descriptor = (
        cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
        .compute(gray)
        .ravel()
    )
    intensity = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA)
    return np.concatenate([descriptor, intensity.ravel() / 255]).astype(
        np.float64
    )


def metrics(labels, scores, threshold):
    """Calculate binary image metrics, including tie-correct AUROC and AP."""
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite prediction score")
    if set(labels.tolist()) != {0, 1}:
        raise ValueError("Both classes are required for holdout metrics")
    predicted = scores >= threshold
    tp = int(np.sum(predicted & (labels == 1)))
    fp = int(np.sum(predicted & (labels == 0)))
    fn = int(np.sum(~predicted & (labels == 1)))
    tn = int(np.sum(~predicted & (labels == 0)))
    positive = int(labels.sum())
    negative = len(labels) - positive
    ranks = rankdata(scores)
    auroc = (ranks[labels == 1].sum() - positive * (positive + 1) / 2) / (
        positive * negative
    )
    order = np.argsort(-scores, kind="stable")
    sorted_labels, sorted_scores = labels[order], scores[order]
    boundaries = np.r_[
        np.where(np.diff(sorted_scores) != 0)[0], len(labels) - 1
    ]
    true_positive = np.cumsum(sorted_labels)[boundaries]
    precision = true_positive / (boundaries + 1)
    recall = true_positive / positive
    ap = np.sum(np.diff(np.r_[0, recall]) * precision)
    return {
        "images": len(labels),
        "positive": positive,
        "negative": negative,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": (tp + tn) / len(labels),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "auroc": float(auroc),
        "average_precision": float(ap),
        "threshold": float(threshold),
    }


def fit_logistic(train, labels, max_iterations=500):
    """Fit a fixed L2 linear classifier with training-only normalization."""
    from scipy.optimize import minimize
    from scipy.special import expit

    train = np.asarray(train, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if set(labels.tolist()) != {0.0, 1.0}:
        raise ValueError("Casting training needs both publisher labels")
    center = train.mean(axis=0)
    scale = np.maximum(train.std(axis=0), 1e-3)
    design = (train - center) / scale
    design = np.column_stack([design, np.ones(len(design))])

    def loss(weights):
        logits = design @ weights
        penalty = weights.copy()
        penalty[-1] = 0
        value = np.logaddexp(0, logits).sum() - labels @ logits
        value += 0.5 * penalty @ penalty
        gradient = design.T @ (expit(logits) - labels) + penalty
        return float(value), gradient

    result = minimize(
        loss,
        np.zeros(design.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iterations, "ftol": 1e-10, "gtol": 1e-6},
    )
    if not result.success:
        raise RuntimeError(
            f"Logistic optimizer did not converge: {result.message}"
        )
    return center, scale, result.x, int(result.nit)


def logistic_scores(matrix, center, scale, weights):
    from scipy.special import expit

    return expit((matrix - center) / scale @ weights[:-1] + weights[-1])


def validation_threshold(labels, scores):
    """Select by validation F1 only; deterministic ties favor 0.5 proximity."""
    candidates = np.r_[
        0.5, np.unique(scores), np.nextafter(max(scores), np.inf)
    ]
    return float(
        max(
            candidates,
            key=lambda threshold: (
                metrics(labels, scores, threshold)["f1"],
                -abs(threshold - 0.5),
            ),
        )
    )


def benchmark(output, dataset, noncommercial_research=False):
    """Freeze split identities and configuration before computing test scores."""
    output = Path(output)
    if dataset == "kaggle_casting" and not noncommercial_research:
        raise ValueError(
            "CC-BY-NC-ND casting is restricted to noncommercial research; "
            "use BTAD for the enterprise-compatible baseline"
        )
    destination = output / "benchmarks" / dataset
    if destination.exists():
        raise FileExistsError(
            f"Do not overwrite a fixed evaluation: {destination}"
        )
    destination.mkdir(parents=True)
    snapshot = destination / "source_snapshot"
    snapshot.mkdir()
    for source in (Path(__file__), Path(data.__file__)):
        shutil.copyfile(source, snapshot / source.name)
    rows = [
        row
        for row in data.load_records(output)
        if row["dataset"] == dataset and row["evaluation_eligible"]
    ]
    if not rows:
        raise ValueError(f"No eligible indexed observations: {dataset}")
    started = time.monotonic()
    data.write_json(
        destination / "protocol.json",
        {
            **PROTOCOL,
            "dataset": dataset,
            "input_sha256": data.sha256(output / "records.jsonl"),
            "noncommercial_research": noncommercial_research,
            "started_at": data.utc_now(),
        },
    )
    planned, all_matches = [], []
    for category in sorted({row["category"] for row in rows}):
        category_rows = [r for r in rows if r["category"] == category]
        groups, matches = duplicate_families(category_rows, output)
        planned.extend(split_rows(category_rows, groups, dataset))
        all_matches.extend(matches)
    data.write_jsonl(destination / "splits.jsonl", planned)
    data.write_jsonl(destination / "input_records.jsonl", rows)
    data.write_json(destination / "duplicate_matches.json", all_matches)
    split_digest = data.sha256(destination / "splits.jsonl")
    data.write_json(
        destination / "frozen_split.json",
        {
            "splits_sha256": split_digest,
            "roles": dict(Counter(r["evaluation_role"] for r in planned)),
            "frozen_at": data.utc_now(),
            "test_images_not_loaded_for_fitting": True,
        },
    )
    print("split frozen", dataset, flush=True)
    outcomes, predictions = [], []
    for category in sorted({row["category"] for row in planned}):
        category_rows = [r for r in planned if r["category"] == category]
        splits = {
            role: [r for r in category_rows if r["evaluation_role"] == role]
            for role in ("train", "validation", "test")
        }
        if any(not split for split in splits.values()):
            raise ValueError(f"Empty fixed split for {category}")
        train = np.asarray(
            [features(output / r["path"]) for r in splits["train"]]
        )
        validation = np.asarray(
            [features(output / r["path"]) for r in splits["validation"]]
        )
        if dataset == "kaggle_casting":
            center, scale, weights, iterations = fit_logistic(
                train, [r["label"] for r in splits["train"]]
            )
            validation_scores = logistic_scores(
                validation, center, scale, weights
            )
            threshold = validation_threshold(
                [r["label"] for r in splits["validation"]], validation_scores
            )
            np.savez(
                destination / f"{category}_model.npz",
                center=center,
                scale=scale,
                weights=weights,
            )
        else:
            if any(
                row["label"] for row in splits["train"] + splits["validation"]
            ):
                raise ValueError(
                    "Normal-only baseline received anomalous training"
                )
            validation_scores = cdist(validation, train, "sqeuclidean").min(
                axis=1
            )
            threshold = float(
                np.quantile(validation_scores, 0.99, method="higher")
            )
            iterations = None
            np.savez(
                destination / f"{category}_model.npz", normal_features=train
            )
        data.write_json(
            destination / f"{category}_frozen_model.json",
            {
                "threshold": threshold,
                "train_records": [r["record_id"] for r in splits["train"]],
                "validation_records": [
                    r["record_id"] for r in splits["validation"]
                ],
                "test_labels_accessed_for_fitting": False,
                "model_sha256": data.sha256(
                    destination / f"{category}_model.npz"
                ),
                "optimizer_iterations": iterations,
                "frozen_at": data.utc_now(),
            },
        )
        test = np.asarray(
            [features(output / r["path"]) for r in splits["test"]]
        )
        if dataset == "kaggle_casting":
            scores = logistic_scores(test, center, scale, weights)
        else:
            scores = cdist(test, train, "sqeuclidean").min(axis=1)
        outcome = metrics(
            [r["label"] for r in splits["test"]], scores, threshold
        )
        outcome.update(
            category=category,
            train_images=len(train),
            validation_images=len(validation),
        )
        outcomes.append(outcome)
        predictions.extend(
            {
                "record_id": row["record_id"],
                "category": category,
                "image_family": row["image_family"],
                "label": row["label"],
                "score": float(score),
                "prediction": int(score >= threshold),
                "threshold": threshold,
            }
            for row, score in zip(splits["test"], scores.tolist())
        )
        print("evaluated", dataset, category, outcome, flush=True)
    if split_digest != data.sha256(destination / "splits.jsonl"):
        raise ValueError("Frozen split changed during evaluation")
    data.write_jsonl(destination / "predictions.jsonl", predictions)
    data.write_json(
        destination / "results.json",
        {
            "dataset": dataset,
            "outcomes": outcomes,
            "split_roles": dict(Counter(r["evaluation_role"] for r in planned)),
            "duplicate_match_edges": len(all_matches),
            "splits_sha256": split_digest,
            "predictions_sha256": data.sha256(
                destination / "predictions.jsonl"
            ),
            "source_sha256": data.sha256(Path(__file__)),
            "elapsed_seconds": time.monotonic() - started,
            "runtime": {
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": np.__version__,
            },
            "scope": {
                "labels": "original_author_image_labels",
                "real_image_holdout": True,
                "synthetic_training_real_test": False,
                "same_specimen_disjointness": "unknown",
                "arbitrary_crop_disjointness": "unknown",
                "no_detected_image_family_overlap": True,
                "burr_segmentation": False,
                "millimetre_geometry": False,
                "enterprise_three_paired_measurements": False,
                "commercial_eligible_data": DATASET_COMMERCIAL[dataset],
            },
        },
    )


DATASET_COMMERCIAL = {
    key: spec["commercial_use"] for key, spec in data.DATASETS.items()
}


def replay(output, dataset):
    """Recompute saved holdout predictions, checking assets and frozen models."""
    output = Path(output)
    destination = output / "benchmarks" / dataset
    result = data.read_json(destination / "results.json")
    if data.sha256(destination / "splits.jsonl") != result["splits_sha256"]:
        raise ValueError("Fixed split bytes changed")
    if (
        data.sha256(destination / "predictions.jsonl")
        != result["predictions_sha256"]
    ):
        raise ValueError("Saved prediction bytes changed")
    rows = [
        json.loads(line)
        for line in (destination / "splits.jsonl").read_text().splitlines()
    ]
    saved = {
        row["record_id"]: row
        for row in [
            json.loads(line)
            for line in (destination / "predictions.jsonl")
            .read_text()
            .splitlines()
        ]
    }
    assert_no_overlap(rows)
    recomputed = []
    max_error = 0.0
    for category in sorted({row["category"] for row in rows}):
        tests = [
            r
            for r in rows
            if r["category"] == category and r["evaluation_role"] == "test"
        ]
        model_file = destination / f"{category}_model.npz"
        frozen = data.read_json(destination / f"{category}_frozen_model.json")
        if data.sha256(model_file) != frozen["model_sha256"]:
            raise ValueError(f"Frozen model changed: {category}")
        for row in tests:
            if data.sha256(output / row["path"]) != row["sha256"]:
                raise ValueError(f"Holdout asset changed: {row['path']}")
        matrix = np.asarray([features(output / r["path"]) for r in tests])
        with np.load(model_file, allow_pickle=False) as model:
            if dataset == "kaggle_casting":
                scores = logistic_scores(
                    matrix, model["center"], model["scale"], model["weights"]
                )
            else:
                scores = cdist(
                    matrix, model["normal_features"], "sqeuclidean"
                ).min(axis=1)
        expected = np.asarray([saved[r["record_id"]]["score"] for r in tests])
        error = float(np.max(np.abs(scores - expected)))
        max_error = max(error, max_error)
        if not np.allclose(scores, expected, rtol=1e-12, atol=1e-12):
            raise ValueError(f"Holdout replay disagrees: {category}")
        checked = metrics(
            [r["label"] for r in tests], scores, frozen["threshold"]
        )
        original = next(
            r for r in result["outcomes"] if r["category"] == category
        )
        if any(checked[key] != original[key] for key in checked):
            raise ValueError(f"Replayed metric disagrees: {category}")
        recomputed.append(category)
    receipt = {
        "status": "pass",
        "categories": recomputed,
        "test_predictions_checked": len(saved),
        "max_absolute_score_difference": max_error,
        "all_reported_metrics_equal": True,
        "frozen_model_hashes_verified": True,
        "split_hash_verified": True,
        "completed_at": data.utc_now(),
    }
    data.write_json(destination / "replay_audit.json", receipt)
    print(receipt, flush=True)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=data.DEFAULT_OUTPUT)
    parser.add_argument("--dataset", choices=data.DATASETS, required=True)
    parser.add_argument("--noncommercial-research", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args(argv)
    if args.replay:
        replay(args.output, args.dataset)
    else:
        benchmark(args.output, args.dataset, args.noncommercial_research)


if __name__ == "__main__":
    main()
