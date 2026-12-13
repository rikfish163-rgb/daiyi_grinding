"""Evaluate MSDD image labels with capture-group-disjoint CPU holdouts.

The original boxes are quarantined by the indexer. This classifier measures
author image-label transfer across filename timestamp groups, not physical
specimen identity or removal boundaries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import public_metal_baseline as baseline
from . import public_metal_data as data

SEED = "daiyi-msdd-capture-20261202-v1"


def split_captures(rows):
    """Merge timestamp families and exact image copies before any fitting."""
    identities = sorted({row["capture_group"] for row in rows})
    positions = {key: index for index, key in enumerate(identities)}
    components = baseline.Components(len(identities))
    copies = defaultdict(list)
    for row in rows:
        copies[row["pixel_sha256"]].append(row)
    for members in copies.values():
        first = positions[members[0]["capture_group"]]
        for row in members[1:]:
            components.join(first, positions[row["capture_group"]])
    contradictory = {
        key
        for key, members in copies.items()
        if len({r["label"] for r in members}) > 1
    }
    planned, used_pixels = [], set()
    for row in sorted(rows, key=lambda item: item["record_id"]):
        identity = identities[components.find(positions[row["capture_group"]])]
        digest = hashlib.sha256((SEED + identity).encode()).hexdigest()
        bucket = int(digest, 16) % 100
        role = "train" if bucket < 70 else "validation"
        if bucket >= 85:
            role = "test"
        if row["pixel_sha256"] in contradictory:
            role = "excluded_conflicting_pixel_labels"
        elif row["pixel_sha256"] in used_pixels:
            role = "excluded_exact_duplicate"
        used_pixels.add(row["pixel_sha256"])
        planned.append(
            {**row, "image_family": identity, "evaluation_role": role}
        )
    baseline.assert_no_overlap(planned)
    return planned


def read_records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def benchmark(output):
    """Freeze group splits, fit only training data, then evaluate the holdout."""
    output = Path(output)
    destination = output / "benchmarks/msdd"
    if destination.exists():
        raise FileExistsError(
            f"Do not overwrite a fixed MSDD evaluation: {destination}"
        )
    rows = read_records(output / "msdd_records.jsonl")
    planned = split_captures(rows)
    destination.mkdir(parents=True)
    snapshot = destination / "source_snapshot"
    snapshot.mkdir()
    for source in (
        Path(__file__),
        Path(baseline.__file__),
        Path(data.__file__),
    ):
        shutil.copyfile(source, snapshot / source.name)
    data.write_jsonl(destination / "splits.jsonl", planned)
    data.write_jsonl(destination / "input_records.jsonl", rows)
    protocol = {
        "schema": "daiyi-msdd-grouped-image-holdout-v1",
        "seed": SEED,
        "split": "70_15_15_hash_of_filename_timestamp_family_merged_by_decoded_duplicates",
        "features": baseline.PROTOCOL["features"],
        "method": "linear_logistic_fixed_L2_1_train_only_normalization",
        "optimizer_iteration_limit": 3000,
        "threshold": "validation_max_f1_tie_closest_0.5",
        "uses_boxes_as_training_ground_truth": False,
        "label_source": "original_XML_object_presence",
        "safety_scope": "image_quality_classification_only_no_burr_or_root_geometry",
        "physical_specimen_disjointness": "unknown_missing_author_specimen_ids",
        "known_image_derivation_groups_disjoint": True,
        "arbitrary_crops_across_timestamps_disjoint": "unverified",
        "source_archive_verified_at_fit": (
            output / "msdd_acquisition.json"
        ).exists(),
        "individual_original_member_CRC_receipt": "subset_crc_audit.json"
        if (output / "subset_crc_audit.json").exists()
        else None,
        "records_sha256": data.sha256(output / "msdd_records.jsonl"),
        "splits_sha256": data.sha256(destination / "splits.jsonl"),
        "frozen_at": data.utc_now(),
        "cpu_threads": 1,
        "gpu_used": False,
        "license": "CC-BY-4.0",
    }
    data.write_json(destination / "protocol.json", protocol)
    splits = {
        role: [r for r in planned if r["evaluation_role"] == role]
        for role in ("train", "validation", "test")
    }
    started = time.monotonic()
    train = np.asarray(
        [baseline.features(output / r["path"]) for r in splits["train"]]
    )
    validation = np.asarray(
        [baseline.features(output / r["path"]) for r in splits["validation"]]
    )
    center, scale, weights, iterations = baseline.fit_logistic(
        train, [r["label"] for r in splits["train"]], max_iterations=3000
    )
    validation_scores = baseline.logistic_scores(
        validation, center, scale, weights
    )
    threshold = baseline.validation_threshold(
        [r["label"] for r in splits["validation"]], validation_scores
    )
    model_file = destination / "model.npz"
    np.savez(model_file, center=center, scale=scale, weights=weights)
    data.write_json(
        destination / "frozen_model.json",
        {
            "threshold": threshold,
            "model_sha256": data.sha256(model_file),
            "optimizer_iterations": iterations,
            "frozen_at": data.utc_now(),
            "test_labels_used_for_fitting": False,
        },
    )
    test = np.asarray(
        [baseline.features(output / r["path"]) for r in splits["test"]]
    )
    scores = baseline.logistic_scores(test, center, scale, weights)
    outcome = baseline.metrics(
        [r["label"] for r in splits["test"]], scores, threshold
    )
    predictions = [
        {
            "record_id": row["record_id"],
            "image_family": row["image_family"],
            "label": row["label"],
            "score": float(score),
            "prediction": int(score >= threshold),
            "threshold": threshold,
        }
        for row, score in zip(splits["test"], scores.tolist())
    ]
    data.write_jsonl(destination / "predictions.jsonl", predictions)
    data.write_json(
        destination / "results.json",
        {
            "dataset": "msdd",
            "outcome": outcome,
            "split_images": {
                role: len(members) for role, members in splits.items()
            },
            "split_capture_groups": {
                role: len({row["image_family"] for row in members})
                for role, members in splits.items()
            },
            "all_split_roles": dict(
                Counter(r["evaluation_role"] for r in planned)
            ),
            "records_sha256": protocol["records_sha256"],
            "splits_sha256": protocol["splits_sha256"],
            "predictions_sha256": data.sha256(
                destination / "predictions.jsonl"
            ),
            "source_sha256": data.sha256(snapshot / Path(__file__).name),
            "source_archive_verified_at_fit": protocol[
                "source_archive_verified_at_fit"
            ],
            "original_member_CRC_verified_before_fit": (
                output / "subset_crc_audit.json"
            ).exists(),
            "labels": "original_author_image_presence_labels_only",
            "localization_ground_truth_quarantined": True,
            "physical_specimens_disjoint": "unverifiable",
            "enterprise_paired_measurements": 0,
            "elapsed_seconds": time.monotonic() - started,
            "runtime_numpy": np.__version__,
        },
    )
    print(outcome, flush=True)


def replay(output):
    """Recompute saved model predictions without refitting or threshold search."""
    output = Path(output)
    destination = output / "benchmarks/msdd"
    result = data.read_json(destination / "results.json")
    frozen = data.read_json(destination / "frozen_model.json")
    for name, expected in (
        ("splits.jsonl", result["splits_sha256"]),
        ("predictions.jsonl", result["predictions_sha256"]),
        ("model.npz", frozen["model_sha256"]),
    ):
        if data.sha256(destination / name) != expected:
            raise ValueError(f"MSDD fixed evaluation changed: {name}")
    rows = read_records(destination / "splits.jsonl")
    baseline.assert_no_overlap(rows)
    tests = [row for row in rows if row["evaluation_role"] == "test"]
    saved = {
        row["record_id"]: row
        for row in read_records(destination / "predictions.jsonl")
    }
    for row in tests:
        if data.sha256(output / row["path"]) != row["sha256"]:
            raise ValueError(f"MSDD heldout image changed: {row['record_id']}")
    matrix = np.asarray(
        [baseline.features(output / row["path"]) for row in tests]
    )
    with np.load(destination / "model.npz", allow_pickle=False) as model:
        scores = baseline.logistic_scores(
            matrix, model["center"], model["scale"], model["weights"]
        )
    expected = np.asarray([saved[row["record_id"]]["score"] for row in tests])
    if not np.allclose(scores, expected, rtol=1e-12, atol=1e-12):
        raise ValueError("MSDD replay predictions disagree")
    outcome = baseline.metrics(
        [row["label"] for row in tests], scores, frozen["threshold"]
    )
    if outcome != result["outcome"]:
        raise ValueError("MSDD replay metrics disagree")
    receipt = {
        "status": "pass",
        "test_predictions_checked": len(tests),
        "maximum_absolute_score_difference": float(
            np.max(np.abs(scores - expected))
        ),
        "all_metrics_equal": True,
        "completed_at": data.utc_now(),
    }
    data.write_json(destination / "replay_audit.json", receipt)
    print(receipt, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=data.DEFAULT_OUTPUT)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args(argv)
    if args.replay:
        replay(args.output)
    else:
        benchmark(args.output)


if __name__ == "__main__":
    main()
