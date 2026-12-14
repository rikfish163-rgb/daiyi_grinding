"""Paired detector comparisons on registered CAD observations."""

import argparse
import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from . import project
from .evaluation import score
from .file_io import sha256_file as file_hash
from .file_io import write_json
from .perception import detect, overlay
from .planning import plan
from .reference_detection import (
    DEFAULT_BOUNDS,
    configuration,
    detect_reference,
)


def predict(method, observation):
    """Dispatch with only public observation inputs at the detector boundary."""
    inputs = [
        observation[name] for name in ("rgb", "depth", "K", "T_world_camera")
    ]
    bounds = observation.get("inspection_bounds", np.asarray(DEFAULT_BOUNDS))
    if method in ("threshold", "geometry"):
        return detect(*inputs, method=method, inspection_bounds=bounds)
    if method == "cad_reference":
        return detect_reference(
            observation["rgb"],
            observation["depth"],
            observation["reference_depth"],
            observation["K"],
            observation["T_world_camera"],
            inspection_bounds=bounds,
        )
    from .detector_candidates import detect_candidate

    return detect_candidate(*inputs, method=method, inspection_bounds=bounds)


def detector_methods():
    """List unchanged baselines, new observation methods, and reference method."""
    from .detector_candidates import CANDIDATE_METHODS

    return ["threshold", "geometry", *CANDIDATE_METHODS, "cad_reference"]


def verify_frozen_sources(comparison):
    """Reject an experiment if evaluated sources changed during the run."""
    comparison = Path(comparison)
    protocol = json.loads((comparison / "protocol.json").read_text())
    after = {
        filename: file_hash(project.SOURCE / filename)
        for filename in protocol["source_hashes"]
    }
    changed = [
        filename
        for filename, digest in after.items()
        if digest != protocol["source_hashes"][filename]
    ]
    write_json(
        comparison / "source_integrity.json",
        {
            "checked_utc": datetime.now(timezone.utc).isoformat(),
            "source_hashes_after": after,
            "unchanged": not changed,
            "changed": changed,
        },
    )
    if changed:
        raise RuntimeError(f"Evaluated source changed during run: {changed}")


def summarize(records):
    """Pool pixel counts by method and case; preserve negative scene meaning."""
    grouped = defaultdict(list)
    for record in records:
        grouped[(record["method"], record["case"])].append(record)
    summaries = []
    for (method, case), rows in grouped.items():
        totals = {
            name: sum(row[name] for row in rows)
            for name in (
                "tp",
                "fp",
                "fn",
                "normal_structure_selected_pixels",
                "unsupported_stump_selected_pixels",
            )
        }
        precision = (
            totals["tp"] / (totals["tp"] + totals["fp"])
            if totals["tp"] + totals["fp"]
            else None
        )
        recall = (
            totals["tp"] / (totals["tp"] + totals["fn"])
            if totals["tp"] + totals["fn"]
            else None
        )
        f1 = (
            2 * totals["tp"] / (2 * totals["tp"] + totals["fp"] + totals["fn"])
            if totals["tp"] + totals["fn"]
            else None
        )
        coverage = [
            row["defect_footprint_coverage_3mm"]
            for row in rows
            if row["defect_footprint_coverage_3mm"] is not None
        ]
        summaries.append(
            {
                "method": method,
                "case": case,
                "samples": len(rows),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                **totals,
                "no_action_samples": sum(
                    row["auto_regions"] == 0 for row in rows
                ),
                "review_samples": sum(
                    row["review_regions"] > 0 for row in rows
                ),
                "mean_inference_ms": float(
                    np.mean([row["inference_ms"] for row in rows])
                ),
                "mean_planning_ms": float(
                    np.mean([row["planning_ms"] for row in rows])
                ),
                "mean_coverage_3mm": (
                    float(np.mean(coverage)) if coverage else None
                ),
                "requires_reference": method == "cad_reference",
            }
        )
    return summaries


def evaluate_cad_dataset(output, split, methods=None):
    """Compare identical CAD views while preserving evaluator label isolation."""
    from .cad_defects import GENERATOR_CONFIG
    from .detector_candidates import candidate_configurations

    output = Path(output)
    methods = methods or detector_methods()
    dataset = output / "cad_dataset" / split
    manifest = json.loads((dataset / "manifest.json").read_text())
    comparison = output / "cad_comparison" / split
    comparison.mkdir(parents=True, exist_ok=True)
    if (comparison / "summary.json").exists():
        raise FileExistsError(f"Completed comparison exists: {comparison}")
    snapshot = comparison / "source_snapshot"
    snapshot.mkdir()
    project.snapshot_sources(snapshot)
    write_json(
        comparison / "protocol.json",
        {
            "dataset_protocol": manifest["protocol"],
            "generator_config": GENERATOR_CONFIG,
            "methods": methods,
            "candidate_configurations": candidate_configurations(),
            "reference_configuration": configuration(),
            "source_hashes": {
                str(filename.relative_to(snapshot)): file_hash(filename)
                for filename in snapshot.rglob("*.py")
            },
            "reference_input": "cad_reference has an ideal registered CAD view",
            "source_model_stage": "CAD version only, manufacturing stage unknown",
            "frozen_before_evaluation_utc": datetime.now(
                timezone.utc
            ).isoformat(),
        },
    )
    records = []
    for sample_record in manifest["samples"]:
        sample = Path(sample_record["sample_directory"])
        with np.load(sample / "observation.npz") as saved:
            observation = {name: saved[name] for name in saved.files}
        observation["inspection_bounds"] = np.stack(
            [
                observation["inspection_bounds_min"],
                observation["inspection_bounds_max"],
            ]
        )
        sample_id = f"{sample_record['case']}_{sample_record['seed']}"
        for method in methods:
            started = time.perf_counter()
            detections, auxiliary = predict(method, observation)
            inference_ms = (time.perf_counter() - started) * 1000
            planning_started = time.perf_counter()
            paths = (
                plan(detections, auxiliary, clearance_mm=3.0)
                if method != "threshold"
                else []
            )
            planning_ms = (time.perf_counter() - planning_started) * 1000
            with np.load(sample / "evaluator/truth.npz") as evaluator:
                metrics = score(
                    detections,
                    evaluator["truth"],
                    paths,
                    evaluator["trueK"],
                    evaluator["trueT"],
                    evaluator["ideal_depth"],
                )
            row = {
                "id": f"{split}/{sample_id}",
                "case": sample_record["case"],
                "seed": sample_record["seed"],
                "method": method,
                "split": split,
                "inference_ms": inference_ms,
                "planning_ms": planning_ms,
                "path_count": len(paths),
                "selected_backend": auxiliary.get("selected_backend", method),
                **metrics,
            }
            destination = comparison / method / sample_id
            destination.mkdir(parents=True, exist_ok=True)
            prediction = np.zeros(observation["depth"].shape, dtype=np.uint8)
            for detection in detections:
                if detection.kind in ("seam", "burr"):
                    prediction[tuple(detection.pixels.T)] = (
                        1 if detection.kind == "seam" else 2
                    )
            np.savez_compressed(destination / "prediction.npz", pred=prediction)
            write_json(
                destination / "detections.json",
                [detection.summary() for detection in detections],
            )
            write_json(destination / "metrics.json", row)
            write_json(destination / "paths.json", paths)
            if sample_record["seed"] == manifest["protocol"]["seeds"][0]:
                Image.fromarray(
                    overlay(
                        observation["rgb"],
                        detections,
                        paths,
                        observation["K"],
                        observation["T_world_camera"],
                    )
                ).save(destination / "overlay.png")
            print(
                f"CAD {sample_id} {method} "
                f"P={metrics['precision']:.3f} R={metrics['recall']:.3f}",
                flush=True,
            )
            records.append(row)
    (comparison / "episodes.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8"
    )
    summary = {
        "split": split,
        "completed": len(records),
        "methods": methods,
        "summary": summarize(records),
    }
    verify_frozen_sources(comparison)
    write_json(comparison / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--stage", choices=("cad-evaluate",), default="cad-evaluate"
    )
    parser.add_argument(
        "--split", choices=("development", "holdout"), default="development"
    )
    args = parser.parse_args()
    evaluate_cad_dataset(args.output, args.split)


if __name__ == "__main__":
    main()
