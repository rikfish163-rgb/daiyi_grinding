"""Independent family-held-out casting evaluation, including empty predictions.

Labels and generator roots enter scoring only. Root estimates use the predicted
footprint and registered nominal depth; they are a geometric centreline proxy,
not a trained root head or a validated machining path.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .defect_training import score_confusion
from .learned_defects import file_sha256, sensor_features
from .scaled_training import load_scaled_bundle

COMPANY_FAMILIES = {
    "train": {"097", "p01", "p02", "p03", "p04", "p05", "p06", "s01", "s02"},
    "val": {"p07", "p08"},
    "test": {"021", "s03"},
}
ROOT_TOLERANCE_MM = 3.0
MIN_REFERENCE_VALID_FRACTION = 0.005
GENERATED_KINDS = {"flash": 1, "burr": 2, "casting_root": 5}


def generated_kind_counts(semantic, labels, prediction, defect_kind=None):
    """Count any-foreground recall, without assigning other kinds as false positives."""
    semantic = np.asarray(semantic)
    positive_intermediate = (semantic == 6) & (labels > 0)
    if positive_intermediate.any() and defect_kind not in GENERATED_KINDS:
        raise ValueError(
            "Intermediate semantics require their declared defect kind"
        )
    result = Counter()
    for kind, value in GENERATED_KINDS.items():
        target = (semantic == value) & (labels > 0)
        if kind == defect_kind:
            target |= positive_intermediate
        result[f"{kind}_truth_pixels"] = int(target.sum())
        result[f"{kind}_recalled_pixels"] = int(
            (target & (prediction > 0)).sum()
        )
        result[f"{kind}_visible_views"] = int(target.any())
    return result


def observation_status(depth, reference_depth):
    """Inspect only observations, preserving the online reference-depth gate."""
    depth = np.asarray(depth)
    reference = np.asarray(reference_depth)
    if depth.ndim != 2 or reference.shape != depth.shape or not depth.size:
        raise ValueError("Observed and CAD depth require equal nonempty images")
    observed = np.isfinite(depth) & (depth > 0.05) & (depth < 10)
    finite_reference = np.isfinite(reference)
    nominal = finite_reference & (reference > 0.05) & (reference < 10)
    count = int(nominal.sum())
    fraction = count / depth.size
    eligible = count > 0 and fraction >= MIN_REFERENCE_VALID_FRACTION
    return {
        "pixels": int(depth.size),
        "observation_valid_pixels": int(observed.sum()),
        "observation_valid_fraction": float(observed.mean()),
        "reference_finite_pixels": int(finite_reference.sum()),
        "reference_below_model_range_pixels": int(
            (finite_reference & (reference <= 0.05)).sum()
        ),
        "reference_above_model_range_pixels": int(
            (finite_reference & (reference >= 10)).sum()
        ),
        "reference_valid_pixels": count,
        "reference_valid_fraction": fraction,
        "eligible": eligible,
        "abstention_reason": None
        if eligible
        else (
            "missing_cad_reference"
            if not finite_reference.any()
            else "cad_reference_outside_model_range"
            if count == 0
            else "sparse_cad_reference"
        ),
    }


def audit_input_observations(
    dataset_root, splits, provenance, output_path, *, workers=6
):
    """Count input support across all splits without opening any target arrays."""
    root = Path(dataset_root)
    rows = [row for selected in splits.values() for row in selected]

    def inspect(row):
        with np.load(
            root / row["directory"] / "arrays.npz", allow_pickle=False
        ) as arrays:
            status = observation_status(
                arrays["depth_m"], arrays["depth_nominal_m"]
            )
        return {
            "sample_id": row["sample_id"],
            "split": row["split"],
            "family": sample_family(row),
            **status,
        }

    records = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for index, record in enumerate(pool.map(inspect, rows), 1):
            records.append(record)
            if index % 2000 == 0:
                print(
                    json.dumps(
                        {
                            "input_observations_audited": index,
                            "total": len(rows),
                        }
                    ),
                    flush=True,
                )
    summary = {}
    for split in splits:
        selected = [r for r in records if r["split"] == split]
        summary[split] = {
            "planned_views": len(selected),
            "eligible_views": sum(r["eligible"] for r in selected),
            "ineligible_views": sum(not r["eligible"] for r in selected),
            "zero_usable_reference_views": sum(
                r["reference_valid_pixels"] == 0 for r in selected
            ),
            "empty_reference_views": sum(
                r["reference_finite_pixels"] == 0 for r in selected
            ),
            "finite_reference_outside_model_range_views": sum(
                r["reference_finite_pixels"] > 0
                and r["reference_valid_pixels"] == 0
                for r in selected
            ),
            "sparse_nonempty_reference_views": sum(
                r["reference_valid_pixels"] > 0 and not r["eligible"]
                for r in selected
            ),
            "empty_observation_views": sum(
                r["observation_valid_pixels"] == 0 for r in selected
            ),
            "observation_fraction_quantiles": np.quantile(
                [r["observation_valid_fraction"] for r in selected],
                [0, 0.01, 0.5, 0.99, 1],
            ).tolist(),
            "reference_fraction_quantiles": np.quantile(
                [r["reference_valid_fraction"] for r in selected],
                [0, 0.01, 0.5, 0.99, 1],
            ).tolist(),
            "ineligible_by_family": dict(
                Counter(r["family"] for r in selected if not r["eligible"])
            ),
        }
    result = {
        "schema": "daiyi-company-observation-eligibility-v1",
        "dataset_root": str(root.resolve()),
        "rows_sha256": provenance["rows_sha256"],
        "reference_gate_fraction": MIN_REFERENCE_VALID_FRACTION,
        "depth_range_m": [0.05, 10.0],
        "target_arrays_read": False,
        "policy": "training excludes unqualified input only; validation/test abstain as empty predictions with full denominators; online reacquisition gate unchanged",
        "summary": summary,
        "records": records,
    }
    save_evaluation(output_path, result)
    return result


def sample_family(row, meta=None):
    """Use declared nominal family; never infer ancestry from a variant name."""
    sources = (row, meta or {})
    declared = {
        source[key]
        for source in sources
        for key in ("nominal_workpiece_id", "family_id")
        if source.get(key)
    }
    if len(declared) > 1:
        raise ValueError("Conflicting nominal family declarations")
    return next(iter(declared)) if declared else row["workpiece_id"]


def load_split_rows(dataset_root):
    """Read completed JSONL indices, a legacy manifest, or atomic case shards."""
    root = Path(dataset_root).resolve()
    split_paths = {
        split: next(
            (
                p
                for p in (
                    root / f"{split}.jsonl",
                    root / "splits" / f"{split}.jsonl",
                )
                if p.is_file()
            ),
            None,
        )
        for split in COMPANY_FAMILIES
    }
    if all(split_paths.values()):
        rows = {
            split: [
                json.loads(line)
                for line in path.read_text().splitlines()
                if line.strip()
            ]
            for split, path in split_paths.items()
        }
        sources = list(split_paths.values())
    elif (root / "manifest.json").is_file():
        path = root / "manifest.json"
        manifest = json.loads(path.read_text())
        if not isinstance(manifest.get("samples"), list):
            raise ValueError(
                "Dataset indices are incomplete: no samples or three JSONL splits"
            )
        rows = {
            split: [r for r in manifest["samples"] if r["split"] == split]
            for split in COMPANY_FAMILIES
        }
        sources = [path]
    else:
        sources = sorted(root.glob("cases/*/manifest.json"))
        rows = {split: [] for split in COMPANY_FAMILIES}
        for path in sources:
            case = json.loads(path.read_text())
            for row in case["samples"]:
                rows[row["split"]].append(row)
    for split, selected in rows.items():
        if not selected:
            raise ValueError(f"No completed {split} samples")
        if any(row["split"] != split for row in selected):
            raise ValueError(f"Incorrect split declaration in {split} index")
    provenance = {
        "index_files": {
            str(p.relative_to(root)): file_sha256(p) for p in sources
        },
        "rows_sha256": hashlib.sha256(
            json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest(),
    }
    return rows, provenance


def audit_family_split(dataset_root, splits, *, strict_company=True):
    """Reject shared mother CAD, seed group, sample, or camera across splits.

    A numeric seed may be reused across distinct mothers within a split. The
    same mother/seed's poses, normal controls and intermediate states must stay
    together. Camera checks include mother CAD so coincident local intrinsics
    on different parts do not count as a shared observation.
    """
    root = Path(dataset_root)
    owners = {
        kind: {}
        for kind in (
            "sample",
            "directory",
            "mother",
            "family",
            "source_family",
            "split_group",
            "geometry_id",
            "trajectory_id",
            "defect_instance_id",
            "reference_id",
            "cad",
            "seed_group",
            "camera",
        )
    }
    counts = {}
    meta_hash = hashlib.sha256()
    for split, rows in splits.items():
        family_counts = Counter()
        for row in rows:
            folder = (root / row["directory"]).resolve()
            raw = (folder / "meta.json").read_bytes()
            meta = json.loads(raw)
            family = sample_family(row, meta)
            family_counts[family] += 1
            meta_hash.update(row["sample_id"].encode() + b"\0" + raw)
            if (
                meta.get("workpiece_id", row["workpiece_id"])
                != row["workpiece_id"]
                or meta.get("split", split) != split
                or meta.get("sample_id", row["sample_id"]) != row["sample_id"]
                or meta.get("seed", row["seed"]) != row["seed"]
            ):
                raise ValueError("Index and bundle identity disagree")
            cad = meta.get("cad_sha256") or meta.get("provenance", {}).get(
                "cad_sha256"
            )
            if not cad:
                raise ValueError(
                    "Mother CAD hash is required to audit renamed geometry"
                )
            if not all(
                (folder / name).is_file() for name in ("rgb.png", "arrays.npz")
            ):
                raise ValueError(f"Incomplete sample bundle: {folder}")
            seed = row["seed"]
            keys = {
                "sample": row["sample_id"],
                "directory": str(folder),
                "mother": row["workpiece_id"],
                "family": family,
                "source_family": row.get("source_family_id")
                or meta.get("source_family_id")
                or family,
                "split_group": row.get("split_group")
                or meta.get("split_group")
                or family,
                "cad": cad,
                "seed_group": (cad, seed),
                "camera": (cad, json.dumps(meta["camera"], sort_keys=True)),
            }
            for key in (
                "geometry_id",
                "trajectory_id",
                "defect_instance_id",
                "reference_id",
            ):
                if (
                    row.get(key) is not None
                    and meta.get(key) is not None
                    and row[key] != meta[key]
                ):
                    raise ValueError(f"Index and bundle {key} disagree")
                value = row.get(key) or meta.get(key)
                if value is not None:
                    keys[key] = value
            for kind, key in keys.items():
                previous = owners[kind].get(key)
                if previous is not None and (
                    previous != split or kind in {"sample", "directory"}
                ):
                    raise ValueError(
                        f"Shared or duplicate {kind} across dataset: {key}"
                    )
                owners[kind][key] = split
        families = set(family_counts)
        if strict_company and families != COMPANY_FAMILIES[split]:
            raise ValueError(
                f"{split} families {sorted(families)} differ from company split"
            )
        counts[split] = {
            "views": len(rows),
            "families": sorted(families),
            "by_family": dict(sorted(family_counts.items())),
            "by_workpiece": dict(
                sorted(Counter(r["workpiece_id"] for r in rows).items())
            ),
            "by_kind": dict(
                sorted(Counter(r["sample_kind"] for r in rows).items())
            ),
            "by_state": dict(
                sorted(
                    Counter(r.get("state_id", "legacy") for r in rows).items()
                )
            ),
            "unique_geometry_ids": len(
                {r["geometry_id"] for r in rows if r.get("geometry_id")}
            ),
            "unique_trajectory_ids": len(
                {r["trajectory_id"] for r in rows if r.get("trajectory_id")}
            ),
            "unique_pose_ids": len(
                {
                    (r["case_id"], r["view_id"])
                    for r in rows
                    if r.get("case_id") and r.get("view_id")
                }
            ),
            "seeds": sorted({r["seed"] for r in rows}),
        }
    seed_overlap = {
        f"{left}/{right}": sorted(
            set(counts[left]["seeds"]) & set(counts[right]["seeds"])
        )
        for left, right in (
            ("train", "val"),
            ("train", "test"),
            ("val", "test"),
        )
        if left in counts and right in counts
    }
    if strict_company and any(seed_overlap.values()):
        raise ValueError("Company splits reuse numeric seeds across splits")
    return {
        "passed": True,
        "strict_company_families": strict_company,
        "splits": counts,
        "metadata_sha256": meta_hash.hexdigest(),
        "numeric_seed_overlap": seed_overlap,
        "test_labels_read_for_audit": False,
        "policy": "disjoint mother IDs and CAD hashes; mother/seed/pose/intermediate groups remain within one split",
    }


def class_prediction(probabilities, threshold):
    """Keep argmax semantics and suppress low-confidence defect predictions."""
    probabilities = np.asarray(probabilities)
    if (
        probabilities.ndim != 3
        or probabilities.shape[0] != 3
        or not np.isfinite(probabilities).all()
    ):
        raise ValueError("Expected three finite probability maps")
    prediction = probabilities.argmax(axis=0).astype(np.uint8)
    prediction[probabilities[1:].max(axis=0) < threshold] = 0
    return prediction


class ResidualBaseline:
    """No-fit registered residual baseline; does not predict defect subtypes."""

    threshold = 0.5

    def probabilities(self, rgb, depth, reference_depth, intrinsics):
        features = sensor_features(rgb, depth, reference_depth, intrinsics)
        # Fixed 0.8 mm local median gate, chosen before this experiment. A
        # component must contain six connected measured pixels.
        mask = (
            (features[4] * 6 > 0.8)
            & (features[10] > 0.5)
            & np.isfinite(reference_depth)
        )
        components, _ = ndimage.label(mask, structure=np.ones((3, 3)))
        sizes = np.bincount(components.ravel())
        keep = sizes >= 6
        keep[0] = False
        mask = keep[components]
        result = np.zeros((3, *depth.shape), np.float32)
        result[0] = ~mask
        result[1] = mask
        return result

    def metadata(self):
        return {
            "kind": "fixed geometric registered median residual > 0.8 mm, connected area >= 6 pixels",
            "subtype_metrics_supported": False,
            "truth_used_for_inference": False,
            "test_used_for_selection": False,
        }


def _skeleton(mask):
    """Return a deterministic morphological centreline without label inputs."""
    current = mask.astype(np.uint8)
    result = np.zeros_like(current)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while current.any():
        eroded = cv2.erode(
            current, element, borderType=cv2.BORDER_CONSTANT, borderValue=0
        )
        opened = cv2.dilate(eroded, element)
        result |= current & ~opened
        current = eroded
    return result.astype(bool)


def workpiece_from_camera(camera):
    """Read explicit new transforms, retaining the legacy mislabeled contract.

    Historical dataset_pipeline called workpiece-from-camera
    ``T_camera_workpiece``. Company bundles correct that ambiguous name and
    include both explicitly named directions. Never invert the legacy field
    by guessing from its spelling.
    """
    if "T_workpiece_from_camera" in camera:
        transform = np.asarray(camera["T_workpiece_from_camera"], dtype=float)
        inverse = np.asarray(camera["T_camera_from_workpiece"], dtype=float)
        if not np.allclose(transform @ inverse, np.eye(4), atol=1e-6):
            raise ValueError("Camera transform directions disagree")
        return transform
    if "transform_convention" in camera:
        raise ValueError("Explicit camera contract lacks transform directions")
    return np.asarray(camera["T_camera_workpiece"], dtype=float)


def predicted_root_points(prediction, reference_depth, intrinsics, transform):
    """Lift a footprint skeleton to nominal CAD, in the workpiece frame."""
    nominal = np.asarray(reference_depth)
    support = (
        (prediction > 0)
        & np.isfinite(nominal)
        & (nominal > 0.05)
        & (nominal < 10)
    )
    pixels = np.argwhere(_skeleton(support))
    if not len(pixels):
        return np.empty((0, 3))
    r, c = pixels.T
    z = nominal[r, c]
    camera_points = np.column_stack(
        (
            (c - intrinsics[0, 2]) * z / intrinsics[0, 0],
            (r - intrinsics[1, 2]) * z / intrinsics[1, 1],
            z,
        )
    )
    return camera_points @ transform[:3, :3].T + transform[:3, 3]


def _resample_chain(points, spacing_m=0.001):
    if len(points) < 2:
        return points.copy()
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    distance = np.r_[0.0, np.cumsum(lengths)]
    keep = np.r_[True, np.diff(distance) > 1e-12]
    distance, points = distance[keep], points[keep]
    if len(points) == 1:
        return points
    sample = np.linspace(
        0, distance[-1], max(2, int(np.ceil(distance[-1] / spacing_m)) + 1)
    )
    return np.column_stack(
        [np.interp(sample, distance, points[:, axis]) for axis in range(3)]
    )


def visible_root_truth(dataset_root, row, item, meta):
    """Sample supervised chains at <=1 mm and retain visible positive roots.

    Visibility requires nominal depth agreement within 3 mm and proximity
    within three image pixels of a positive target. Background/hidden roots
    and fully removed intermediate targets are reported through raw counts.
    """
    path = Path(dataset_root) / row["directory"] / "roots.npz"
    if row["sample_kind"] == "normal_hard_negative":
        return np.empty((0, 3)), 0
    with np.load(path, allow_pickle=False) as data:
        points = data["root_points_m"]
        offsets = data["root_offsets"]
        if str(data["frame"]) != "workpiece":
            raise ValueError("Root frame must be workpiece")
    chains = [
        _resample_chain(points[a:b])
        for a, b in zip(offsets[:-1], offsets[1:])
        if b > a
    ]
    if not chains:
        return np.empty((0, 3)), 0
    points = np.vstack(chains)
    transform = workpiece_from_camera(meta["camera"])
    camera = (points - transform[:3, 3]) @ transform[:3, :3]
    intrinsics = item["K"]
    z = camera[:, 2]
    c = np.rint(
        camera[:, 0] / np.maximum(z, 1e-9) * intrinsics[0, 0] + intrinsics[0, 2]
    ).astype(int)
    r = np.rint(
        camera[:, 1] / np.maximum(z, 1e-9) * intrinsics[1, 1] + intrinsics[1, 2]
    ).astype(int)
    height, width = item["labels"].shape
    inside = (z > 0) & (c >= 0) & (c < width) & (r >= 0) & (r < height)
    indices = np.flatnonzero(inside)
    rc = (r[indices], c[indices])
    if meta.get("dataset_schema") == "daiyi-company-paired-dataset-v1":
        # Visibility is supervision: use the same instantiated normal geometry,
        # while predictions remain lifted to the imperfect registered parent CAD.
        with np.load(
            Path(dataset_root) / row["directory"] / "arrays.npz",
            allow_pickle=False,
        ) as data:
            normal_depth = data["depth_normal_reference_m"]
    else:
        normal_depth = item["reference_depth"]
    nominal = normal_depth[rc]
    near_target = ndimage.binary_dilation(item["labels"] > 0, iterations=3)[rc]
    visible = (
        np.isfinite(nominal)
        & (np.abs(nominal - z[indices]) <= 0.003)
        & near_target
    )
    return points[indices[visible]], len(points)


def root_counts(predicted, truth, *, tolerance_mm=ROOT_TOLERANCE_MM):
    """Score both directions; an empty prediction leaves all truth unmatched."""
    predicted = np.asarray(predicted).reshape(-1, 3)
    truth = np.asarray(truth).reshape(-1, 3)
    recall_distance = (
        cKDTree(predicted).query(truth)[0] * 1000
        if len(predicted) and len(truth)
        else np.full(len(truth), np.inf)
    )
    precision_distance = (
        cKDTree(truth).query(predicted)[0] * 1000
        if len(truth) and len(predicted)
        else np.full(len(predicted), np.inf)
    )
    return {
        "truth_points": len(truth),
        "predicted_points": len(predicted),
        "matched_truth_points": int((recall_distance <= tolerance_mm).sum()),
        "matched_predicted_points": int(
            (precision_distance <= tolerance_mm).sum()
        ),
        "truth_distance_capped_sum_mm": float(
            np.minimum(recall_distance, 30.0).sum()
        ),
        "truth_distance_within_3mm_sum_mm": float(
            recall_distance[recall_distance <= tolerance_mm].sum()
        ),
        "empty_prediction_with_truth_views": int(
            bool(len(truth)) and not len(predicted)
        ),
    }


def _new_accumulator():
    return {
        "confusion": np.zeros((3, 3), np.int64),
        "views": 0,
        "pixels": 0,
        "positive_views": 0,
        "latent_positive_views": 0,
        "latent_positive_without_visible_target_views": 0,
        "empty_prediction_views": 0,
        "empty_positive_prediction_views": 0,
        "abstained_views": 0,
        "abstained_positive_views": 0,
        "abstained_normal_views": 0,
        "normal_views": 0,
        "normal_false_positive_views": 0,
        "normal_false_positive_pixels": 0,
        "normal_pixels": 0,
        "normal_valid_surface_pixels": 0,
        "normal_valid_surface_false_positive_pixels": 0,
        "root": Counter(),
        "generated_kind": Counter(),
    }


def _accumulate(acc, item, row, prediction, roots, input_status):
    truth = item["labels"]
    positive = bool((truth > 0).any())
    predicted = bool((prediction > 0).any())
    acc["confusion"] += np.bincount(
        truth.ravel().astype(np.int64) * 3 + prediction.ravel(), minlength=9
    ).reshape(3, 3)
    acc["views"] += 1
    acc["pixels"] += truth.size
    acc["positive_views"] += int(positive)
    latent = row["sample_kind"] != "normal_hard_negative"
    acc["latent_positive_views"] += int(latent)
    acc["latent_positive_without_visible_target_views"] += int(
        latent and not positive
    )
    acc["empty_prediction_views"] += int(not predicted)
    acc["empty_positive_prediction_views"] += int(positive and not predicted)
    acc["abstained_views"] += int(not input_status["eligible"])
    acc["abstained_positive_views"] += int(
        positive and not input_status["eligible"]
    )
    if row["sample_kind"] == "normal_hard_negative":
        if positive:
            raise ValueError("A declared normal view contains positive targets")
        support = (
            np.isfinite(item["depth"])
            & np.isfinite(item["reference_depth"])
            & (item["depth"] > 0.05)
            & (item["depth"] < 10)
        )
        acc["normal_views"] += 1
        acc["abstained_normal_views"] += int(not input_status["eligible"])
        acc["normal_false_positive_views"] += int(predicted)
        acc["normal_false_positive_pixels"] += int((prediction > 0).sum())
        acc["normal_pixels"] += truth.size
        acc["normal_valid_surface_pixels"] += int(support.sum())
        acc["normal_valid_surface_false_positive_pixels"] += int(
            ((prediction > 0) & support).sum()
        )
    acc["root"].update(roots)


def _divide(numerator, denominator):
    return numerator / denominator if denominator else None


def _merge_accumulator(target, source):
    for key, value in source.items():
        if key in {"root", "generated_kind"}:
            target[key].update(value)
        else:
            target[key] += value


def finish_accumulator(acc):
    """Publish raw denominators beside every derived rate."""
    matrix = acc["confusion"]
    root = dict(acc["root"])
    truth = root.get("truth_points", 0)
    predicted = root.get("predicted_points", 0)
    recall = _divide(root.get("matched_truth_points", 0), truth)
    precision = _divide(root.get("matched_predicted_points", 0), predicted)
    # A missing side with nonempty counterpart scores zero F1. Both empty is
    # undefined, never a perfect root or foreground detection.
    root.update(
        {
            "tolerance_mm": ROOT_TOLERANCE_MM,
            "recall": recall,
            "precision": precision,
            "f1": 2
            * (precision or 0)
            * (recall or 0)
            / ((precision or 0) + (recall or 0))
            if (precision or 0) + (recall or 0)
            else (0.0 if truth or predicted else None),
            "truth_distance_capped_mean_mm": _divide(
                root.get("truth_distance_capped_sum_mm", 0), truth
            ),
        }
    )
    result = {
        k: v
        for k, v in acc.items()
        if k not in {"confusion", "root", "generated_kind"}
    }
    result.update(score_confusion(matrix))
    result.update(
        {
            "input_eligible_views": acc["views"] - acc["abstained_views"],
            "input_eligible_normal_views": acc["normal_views"]
            - acc["abstained_normal_views"],
            "confusion": matrix.tolist(),
            "normal_false_positive_view_rate": _divide(
                acc["normal_false_positive_views"], acc["normal_views"]
            ),
            "normal_false_positive_pixel_rate": _divide(
                acc["normal_false_positive_pixels"], acc["normal_pixels"]
            ),
            "normal_valid_surface_false_positive_pixel_rate": _divide(
                acc["normal_valid_surface_false_positive_pixels"],
                acc["normal_valid_surface_pixels"],
            ),
            "root": root,
            "generated_kind_foreground_recall": {
                kind: {
                    "true_foreground_pixels": acc["generated_kind"].get(
                        f"{kind}_truth_pixels", 0
                    ),
                    "predicted_any_foreground_on_true_pixels": acc[
                        "generated_kind"
                    ].get(f"{kind}_recalled_pixels", 0),
                    "recall": _divide(
                        acc["generated_kind"].get(f"{kind}_recalled_pixels", 0),
                        acc["generated_kind"].get(f"{kind}_truth_pixels", 0),
                    ),
                    "visible_views": acc["generated_kind"].get(
                        f"{kind}_visible_views", 0
                    ),
                }
                for kind in GENERATED_KINDS
            }
            if acc["generated_kind"]
            else None,
        }
    )
    return result


def evaluate_rows(
    detector,
    dataset_root,
    rows,
    *,
    thresholds=None,
    score_roots=True,
    per_view_path=None,
    score_generated_kinds=False,
):
    """Evaluate identical full-view denominators for all models and thresholds."""
    thresholds = tuple(thresholds or (detector.threshold,))
    groups = {t: {} for t in thresholds}
    details = []
    for index, row in enumerate(rows, 1):
        item = load_scaled_bundle(dataset_root, row)
        input_status = observation_status(
            item["depth"], item["reference_depth"]
        )
        # Only the four public fields are passed to the predictor.
        if input_status["eligible"]:
            probabilities = detector.probabilities(
                item["rgb"], item["depth"], item["reference_depth"], item["K"]
            )
        else:
            probabilities = np.zeros((3, *item["depth"].shape), np.float32)
            probabilities[0] = 1.0
        meta = json.loads(
            (Path(dataset_root) / row["directory"] / "meta.json").read_text()
        )
        family = sample_family(row, meta)
        semantic = None
        if score_generated_kinds:
            with np.load(
                Path(dataset_root) / row["directory"] / "arrays.npz",
                allow_pickle=False,
            ) as arrays:
                semantic = arrays["semantic"]
        truth_roots, raw_roots = (
            visible_root_truth(dataset_root, row, item, meta)
            if score_roots
            else (None, 0)
        )
        for threshold in thresholds:
            prediction = class_prediction(probabilities, threshold)
            roots = {}
            if score_roots:
                predicted_roots = predicted_root_points(
                    prediction,
                    item["reference_depth"],
                    item["K"],
                    workpiece_from_camera(meta["camera"]),
                )
                roots = root_counts(predicted_roots, truth_roots)
                roots["raw_truth_points"] = raw_roots
            keys = (
                "all",
                f"family:{family}",
                f"workpiece:{row['workpiece_id']}",
                f"kind:{row['sample_kind']}",
                f"regime:{row.get('regime', 'unknown')}",
                f"state:{row.get('state_id') or row.get('intermediate_state') or 'none'}",
            )
            if row.get("draft_direction") is not None:
                keys += (
                    f"family:{family}/draft:{tuple(row['draft_direction'])}",
                )
            single = _new_accumulator()
            _accumulate(single, item, row, prediction, roots, input_status)
            if score_generated_kinds:
                single["generated_kind"].update(
                    generated_kind_counts(
                        semantic,
                        item["labels"],
                        prediction,
                        row.get("defect_kind"),
                    )
                )
            for key in keys:
                acc = groups[threshold].setdefault(key, _new_accumulator())
                _merge_accumulator(acc, single)
            if per_view_path:
                details.append(
                    {
                        "sample_id": row["sample_id"],
                        "family": family,
                        "workpiece_id": row["workpiece_id"],
                        "regime": row.get("regime"),
                        "sample_kind": row["sample_kind"],
                        "intermediate_state": row.get("intermediate_state"),
                        "state_id": row.get("state_id"),
                        "draft_direction": row.get("draft_direction"),
                        "input_status": input_status,
                        "threshold": threshold,
                        **finish_accumulator(single),
                    }
                )
        if index % 100 == 0:
            print(
                json.dumps({"evaluation_views": index, "total": len(rows)}),
                flush=True,
            )
    if per_view_path:
        path = Path(per_view_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(
            "".join(
                json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                for row in details
            )
        )
        temporary.replace(path)
    return {
        str(t): {key: finish_accumulator(acc) for key, acc in values.items()}
        for t, values in groups.items()
    }


def save_evaluation(path, result):
    """Publish complete strict JSON; interrupted writes remain a .tmp file."""
    content = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(content + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
