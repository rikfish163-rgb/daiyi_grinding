"""Budgeted supplementary raster acquisitions from normal CAD and measured data.

The selector sees deterministic normal-CAD probes and already measured depths.
The matrix's fixed area-uniform evaluation samples never enter view selection.
No robot, MuJoCo, optical SDK, learned labels or geometry completion is used.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .sample_acquisition import (
    SAMPLE_IDS,
    CameraCalibration,
    Condition,
    NoiseModel,
    Observation,
    RenderedSurface,
    SurfaceReference,
    backproject,
    evaluate_coverage,
    independent_seed,
    observe_surface,
    render_mesh,
)
from .sample_acquisition_run import (
    ACQUISITION_ROOT,
    COMPANY_ROOT,
    _capture,
    _csv,
    _dense_curve,
    _json,
    _save_camera,
    _sha256,
)

FOLLOWUP_ROOT = COMPANY_ROOT / "acquisition_followup"
DEFAULT_SOURCE = ACQUISITION_ROOT / "matrix_03"
STRATEGIES = ("fixed_multi_angle", "cad_observed_greedy")
ELEVATIONS = (-60, -20, 0, 40, 75)
FIXED_VIEWS = tuple(
    (azimuth, elevation)
    for elevation in (0, 75, -60)
    for azimuth in (0, 90, 180, 270)
)
NOMINAL_CORRECTION = {
    "kind": "explicit_assumption_not_measured_registration",
    "T_registered_workpiece_nominal_m": np.eye(4).tolist(),
    "mesh_correction_applied": False,
    "calibration_or_ICP_estimated": False,
    "basis": "known_synthetic_frame_identity; nominal geometry unchanged",
}


@dataclass(frozen=True)
class CandidateView:
    """A simulated optical station, without a robot or fixture pose."""

    azimuth_deg: int
    elevation_deg: int
    standoff_mm: int = 320

    @property
    def view_id(self):
        return f"az{self.azimuth_deg:03d}_el{self.elevation_deg:+03d}"


def candidate_views():
    """Return forty previously unused stations under one common constraint."""
    return [
        CandidateView(azimuth, elevation)
        for elevation in ELEVATIONS
        for azimuth in range(0, 360, 45)
    ]


def view_transform(mesh, view):
    """Aim at the nominal envelope centre; nearest vertex Z is 320 mm."""
    azimuth, elevation = np.radians([view.azimuth_deg, view.elevation_deg])
    direction = np.array(
        [
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ]
    )
    forward = -direction
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    rotation = np.vstack([right, np.cross(forward, right), forward])
    centre = mesh.bounds.mean(axis=0)
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = -rotation @ centre
    transform[2, 3] += (
        view.standoff_mm * 0.001 - ((mesh.vertices - centre) @ forward).min()
    )
    return transform


def normal_cad_probes(mesh, geometry, *, target_area_m2=0.000002):
    """Use deterministic triangle quadrature, independent of evaluation RNG.

    Large triangles receive equal-area subtriangle centroids. Probe weights
    sum to mesh area, so the dense s03 triangulation cannot dominate scores.
    CAD probes are planning targets only and never enter a fused point cloud.
    """
    if not np.isfinite(target_area_m2) or target_area_m2 <= 0:
        raise ValueError("Probe area must be finite and positive")
    counts = np.maximum(
        1, np.ceil(np.sqrt(mesh.area_faces / target_area_m2)).astype(int)
    )
    points, indices, area = [], [], []
    for count in np.unique(counts):
        face_ids = np.flatnonzero(counts == count)
        barycentric = []
        for i in range(count):
            for j in range(count - i):
                barycentric.append([(i + 1 / 3) / count, (j + 1 / 3) / count])
                if i + j < count - 1:
                    barycentric.append(
                        [(i + 2 / 3) / count, (j + 2 / 3) / count]
                    )
        uv = np.asarray(barycentric)
        barycentric = np.column_stack([1 - uv.sum(axis=1), uv])
        points.append(
            np.einsum(
                "ij,fjk->fik", barycentric, mesh.triangles[face_ids]
            ).reshape(-1, 3)
        )
        indices.append(np.repeat(face_ids, count * count))
        area.append(np.repeat(mesh.area_faces[face_ids] / count**2, count**2))
    points = np.vstack(points)
    indices, area = np.concatenate(indices), np.concatenate(area)
    roots = geometry["candidate_roots"]
    distances = {
        root["name"]: cKDTree(_dense_curve(root["points_m"])).query(points)[0]
        for root in roots
    }
    nearest = np.minimum.reduce(list(distances.values()))
    regions = {
        "whole_surface": np.ones(len(points), bool),
        "normal_surface": nearest > 0.008,
        "nominal_edge_band": nearest <= 0.0015,
        **{f"root_{name}": d <= 0.004 for name, d in distances.items()},
    }
    priorities = {
        "whole_surface": 0.1,
        "normal_surface": 0.2,
        "nominal_edge_band": 0.3,
        **{f"root_{name}": 0.4 / len(roots) for name in distances},
    }
    weights = np.zeros(len(points))
    for name, priority in priorities.items():
        mask = regions[name]
        total = area[mask].sum()
        if total:
            weights[mask] += priority * area[mask] / total
    return (
        SurfaceReference(points, indices, regions, {}),
        area,
        weights,
        priorities,
    )


def project_cad_targets(mesh, targets, surface, transform, calibration):
    """Predict first-hit visibility using normal CAD, never observed points.

    The 10 micrometre plane and 0.98 normal gates and 1.5 mm spacing gate
    match sample_acquisition. A CAD prediction can rank a station but cannot
    mark any target as observed without a finite measured depth at its pixel.
    """
    points = targets.points_m @ transform[:3, :3].T + transform[:3, 3]
    projected = points @ calibration.intrinsic.T
    pixel = np.rint(projected[:, :2] / projected[:, 2, None]).astype(int)
    inside = (
        (points[:, 2] > 0)
        & (pixel[:, 0] >= 0)
        & (pixel[:, 0] < calibration.width)
        & (pixel[:, 1] >= 0)
        & (pixel[:, 1] < calibration.height)
    )
    indices = np.flatnonzero(inside)
    u, v = pixel[indices].T
    hits = surface.face_index[v, u]
    indices, u, v, hits = (a[hits >= 0] for a in (indices, u, v, hits))
    normals = np.asarray(mesh.face_normals) @ transform[:3, :3].T
    origins = mesh.triangles[hits, 0] @ transform[:3, :3].T + transform[:3, 3]
    ray = points[indices] / points[indices, 2, None]
    divisor = np.einsum("ij,ij->i", normals[hits], ray)
    plane_depth = np.divide(
        np.einsum("ij,ij->i", normals[hits], origins),
        divisor,
        out=np.full(len(indices), np.inf),
        where=np.abs(divisor) > 1e-12,
    )
    same = (hits == targets.face_index[indices]) | (
        (np.abs(plane_depth - points[indices, 2]) <= 0.00001)
        & (
            np.einsum(
                "ij,ij->i", normals[hits], normals[targets.face_index[indices]]
            )
            > 0.98
        )
    )
    visible = np.zeros(len(points), bool)
    visible[indices] = same
    eligible = visible.copy()
    z = surface.depth_m[v, u]
    rays = np.column_stack(
        [
            (u - calibration.intrinsic[0, 2]) / calibration.intrinsic[0, 0],
            (v - calibration.intrinsic[1, 2]) / calibration.intrinsic[1, 1],
            np.ones(len(u)),
        ]
    )
    eligible[indices] &= (
        (z >= calibration.near_m - 1e-8)
        & (z <= calibration.far_m + 1e-8)
        & (surface.incidence_cosine[v, u] >= 0.12)
        & (
            np.linalg.norm(rays * z[:, None] - points[indices], axis=1)
            <= 0.0015
        )
    )
    return visible, eligible


def measured_target_mask(mesh, targets, surface, depth, transform, calibration):
    """Update coverage only from the returned, noisy depth of this capture."""
    # evaluate_coverage uses only depth_m from Observation. No ideal depth is
    # supplied as an observation, including when the sensor returns nothing.
    observation = Observation(depth, None, None, None, None, 0.0)
    return evaluate_coverage(
        mesh, targets, surface, observation, transform, calibration
    )[0]


def select_view(strategy, step, predictions, weights, observed, selected):
    """Choose one station without accessing labels or evaluation samples."""
    scores = np.sum(predictions[:, ~observed] * weights[~observed], axis=1)
    scores[list(selected)] = -1
    if strategy == "cad_observed_greedy":
        choice = int(np.argmax(scores))
    elif strategy == "fixed_multi_angle":
        views = candidate_views()
        choice = next(
            i
            for i, view in enumerate(views)
            if (view.azimuth_deg, view.elevation_deg) == FIXED_VIEWS[step]
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    if choice in selected:
        raise ValueError("A supplementary station cannot be repeated")
    return choice, scores


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_surface(path):
    with np.load(path) as arrays:
        return RenderedSurface(
            arrays["ideal_depth_m"],
            arrays["face_index"],
            arrays["incidence_cosine"],
        )


def _load_reference(source, sample_id):
    with np.load(source / f"evaluation/{sample_id}/surface_reference.npz") as a:
        reference = SurfaceReference(
            a["points_m"],
            a["face_index"],
            {
                name[7:]: a[name]
                for name in a.files
                if name.startswith("region_")
            },
            _load_json(source / f"evaluation/{sample_id}/regions.json")[
                "regions"
            ],
            {
                name[12:]: a[name]
                for name in a.files
                if name.startswith("root_sector_")
            },
        )
    return reference


def _source_rows(source):
    return [
        row
        for row in _load_json(source / "captures.json")
        if row["dataset"]
        in {"matrix", "extra_repeat", "opposite_side_supplement"}
    ]


def _load_sample(source, sample_id, rows, inputs):
    bindings = _load_json(source / "source_bindings.json")
    geometry_binding = next(
        b
        for b in bindings
        if b["path"].endswith(f"wp_{sample_id}_geometry.json")
    )
    mesh_binding = next(
        b for b in bindings if b["path"].endswith(f"wp_{sample_id}_c0.stl")
    )
    for binding in (geometry_binding, mesh_binding):
        path = source / binding["snapshot"]
        if _sha256(path) != binding["sha256"]:
            raise ValueError(f"Source snapshot hash mismatch: {path}")
        inputs.add(path)
    geometry = _load_json(source / geometry_binding["snapshot"])
    if geometry["units"] != "m" or geometry["workpiece_id"] != sample_id:
        raise ValueError("Nominal geometry units/identity mismatch")
    if any(root["removal_authorized"] for root in geometry["candidate_roots"]):
        raise ValueError("Normal CAD acquisition cannot authorize removal")
    mesh = trimesh.load(source / mesh_binding["snapshot"], process=True)
    mesh_arrays_path = (
        source / f"evaluation/{sample_id}/rendered_mesh_arrays.npz"
    )
    with np.load(mesh_arrays_path) as a:
        np.testing.assert_array_equal(mesh.vertices, a["vertices_m"])
        np.testing.assert_array_equal(mesh.faces, a["faces"])
    inputs.add(mesh_arrays_path)
    reference = _load_reference(source, sample_id)
    inputs.update(
        source / f"evaluation/{sample_id}/{name}"
        for name in ("surface_reference.npz", "regions.json")
    )
    frames, points, masks, visibility = [], [], [], []
    calibration = None
    noise = None
    for row in rows:
        if row["sample_id"] != sample_id:
            continue
        if row["source_nominal_mesh_sha256"] != mesh_binding["sha256"]:
            raise ValueError(
                "Capture does not reference the frozen normal mesh"
            )
        raw_path = source / row["raw_depth_cloud"]
        camera_path = source / row["calibration"]["path"]
        for path, expected in (
            (raw_path, row["raw_depth_cloud_sha256"]),
            (camera_path, row["calibration"]["sha256"]),
        ):
            if _sha256(path) != expected:
                raise ValueError(f"Source capture hash mismatch: {path}")
        camera = _load_json(camera_path)
        current = CameraCalibration(
            camera["width"], camera["height"], camera["near_m"], camera["far_m"]
        )
        if calibration is not None and current != calibration:
            raise ValueError("All baseline frames must use the same intrinsics")
        np.testing.assert_array_equal(current.intrinsic, camera["K"])
        if (current.near_m, current.far_m) != (0.3, 0.6):
            raise ValueError("Company working range must remain 300-600 mm")
        calibration = current
        if noise is not None and noise != NoiseModel(**row["noise_model"]):
            raise ValueError("Baseline noise models differ")
        noise = NoiseModel(**row["noise_model"])
        transform = np.asarray(camera["T_camera_workpiece_m"])
        render_name = (
            row["capture_id"]
            if row["dataset"] == "opposite_side_supplement"
            else row["condition_id"]
        )
        render_path = (
            source / f"evaluation/{sample_id}/{render_name}_render.npz"
        )
        mask_path = raw_path.with_name("evaluation_masks.npz")
        inputs.update((raw_path, camera_path, render_path, mask_path))
        with np.load(raw_path) as a, np.load(mask_path) as m:
            frames.append(
                {
                    "capture_id": row["capture_id"],
                    "depth_m": a["depth_m"],
                    "transform": transform,
                    "surface_path": render_path,
                    "points_workpiece_m": a["points_workpiece_m"],
                    "raw_path": raw_path,
                    "covered": m["covered_reference_samples"],
                    "visible": m["visible_reference_samples"],
                }
            )
            points.append(a["points_workpiece_m"])
            masks.append(m["covered_reference_samples"])
            visibility.append(m["visible_reference_samples"])
    if not frames:
        raise ValueError(f"No measured baseline for {sample_id}")
    return (
        mesh,
        geometry,
        reference,
        frames,
        np.vstack(points),
        np.logical_or.reduce(masks),
        np.logical_or.reduce(visibility),
        calibration,
        noise,
        mesh_binding["sha256"],
    )


def _region_metrics(reference, covered, *, sample_id, strategy, stage):
    return [
        {
            "sample_id": sample_id,
            "strategy": strategy,
            "stage": stage,
            "region": name,
            "denominator": int(mask.sum()),
            "covered": int((mask & covered).sum()),
            "missing": int((mask & ~covered).sum()),
            "coverage_fraction": float(covered[mask].mean())
            if mask.any()
            else None,
            "status": "observed" if (mask & covered).any() else "missing",
        }
        for name, mask in reference.regions.items()
    ]


def _root_bins(reference, covered):
    records = {}
    for name, bins in reference.root_sector_ids.items():
        mask = reference.regions[f"root_{name}"]
        denominator = np.bincount(bins[mask], minlength=int(bins.max()) + 1)
        count = np.bincount(bins[mask & covered], minlength=len(denominator))
        records[name] = {
            "reference_samples_by_bin": denominator.tolist(),
            "observed_samples_by_bin": count.tolist(),
            "missing_bin_ids": np.flatnonzero(
                (denominator > 0) & (count == 0)
            ).tolist(),
            "partly_observed_bin_ids": np.flatnonzero(
                (count > 0) & (count < denominator)
            ).tolist(),
            "meaning": "one observed sample does not prove whole-bin continuity",
        }
    return records


def _snapshot_sources(output, source):
    snapshot = output / "source_snapshot"
    snapshot.mkdir()
    files = [
        Path(__file__),
        Path(__file__).with_name("sample_acquisition.py"),
        Path(__file__).with_name("sample_acquisition_run.py"),
        Path(__file__).parents[2] / "tests/test_sample_view_selection.py",
    ]
    files.extend(sorted((source / "source_snapshot").iterdir()))
    bindings = []
    for index, path in enumerate(files):
        destination = snapshot / f"{index:02d}_{path.name}"
        shutil.copyfile(path, destination)
        bindings.append(
            {
                "path": str(path),
                "sha256": _sha256(path),
                "snapshot": str(destination.relative_to(output)),
            }
        )
    _json(output / "source_bindings.json", bindings)


def run_experiment(
    output, *, source=DEFAULT_SOURCE, seed=2026120207, budget=12
):
    """Acquire equal-budget strategies from every saved nominal observation."""
    output, source = Path(output).resolve(), Path(source).resolve()
    if output == FOLLOWUP_ROOT.resolve() or not output.is_relative_to(
        FOLLOWUP_ROOT.resolve()
    ):
        raise ValueError("Output must be a new child of acquisition_followup")
    if output.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {output}"
        )
    if type(seed) is not int or seed < 0:
        raise ValueError("Measurement seed must be a nonnegative integer")
    if type(budget) is not int or not 1 <= budget <= len(FIXED_VIEWS):
        raise ValueError("Frame budget must be an integer in [1,12]")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(name) != "1":
            raise ValueError(f"Set {name}=1 before starting Python")
    rows = _source_rows(source)
    for binding in _load_json(source / "source_bindings.json"):
        path = source / binding["snapshot"]
        if _sha256(path) != binding["sha256"]:
            raise ValueError(f"Source snapshot hash mismatch: {path}")
    inputs = {
        source / "captures.json",
        source / "summary.json",
        source / "source_bindings.json",
    }
    samples = {s: _load_sample(source, s, rows, inputs) for s in SAMPLE_IDS}
    original_seeds = {
        r["rng_seed"] for r in _load_json(source / "captures.json")
    }
    new_seeds = [
        independent_seed(
            seed, 70 + sample_index * len(STRATEGIES) + strategy_index, step
        )
        for sample_index in range(len(SAMPLE_IDS))
        for strategy_index in range(len(STRATEGIES))
        for step in range(budget)
    ]
    if len(set(new_seeds)) != len(new_seeds) or set(new_seeds) & original_seeds:
        raise ValueError("Follow-up measurement seeds must be unique and new")
    started = time.perf_counter()
    output.mkdir(parents=True)
    (output / "calibration").mkdir()
    _snapshot_sources(output, source)
    _json(
        output / "input_bindings.json",
        [{"path": str(p), "sha256": _sha256(p)} for p in sorted(inputs)],
    )
    all_captures, results, region_rows, diagnostics = [], [], [], []
    candidate_records = []
    views = candidate_views()
    for sample_index, sample_id in enumerate(SAMPLE_IDS):
        (
            mesh,
            geometry,
            reference,
            frames,
            baseline_points,
            baseline_covered,
            baseline_visible,
            calibration,
            noise,
            mesh_sha,
        ) = samples[sample_id]
        targets, areas, weights, priorities = normal_cad_probes(mesh, geometry)
        directory = output / "planning" / sample_id
        directory.mkdir(parents=True)
        np.savez_compressed(
            directory / "normal_cad_probes.npz",
            points_m=targets.points_m,
            face_index=targets.face_index,
            area_weights_m2=areas,
            selection_weights=weights,
            **{f"region_{k}": v for k, v in targets.regions.items()},
        )
        surfaces, transforms, predictions = [], [], []
        pool_visible = np.zeros(len(reference.points_m), bool)
        pool_measurable = pool_visible.copy()
        baseline_observed = np.zeros(len(targets.points_m), bool)
        baseline_measurable = pool_visible.copy()
        for frame in frames:
            surface = _load_surface(frame["surface_path"])
            baseline_observed |= measured_target_mask(
                mesh,
                targets,
                surface,
                frame["depth_m"],
                frame["transform"],
                calibration,
            )
            baseline_measurable |= project_cad_targets(
                mesh, reference, surface, frame["transform"], calibration
            )[1]
        np.savez_compressed(
            directory / "baseline.npz",
            points_workpiece_m=baseline_points,
            covered_reference_samples=baseline_covered,
            visible_reference_samples=baseline_visible,
            observed_cad_probes=baseline_observed,
        )
        for index, view in enumerate(views):
            transform = view_transform(mesh, view)
            if any(
                np.allclose(transform, f["transform"], atol=1e-10, rtol=0)
                for f in frames
            ):
                raise ValueError(
                    "Follow-up pool contains an already measured station"
                )
            surface = render_mesh(mesh, transform, calibration)
            surfaces.append(surface)
            transforms.append(transform)
            predictions.append(
                project_cad_targets(
                    mesh, targets, surface, transform, calibration
                )[1]
            )
            # Evaluation summaries are kept separate from selection inputs.
            visible, measurable = project_cad_targets(
                mesh, reference, surface, transform, calibration
            )
            pool_visible |= visible
            pool_measurable |= measurable
            path = directory / f"{view.view_id}_normal_cad_preview.npz"
            np.savez_compressed(
                path,
                ideal_depth_m=surface.depth_m,
                face_index=surface.face_index,
                incidence_cosine=surface.incidence_cosine,
            )
            camera_record = _save_camera(
                output,
                f"{sample_id}_{view.view_id}",
                transform,
                calibration,
                mesh_sha,
            )
            camera_record["nominal_mesh_sha256"] = mesh_sha
            candidate_records.append(
                {
                    "sample_id": sample_id,
                    "pool_index": index,
                    **asdict(view),
                    "view_id": view.view_id,
                    "calibration": camera_record,
                    "preview": str(path.relative_to(output)),
                    "role": "normal_CAD_prediction_not_acquired_sensor_data",
                }
            )
        predictions = np.asarray(predictions)
        np.savez_compressed(
            directory / "candidate_predictions.npz",
            measurable_cad_probes=predictions,
        )
        _json(
            directory / "selection_definition.json",
            {
                "probe_count": len(targets.points_m),
                "probe_mesh_area_m2": float(areas.sum()),
                "priorities": priorities,
                "probe_kind": "deterministic_equal_area_subtriangle_centroids",
                "inputs": [
                    "normal_nominal_CAD",
                    "unconfirmed_metadata_candidate_curves",
                    "already_returned_noisy_depths",
                ],
                "evaluation_reference_used_by_selector": False,
                "measurement_seed_used_by_selector": False,
                "nominal_correction": NOMINAL_CORRECTION,
            },
        )
        pair_frames = [
            f
            for f in frames
            if f["capture_id"]
            in {
                f"{sample_id}_d450_oblique_a00",
                f"{sample_id}_d450_oblique_opposite",
            }
        ]
        pair_covered = np.logical_or.reduce([f["covered"] for f in pair_frames])
        for strategy_index, strategy in enumerate(STRATEGIES):
            observed, covered = (
                baseline_observed.copy(),
                baseline_covered.copy(),
            )
            supplementary_covered = np.zeros(len(reference.points_m), bool)
            visible_union, selected_measurable = (
                baseline_visible.copy(),
                baseline_measurable.copy(),
            )
            clouds, captures, selected, score_rows, progress = (
                [baseline_points],
                [],
                [],
                [],
                [],
            )
            destination = output / "fusion" / sample_id / strategy
            destination.mkdir(parents=True)
            region_rows.extend(
                _region_metrics(
                    reference,
                    covered,
                    sample_id=sample_id,
                    strategy=strategy,
                    stage="baseline_all_saved",
                )
            )
            for step in range(budget):
                choice, scores = select_view(
                    strategy, step, predictions, weights, observed, selected
                )
                view, surface, transform = (
                    views[choice],
                    surfaces[choice],
                    transforms[choice],
                )
                before = covered.copy()
                previous_observed = observed.copy()
                record = next(
                    r
                    for r in candidate_records
                    if r["sample_id"] == sample_id and r["pool_index"] == choice
                )
                capture_id = (
                    f"{sample_id}_{strategy}_f{step + 1:02d}_{view.view_id}"
                )
                row, observation, frame_covered = _capture(
                    output,
                    capture_id,
                    Condition(sample_id, view.standoff_mm, view.view_id),
                    0,
                    "followup",
                    surface,
                    transform,
                    calibration,
                    noise,
                    independent_seed(
                        seed,
                        70 + sample_index * len(STRATEGIES) + strategy_index,
                        step,
                    ),
                    reference,
                    mesh,
                    record["calibration"],
                    extra_metadata={
                        "strategy": strategy,
                        "step": step + 1,
                        "pool_index": choice,
                        "nominal_preview": record["preview"],
                        "nominal_correction": NOMINAL_CORRECTION,
                        "robot_reachability": "not_evaluated",
                    },
                )
                covered |= frame_covered
                supplementary_covered |= frame_covered
                visible, measurable = project_cad_targets(
                    mesh, reference, surface, transform, calibration
                )
                visible_union |= visible
                selected_measurable |= measurable
                observed |= measured_target_mask(
                    mesh,
                    targets,
                    surface,
                    observation.depth_m,
                    transform,
                    calibration,
                )
                selected.append(choice)
                clouds.append(observation.points_workpiece_m)
                captures.append(row)
                all_captures.append(row)
                pair_covered_after = pair_covered | supplementary_covered
                score_rows.append(
                    {
                        "step": step + 1,
                        "pool_index": choice,
                        "view_id": view.view_id,
                        "predicted_unobserved_weight": float(scores[choice]),
                        "all_candidate_scores": scores.tolist(),
                        "observed_probe_count_before": int(
                            previous_observed.sum()
                        ),
                        "new_observed_probe_count": int(
                            (observed & ~previous_observed).sum()
                        ),
                        "measured_probe_weight_gain": float(
                            weights[observed & ~previous_observed].sum()
                        ),
                    }
                )
                progress.append(
                    {
                        "step": step + 1,
                        "capture_id": capture_id,
                        "raw_valid_points": row["valid_points"],
                        "raw_geometric_hits": row["geometric_hit_pixels"],
                        "new_covered_reference_samples": int(
                            (covered & ~before).sum()
                        ),
                        "root_new_covered_samples": int(
                            (
                                reference.regions["candidate_root_region"]
                                & covered
                                & ~before
                            ).sum()
                        ),
                        "root_covered_samples": int(
                            (
                                reference.regions["candidate_root_region"]
                                & covered
                            ).sum()
                        ),
                        "edge_new_covered_samples": int(
                            (
                                reference.regions["nominal_edge_band"]
                                & covered
                                & ~before
                            ).sum()
                        ),
                        "edge_covered_samples": int(
                            (
                                reference.regions["nominal_edge_band"] & covered
                            ).sum()
                        ),
                    }
                )
            np.savez_compressed(
                destination / "observed_union.npz",
                points_workpiece_m=np.vstack(clouds),
                frame_point_offsets=np.cumsum([0, *[len(c) for c in clouds]]),
                covered_reference_samples=covered,
                still_missing_reference_samples=~covered,
                original_oblique_pair_plus_followup_covered=pair_covered_after,
                visible_reference_samples=visible_union,
                observed_cad_probes=observed,
                pool_visible_reference_samples=pool_visible,
                pool_measurable_reference_samples=pool_measurable,
                selected_measurable_reference_samples=selected_measurable,
            )
            _json(destination / "selection_trace.json", score_rows)
            _csv(destination / "progress.csv", progress)
            _json(
                destination / "root_bins.json", _root_bins(reference, covered)
            )
            region_rows.extend(
                _region_metrics(
                    reference,
                    covered,
                    sample_id=sample_id,
                    strategy=strategy,
                    stage="after_followup",
                )
            )
            region_rows.extend(
                _region_metrics(
                    reference,
                    pair_covered,
                    sample_id=sample_id,
                    strategy=strategy,
                    stage="original_oblique_pair",
                )
            )
            region_rows.extend(
                _region_metrics(
                    reference,
                    pair_covered_after,
                    sample_id=sample_id,
                    strategy=strategy,
                    stage="oblique_pair_plus_followup",
                )
            )
            reason_masks = {
                "not_first_hit_visible_in_declared_pool_or_baseline": ~(
                    pool_visible | baseline_visible
                ),
                "visible_but_no_eligible_pool_or_baseline_pixel": (
                    pool_visible | baseline_visible
                )
                & ~(pool_measurable | baseline_measurable),
                "eligible_only_at_unselected_station": (
                    pool_measurable | baseline_measurable
                )
                & ~selected_measurable,
                "eligible_selected_but_no_accepted_return": selected_measurable,
            }
            for name, mask in reference.regions.items():
                diagnostics.append(
                    {
                        "sample_id": sample_id,
                        "strategy": strategy,
                        "region": name,
                        "missing_denominator": int((mask & ~covered).sum()),
                        **{
                            reason: int((reason_mask & mask & ~covered).sum())
                            for reason, reason_mask in reason_masks.items()
                        },
                    }
                )
            np.savez_compressed(
                destination / "missing_reference_samples.npz",
                points_m=reference.points_m[~covered],
                face_index=reference.face_index[~covered],
                original_reference_index=np.flatnonzero(~covered),
                **{name: mask[~covered] for name, mask in reason_masks.items()},
            )
            results.append(
                {
                    "sample_id": sample_id,
                    "strategy": strategy,
                    "baseline_frames": len(frames),
                    "baseline_raw_points": len(baseline_points),
                    "supplement_frames": budget,
                    "supplement_raw_points": sum(
                        r["valid_points"] for r in captures
                    ),
                    "fused_raw_points": sum(len(c) for c in clouds),
                    "new_stations": budget,
                    "simulated_repositions_including_first": budget,
                    "extra_linear_slide_scan_frames": 0,
                    "fixed_station_repeats": 0,
                    "nominal_preview_count_shared_between_strategies": len(
                        views
                    ),
                    "robot_movements_executed": 0,
                    "robot_reachability_evaluated": False,
                    "capture_ids": [r["capture_id"] for r in captures],
                    "fusion": str(
                        (destination / "observed_union.npz").relative_to(output)
                    ),
                }
            )
        print(
            f"{sample_id}: completed both {budget}-frame strategies", flush=True
        )
    _json(output / "candidate_stations.json", candidate_records)
    _json(output / "captures.json", all_captures)
    _csv(output / "region_metrics.csv", region_rows)
    _csv(output / "residual_diagnostics.csv", diagnostics)
    summary = {
        "source": str(source),
        "output": str(output),
        "measurement_seed": seed,
        "budget_frames_per_strategy_per_sample": budget,
        "counts": {
            "source_nominal_frames": len(rows),
            "new_independent_measurement_frames": len(all_captures),
            "strategies": len(STRATEGIES),
            "samples": len(SAMPLE_IDS),
            "normal_CAD_planning_previews": len(candidate_records),
            "physical_samples_acquired": 0,
        },
        "strategies": list(STRATEGIES),
        "results": results,
        "nominal_correction": NOMINAL_CORRECTION,
        "coverage_gate": {
            "point_distance_m": 0.0015,
            "local_plane_distance_m": 0.00001,
            "normal_dot_minimum": 0.98,
            "evaluation_reference": "unchanged_matrix_03_area_uniform_samples",
        },
        "runtime": {
            "seconds": time.perf_counter() - started,
            "threads": {
                k: os.environ[k]
                for k in (
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                )
            },
            "mujoco_imported": "mujoco" in sys.modules,
            "torch_imported": "torch" in sys.modules,
        },
        "limitations": [
            "仅照片近似正常名义CAD上的多视角光栅观测；三件实物及真实薄厚、根部与去除边界未测量。",
            "全部主场景是正常结构对照；无缺陷分类、材料去除、正常/缺陷识别准确率或磨后放行结论。",
            "候选曲线是未确认的正常保留结构；名义边缘带覆盖不能替代真实薄片双面/厚度观测。",
            "内腔、背面、底面均保留在原评估分母；有限站位与预算下缺测不填充。",
            "相机内外参、零畸变、噪声/丢点、CAD到工件恒等correction均为显式模拟假设，未拟合现场标定。",
            "未验证机器人IK、夹具遮挡、线缆、碰撞、扫拍滑动行程或机械臂可达；仿真相机换站不是机器人运动。",
            "下方与背面相机位置是假设的光学站位，现场可能需要重新装夹；0.6秒仅规格中的单帧时间。",
            "484×366为文档原分辨率每轴1/4；亚像素真实薄边、结构光双目、反光、曝光和SDK未模拟。",
            "单次独立噪声实现只比较本预算内结果，不能将策略差异认定为统计显著优势。",
        ],
    }
    _json(output / "summary.json", summary)
    _write_report(output, summary, region_rows, diagnostics)
    return summary


def _write_report(output, summary, metrics, diagnostics):
    def row(sample, strategy, stage, region):
        return next(
            r
            for r in metrics
            if (r["sample_id"], r["strategy"], r["stage"], r["region"])
            == (sample, strategy, stage, region)
        )

    lines = [
        "# 未测站位补充采集与融合",
        "",
        f"原数据来自 `{summary['source']}`，保留原文件及固定评估分母。两策略每件各补 {summary['budget_frames_per_strategy_per_sample']} 帧，共 {summary['counts']['new_independent_measurement_frames']} 个独立噪声观测。所有融合点只来自有效带噪深度反投影。",
        "",
        "初始数据包含matrix_03的18帧主矩阵、18帧对侧和s03额外10帧，排除合成薄片对照。s01/s02各12帧，s03共22帧；同件两策略使用完全相同的已有数据。旧数据合并收益不算补拍增量。",
        "",
        "固定多角：依次在仰角0°、75°、-60°，各取方位0°/90°/180°/270°。自适应：从方位每45°、仰角-60°/-20°/0°/40°/75°的40站中，按正常CAD候选曲线与已测覆盖逐帧贪心选择。两者采用同一池、320 mm最近名义顶点Z、300–600 mm量程、相同484×366内参及原噪声模型；均不重复旧站。",
        "",
        "自适应目标为正常CAD确定性子三角重心，各自按面积加权，权重分配为全表面0.1、正常面0.2、名义边带0.3、各根部合计0.4。预测使用正常CAD光栅首交、量程和入射门限；已测状态必须由采到的有限深度更新。原矩阵的随机评估样本及其覆盖掩膜不进入选择器，独立测量种子只用于噪声/丢点。规划预览每件40次共享，不算传感器拍照。",
        "",
        "评估保持原样：全表面每件30000个固定面积样本，根部4 mm、边带1.5 mm、正常面距曲线>8 mm；首交局部平面10 μm/法向点积>0.98及测点距离≤1.5 mm。背面、内腔、底面仍在分母中，未改阈值或重采评估点。",
        "",
        "| 工件 | 策略 | 旧帧/旧原始点 | 新帧/新原始点 | 根部：旧→新/分母 | 根部增量 | 边带：旧→新/分母 | 正常面：旧→新/分母 |",
        "| --- | --- | ---: | ---: | --- | ---: | --- | --- |",
    ]
    labels = {
        "fixed_multi_angle": "固定多角",
        "cad_observed_greedy": "CAD+已测覆盖",
    }
    for result in summary["results"]:
        s, strategy = result["sample_id"], result["strategy"]
        pairs = [
            (
                row(s, strategy, "baseline_all_saved", region),
                row(s, strategy, "after_followup", region),
            )
            for region in (
                "candidate_root_region",
                "nominal_edge_band",
                "normal_surface",
            )
        ]
        values = [
            f"{a['covered']}→{b['covered']}/{a['denominator']} ({a['coverage_fraction']:.2%}→{b['coverage_fraction']:.2%})"
            for a, b in pairs
        ]
        lines.append(
            f"| {s} | {labels[strategy]} | {result['baseline_frames']}/{result['baseline_raw_points']} | {result['supplement_frames']}/{result['supplement_raw_points']} | {values[0]} | +{pairs[0][1]['covered'] - pairs[0][0]['covered']} | {values[1]} | {values[2]} |"
        )
    lines.extend(
        [
            "",
            "## 原斜视双侧缺口",
            "",
            "| 工件 | 策略 | 原450 mm斜视双侧根部 | 仅原双侧+本策略新帧根部 | 边带：原双侧→加新帧 |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for result in summary["results"]:
        s, strategy = result["sample_id"], result["strategy"]
        a, b = [
            row(s, strategy, stage, "candidate_root_region")
            for stage in ("original_oblique_pair", "oblique_pair_plus_followup")
        ]
        e, f = [
            row(s, strategy, stage, "nominal_edge_band")
            for stage in ("original_oblique_pair", "oblique_pair_plus_followup")
        ]
        lines.append(
            f"| {s} | {labels[strategy]} | {a['covered']}/{a['denominator']} ({a['coverage_fraction']:.2%}) | {b['covered']}/{b['denominator']} ({b['coverage_fraction']:.2%}) | {e['covered']}→{f['covered']}/{e['denominator']} |"
        )
    lines.extend(
        [
            "",
            "s01原300/450 mm单侧斜视边带都是0/500；此处双侧起点另列，不能混用。",
            "",
            "## 剩余缺测的有限站位诊断",
            "",
            "下表分母为补拍后仍缺的参考点，四类互斥且计数相加等于缺测数。未首交可见仅对声明的40站及已有站成立，不能称为所有视向都不可见。正常CAD预览只诊断原因，不用来补观测。",
            "",
            "| 工件 | 策略 | 区域 | 仍缺 | 池内/旧站不首交可见 | 可见但量程/入射/像素间距不合格 | 仅未选站可测 | 已选可测但无合格返回 |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in diagnostics:
        if r["region"] in (
            "whole_surface",
            "candidate_root_region",
            "nominal_edge_band",
        ):
            lines.append(
                f"| {r['sample_id']} | {labels[r['strategy']]} | {r['region']} | {r['missing_denominator']} | {r['not_first_hit_visible_in_declared_pool_or_baseline']} | {r['visible_but_no_eligible_pool_or_baseline_pixel']} | {r['eligible_only_at_unselected_station']} | {r['eligible_selected_but_no_accepted_return']} |"
            )
    lines.extend(
        [
            "",
            "每策略每件的仿真相机换站（含首次从旧站转入）等于新帧预算；额外直线滑动扫拍0次、同站重复0次、机器人动作0次。相机位移/旋转来自保存的外参，可复算；未把这些计为机器人滑动。上下/背面站位没有机械臂可达、工装遮挡或重新装夹验证。",
            "",
            "名义correction使用已知合成坐标的恒等变换，记录于summary及每帧，明确不是标定、配准或几何修正结果。",
            "",
            "## 数据与复现",
            "",
            "`captures/followup/`保留NaN深度、缺测原因、原UV、相机点/工件点、PLY和逐帧评估。`fusion/`只连接旧/新原始测点并取覆盖并集，保留帧偏移、每步增量、根部48段原始计数、剩余点坐标与原因。`planning/`保存正常CAD探针、共享候选预览与预测，`selection_trace.json`保留各轮全部候选分数。正常CAD探针及理想深度没有加入融合。",
            "",
            "```bash",
            "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\",
            ".venv/bin/python -m daiyi_grinding.sample_view_selection \\",
            f"  --source {summary['source']} \\",
            f"  --output {FOLLOWUP_ROOT}/NEW_RUN \\",
            f"  --seed {summary['measurement_seed']} --budget {summary['budget_frames_per_strategy_per_sample']}",
            "",
            "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\",
            f".venv/bin/python -m daiyi_grinding.sample_view_selection --audit {output}",
            "```",
            "",
            "## 限制",
            "",
            *[f"- {limitation}" for limitation in summary["limitations"]],
            "",
        ]
    )
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def audit_experiment(output):
    """Recompute saved returns, seeds, unions, scores and unchanged sources."""
    output = Path(output).resolve()
    summary = _load_json(output / "summary.json")
    source = Path(summary["source"])
    for binding in _load_json(output / "input_bindings.json"):
        if _sha256(binding["path"]) != binding["sha256"]:
            raise AssertionError(f"Source changed: {binding['path']}")
    for binding in _load_json(output / "source_bindings.json"):
        assert _sha256(output / binding["snapshot"]) == binding["sha256"]
    rows, candidates = (
        _load_json(output / "captures.json"),
        _load_json(output / "candidate_stations.json"),
    )
    sample_data = {
        s: _load_sample(source, s, _source_rows(source), set())
        for s in SAMPLE_IDS
    }
    baseline_recomputed = 0
    for sample_id, data in sample_data.items():
        mesh, _, reference, frames, _, _, _, calibration, _, _ = data
        for frame in frames:
            surface = _load_surface(frame["surface_path"])
            covered = measured_target_mask(
                mesh,
                reference,
                surface,
                frame["depth_m"],
                frame["transform"],
                calibration,
            )
            np.testing.assert_array_equal(covered, frame["covered"])
            baseline_recomputed += 1
        targets, _, _, _ = normal_cad_probes(mesh, data[1])
        observed = np.zeros(len(targets.points_m), bool)
        for frame in frames:
            observed |= measured_target_mask(
                mesh,
                targets,
                _load_surface(frame["surface_path"]),
                frame["depth_m"],
                frame["transform"],
                calibration,
            )
        with np.load(output / f"planning/{sample_id}/baseline.npz") as a:
            np.testing.assert_array_equal(observed, a["observed_cad_probes"])
        with np.load(
            output / f"planning/{sample_id}/candidate_predictions.npz"
        ) as a:
            predictions = a["measurable_cad_probes"]
        for candidate in candidates:
            if candidate["sample_id"] != sample_id:
                continue
            transform = np.asarray(
                _load_json(output / candidate["calibration"]["path"])[
                    "T_camera_workpiece_m"
                ]
            )
            eligible = project_cad_targets(
                mesh,
                targets,
                _load_surface(output / candidate["preview"]),
                transform,
                calibration,
            )[1]
            np.testing.assert_array_equal(
                eligible, predictions[candidate["pool_index"]]
            )
    for row in rows:
        raw_path = output / row["raw_depth_cloud"]
        assert _sha256(raw_path) == row["raw_depth_cloud_sha256"]
        camera = _load_json(output / row["calibration"]["path"])
        assert (
            _sha256(output / row["calibration"]["path"])
            == row["calibration"]["sha256"]
        )
        transform = np.asarray(camera["T_camera_workpiece_m"])
        calibration = CameraCalibration(camera["width"], camera["height"])
        surface = _load_surface(output / row["nominal_preview"])
        replay = observe_surface(
            surface,
            transform,
            calibration,
            NoiseModel(**row["noise_model"]),
            row["rng_seed"],
        )
        with np.load(raw_path) as a:
            points, uv = backproject(a["depth_m"], calibration)
            np.testing.assert_array_equal(points, a["points_camera_m"])
            np.testing.assert_array_equal(uv, a["pixels_uv"])
            np.testing.assert_array_equal(
                (points - transform[:3, 3]) @ transform[:3, :3],
                a["points_workpiece_m"],
            )
            np.testing.assert_array_equal(
                np.isfinite(a["depth_m"]), a["missing_reason"] == 0
            )
            np.testing.assert_array_equal(replay.depth_m, a["depth_m"])
            np.testing.assert_array_equal(
                replay.missing_reason, a["missing_reason"]
            )
            assert len(points) == row["valid_points"]
    for result in summary["results"]:
        sample_id, strategy = result["sample_id"], result["strategy"]
        data = sample_data[sample_id]
        (
            mesh,
            geometry,
            reference,
            frames,
            points,
            covered,
            _,
            calibration,
            _,
            _,
        ) = data
        targets, _, weights, _ = normal_cad_probes(mesh, geometry)
        with np.load(output / f"planning/{sample_id}/baseline.npz") as a:
            observed = a["observed_cad_probes"].copy()
        with np.load(
            output / f"planning/{sample_id}/candidate_predictions.npz"
        ) as a:
            predictions = a["measurable_cad_probes"]
        trace_path = (output / result["fusion"]).with_name(
            "selection_trace.json"
        )
        trace = _load_json(trace_path)
        clouds, selected = [points], []
        for step, capture_id in enumerate(result["capture_ids"]):
            choice, scores = select_view(
                strategy, step, predictions, weights, observed, selected
            )
            row = next(r for r in rows if r["capture_id"] == capture_id)
            assert choice == row["pool_index"] == trace[step]["pool_index"]
            np.testing.assert_allclose(
                scores, trace[step]["all_candidate_scores"], atol=1e-15, rtol=0
            )
            station = next(
                c
                for c in candidates
                if c["sample_id"] == sample_id and c["pool_index"] == choice
            )
            transform = np.asarray(
                _load_json(output / station["calibration"]["path"])[
                    "T_camera_workpiece_m"
                ]
            )
            assert not any(
                np.allclose(transform, f["transform"], atol=1e-10, rtol=0)
                for f in frames
            )
            surface = _load_surface(output / station["preview"])
            with np.load(output / row["raw_depth_cloud"]) as a:
                observed |= measured_target_mask(
                    mesh, targets, surface, a["depth_m"], transform, calibration
                )
                clouds.append(a["points_workpiece_m"])
                frame_covered = measured_target_mask(
                    mesh,
                    reference,
                    surface,
                    a["depth_m"],
                    transform,
                    calibration,
                )
            with np.load(
                (output / row["raw_depth_cloud"]).with_name(
                    "evaluation_masks.npz"
                )
            ) as a:
                np.testing.assert_array_equal(
                    frame_covered, a["covered_reference_samples"]
                )
            covered = covered | frame_covered
            selected.append(choice)
        with np.load(output / result["fusion"]) as a:
            np.testing.assert_array_equal(
                np.vstack(clouds), a["points_workpiece_m"]
            )
            np.testing.assert_array_equal(
                covered, a["covered_reference_samples"]
            )
            np.testing.assert_array_equal(
                ~covered, a["still_missing_reference_samples"]
            )
            np.testing.assert_array_equal(observed, a["observed_cad_probes"])
            np.testing.assert_array_equal(
                np.cumsum([0, *[len(c) for c in clouds]]),
                a["frame_point_offsets"],
            )
    import csv

    with (output / "residual_diagnostics.csv").open() as stream:
        for r in csv.DictReader(stream):
            assert int(r["missing_denominator"]) == sum(
                int(v)
                for k, v in r.items()
                if k
                not in {
                    "sample_id",
                    "strategy",
                    "region",
                    "missing_denominator",
                }
            )
    return {
        "passed": True,
        "baseline_frames_recomputed": baseline_recomputed,
        "new_frames_exactly_replayed": len(rows),
        "strategy_fusions_and_selection_traces_verified": len(
            summary["results"]
        ),
        "source_hashes_unchanged": True,
        "finite_depth_backprojection_and_missing_pixels_verified": True,
        "fusion_contains_only_raw_measured_points": True,
        "coverage_union_and_fixed_denominators_verified": True,
        "residual_reason_partition_verified": True,
        "robot_reachability_verified": False,
        "mujoco_imported": "mujoco" in sys.modules,
        "torch_imported": "torch" in sys.modules,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=2026120207)
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args(argv)
    if args.audit:
        print(
            json.dumps(
                audit_experiment(args.audit), ensure_ascii=False, indent=2
            )
        )
    elif args.output:
        run_experiment(
            args.output, source=args.source, seed=args.seed, budget=args.budget
        )
    else:
        parser.error("--output or --audit is required")


if __name__ == "__main__":
    main()
