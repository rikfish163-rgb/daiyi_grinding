"""Observable-only CPU root estimators and separately scored supervision.

Coordinates at public boundaries are metres. Dimensions, model targets and
reported errors are millimetres. Saved point labels, normals and root fields
are supervision, never observation features.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

FEATURE_NAMES = (
    "log_point_count",
    "mean_height_mm",
    "height_std_mm",
    "height_p90_mm",
    "height_max_mm",
    "lateral_span_mm",
    "lateral_std_mm",
    "height_weighted_lateral_mm",
    "low_quartile_lateral_mm",
    "lateral_height_covariance_mm2",
)


@dataclass(frozen=True)
class RootConfig:
    """Fixed observable support gates shared by both estimators."""

    positive_height_mm: float = 1.0
    connection_mm: float = 3.5
    minimum_component_points: int = 5
    minimum_length_mm: float = 8.0
    minimum_aspect_ratio: float = 2.5
    section_spacing_mm: float = 2.0
    maximum_segment_mm: float = 4.0
    maximum_correction_mm: float = 3.0

    def __post_init__(self):
        values = [
            self.positive_height_mm,
            self.connection_mm,
            self.minimum_length_mm,
            self.minimum_aspect_ratio,
            self.section_spacing_mm,
            self.maximum_segment_mm,
            self.maximum_correction_mm,
        ]
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError(
                "Root dimensions and support gates must be positive"
            )
        if (
            type(self.minimum_component_points) is not int
            or self.minimum_component_points < 3
        ):
            raise ValueError("A root component requires at least three points")


@dataclass(frozen=True)
class RootPrediction:
    """Ordered centres; adjacent rows connect only within the same track."""

    points_m: np.ndarray
    track_ids: np.ndarray

    def __post_init__(self):
        points = np.asarray(self.points_m, dtype=float)
        tracks = np.asarray(self.track_ids)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or not np.isfinite(points).all()
            or tracks.shape != (len(points),)
            or (len(tracks) and not np.issubdtype(tracks.dtype, np.integer))
            or (
                len(tracks)
                and (tracks.min() < 0 or np.any(np.diff(tracks) < 0))
            )
        ):
            raise ValueError(
                "Root prediction requires finite XYZ and ordered tracks"
            )
        object.__setattr__(self, "points_m", points)
        object.__setattr__(self, "track_ids", tracks.astype(int))


@dataclass(frozen=True)
class RootCandidates:
    """CAD-projected section centres and features computed from observed XYZ."""

    points_m: np.ndarray
    normals: np.ndarray
    tangents: np.ndarray
    lateral: np.ndarray
    features: np.ndarray
    track_ids: np.ndarray
    diagnostics: dict
    config: RootConfig

    def geometric_prediction(self):
        """Return the uncorrected section-centroid estimate."""
        return RootPrediction(self.points_m, self.track_ids)


@dataclass(frozen=True)
class RootOffsetRegressor:
    """Small ridge regressor fitted only to training-mother supervision."""

    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    ridge: float

    @classmethod
    def fit(cls, features, target_offsets_mm, *, ridge=1.0):
        """Fit ten observable features and an intercept with CPU least squares."""
        x = np.asarray(features, dtype=float)
        y = np.asarray(target_offsets_mm, dtype=float)
        if (
            x.ndim != 2
            or x.shape[1] != len(FEATURE_NAMES)
            or not len(x)
            or y.shape != (len(x),)
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
            or not np.isfinite(ridge)
            or ridge < 0
        ):
            raise ValueError(
                "Training requires finite features and offset targets"
            )
        mean = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale < 1e-10] = 1.0
        design = np.column_stack([np.ones(len(x)), (x - mean) / scale])
        penalty = np.eye(design.shape[1]) * np.sqrt(ridge)
        penalty[0, 0] = 0
        weights = np.linalg.lstsq(
            np.vstack([design, penalty]),
            np.concatenate([y, np.zeros(len(penalty))]),
            rcond=None,
        )[0]
        return cls(mean, scale, weights, float(ridge))

    def predict_offsets(self, features):
        """Predict millimetre corrections without updating training statistics."""
        x = np.asarray(features, dtype=float)
        if (
            x.ndim != 2
            or x.shape[1] != len(FEATURE_NAMES)
            or not np.isfinite(x).all()
        ):
            raise ValueError("Prediction requires finite observable features")
        design = np.column_stack(
            [np.ones(len(x)), (x - self.mean) / self.scale]
        )
        return design @ self.weights

    def predict(self, candidates, projector):
        """Correct transverse centre bias while preserving missing sections."""
        if not len(candidates.points_m):
            return candidates.geometric_prediction()
        offsets = np.clip(
            self.predict_offsets(candidates.features),
            -candidates.config.maximum_correction_mm,
            candidates.config.maximum_correction_mm,
        )
        points = (
            candidates.points_m + candidates.lateral * offsets[:, None] / 1000
        )
        points = projector.project(points)[0]
        tracks = np.zeros(len(points), dtype=int)
        for index in range(1, len(points)):
            split = (
                candidates.track_ids[index] != candidates.track_ids[index - 1]
                or np.linalg.norm(points[index] - points[index - 1]) * 1000
                > candidates.config.maximum_segment_mm
            )
            tracks[index] = tracks[index - 1] + int(split)
        return RootPrediction(points, tracks)

    def record(self):
        """Return the complete reusable model without frozen-weight changes."""
        return {
            "kind": "CPU standardized ridge transverse-offset regressor",
            "feature_names": list(FEATURE_NAMES),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "weights": self.weights.tolist(),
            "ridge": self.ridge,
            "coefficient_count": len(self.weights),
        }


def load_observation(path):
    """Load only measured XYZ, including from bundles with poisoned labels."""
    with np.load(Path(path), allow_pickle=False) as arrays:
        points = np.asarray(arrays["points_m"], dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not len(points)
        or not np.isfinite(points).all()
    ):
        raise ValueError("Observation requires finite, nonempty XYZ rows")
    return points


def voxel_centroids(points_m, *, spacing_mm=2.0):
    """Average XYZ within fixed-origin metric voxels, before feature extraction."""
    points = np.asarray(points_m, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not np.isfinite(points).all()
        or not np.isfinite(spacing_mm)
        or spacing_mm <= 0
    ):
        raise ValueError(
            "Voxel sampling requires finite XYZ and positive spacing"
        )
    if not len(points):
        return points.copy()
    _, groups, counts = np.unique(
        np.floor(points * 1000 / spacing_mm).astype(np.int64),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    return np.column_stack(
        [
            np.bincount(groups, weights=points[:, axis]) / counts
            for axis in range(3)
        ]
    )


def validate_mother_split(training, held_out):
    """Reject shared mother identity or shared CAD under a renamed identity."""
    if not training or not held_out:
        raise ValueError("Both mother-part splits require samples")
    train_ids = {row["workpiece_id"] for row in training}
    test_ids = {row["workpiece_id"] for row in held_out}
    train_cads = {row["cad_sha256"] for row in training}
    test_cads = {row["cad_sha256"] for row in held_out}
    if train_ids & test_ids:
        raise ValueError("Training and evaluation share a mother part")
    if train_cads & test_cads:
        raise ValueError("Training and evaluation share the same CAD")
    return {
        "train_mothers": sorted(train_ids),
        "evaluation_mothers": sorted(test_ids),
        "train_cad_sha256": sorted(train_cads),
        "evaluation_cad_sha256": sorted(test_cads),
        "disjoint": True,
    }


def _empty_candidates(config, diagnostics):
    xyz = np.empty((0, 3), dtype=float)
    return RootCandidates(
        xyz,
        xyz.copy(),
        xyz.copy(),
        xyz.copy(),
        np.empty((0, len(FEATURE_NAMES))),
        np.empty(0, dtype=int),
        diagnostics,
        config,
    )


def extract_root_candidates(points_m, projector, config=RootConfig()):
    """Find elongated positive components without labels, roots or oracle ROI.

    The nominal CAD is an explicit common prior. Both algorithms receive this
    same candidate stage. Empty sections and separated components remain
    separate tracks; no global spline bridges their missing observations.
    """
    points = np.asarray(points_m, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not np.isfinite(points).all()
    ):
        raise ValueError("Root extraction requires finite XYZ rows")
    diagnostics = {
        "observation_points": len(points),
        "positive_points": 0,
        "components": 0,
        "accepted_components": 0,
        "rejected_small_components": 0,
        "rejected_shape_components": 0,
    }
    if not len(points):
        return _empty_candidates(config, diagnostics)
    bases, _, faces = projector.project(points)
    normals = np.asarray(projector.mesh.face_normals[faces])
    height_mm = np.einsum("ij,ij->i", points - bases, normals) * 1000
    positive = height_mm > config.positive_height_mm
    diagnostics["positive_points"] = int(positive.sum())
    if positive.sum() < config.minimum_component_points:
        return _empty_candidates(config, diagnostics)
    bases, normals, height_mm = (
        bases[positive],
        normals[positive],
        height_mm[positive],
    )
    pairs = cKDTree(bases).query_pairs(
        config.connection_mm / 1000, output_type="ndarray"
    )
    row = np.concatenate([pairs[:, 0], pairs[:, 1]])
    col = np.concatenate([pairs[:, 1], pairs[:, 0]])
    graph = coo_matrix(
        (np.ones(len(row), dtype=np.uint8), (row, col)),
        shape=(len(bases), len(bases)),
    ).tocsr()
    component_count, labels = connected_components(graph, directed=False)
    diagnostics["components"] = int(component_count)
    centers, frame_normals, tangents, lateral_axes, features, tracks = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    next_track = 0
    for component in range(component_count):
        mask = labels == component
        cloud = bases[mask]
        heights = height_mm[mask]
        component_normals = normals[mask]
        if len(cloud) < config.minimum_component_points:
            diagnostics["rejected_small_components"] += 1
            continue
        centered = cloud - cloud.mean(axis=0)
        values, vectors = np.linalg.eigh(centered.T @ centered / len(cloud))
        axis = vectors[:, -1]
        axis *= 1 if axis[np.abs(axis).argmax()] >= 0 else -1
        position_mm = centered @ axis * 1000
        aspect = np.sqrt(values[-1] / max(values[-2], 1e-20))
        if (
            np.ptp(position_mm) < config.minimum_length_mm
            or aspect < config.minimum_aspect_ratio
        ):
            diagnostics["rejected_shape_components"] += 1
            continue
        diagnostics["accepted_components"] += 1
        bins = np.floor(
            (position_mm - position_mm.min()) / config.section_spacing_mm
            + 1e-10
        ).astype(int)
        previous_bin, previous_center = None, None
        track = next_track
        for section in np.unique(bins):
            local = bins == section
            section_cloud = cloud[local]
            section_height = heights[local]
            center = section_cloud.mean(axis=0)
            normal = component_normals[local].mean(axis=0)
            normal_norm = np.linalg.norm(normal)
            if normal_norm <= 1e-10:
                continue
            normal /= normal_norm
            tangent = axis - normal * np.dot(axis, normal)
            tangent_norm = np.linalg.norm(tangent)
            if tangent_norm <= 1e-10:
                continue
            tangent /= tangent_norm
            lateral = np.cross(normal, tangent)
            v_mm = (section_cloud - center) @ lateral * 1000
            low = section_height <= np.quantile(section_height, 0.25)
            feature = [
                np.log1p(len(section_cloud)),
                section_height.mean(),
                section_height.std(),
                np.quantile(section_height, 0.9),
                section_height.max(),
                np.ptp(v_mm),
                v_mm.std(),
                np.average(v_mm, weights=section_height),
                v_mm[low].mean(),
                np.mean(v_mm * (section_height - section_height.mean())),
            ]
            if previous_bin is not None and (
                section != previous_bin + 1
                or np.linalg.norm(center - previous_center) * 1000
                > config.maximum_segment_mm
            ):
                track += 1
            centers.append(center)
            frame_normals.append(normal)
            tangents.append(tangent)
            lateral_axes.append(lateral)
            features.append(feature)
            tracks.append(track)
            previous_bin, previous_center = section, center
        next_track = track + 1
    if not centers:
        return _empty_candidates(config, diagnostics)
    return RootCandidates(
        np.asarray(centers),
        np.asarray(frame_normals),
        np.asarray(tangents),
        np.asarray(lateral_axes),
        np.asarray(features),
        np.asarray(tracks, dtype=int),
        diagnostics,
        config,
    )


def _prediction_segments(prediction):
    points, tracks = prediction.points_m, prediction.track_ids
    joined = tracks[:-1] == tracks[1:]
    # Degenerate segments retain isolated supported centres and endpoints.
    return (
        np.vstack([points[:-1][joined], points]),
        np.vstack([points[1:][joined], points]),
    )


def _segment_positions(query, starts, ends):
    direction = ends - starts
    length_squared = np.einsum("ij,ij->i", direction, direction)
    delta = query[:, None, :] - starts[None, :, :]
    fraction = np.divide(
        np.einsum("qsi,si->qs", delta, direction),
        length_squared[None, :],
        out=np.zeros((len(query), len(starts))),
        where=length_squared[None, :] > 0,
    )
    return (
        starts[None, :, :]
        + np.clip(fraction, 0, 1)[..., None] * direction[None, :, :]
    )


def _reference_segments(roots):
    return (
        np.vstack([root.points_m[:-1] for root in roots]),
        np.vstack([root.points_m[1:] for root in roots]),
    )


def _nearest_reference(query, roots):
    starts, ends = _reference_segments(roots)
    positions, distances = [], []
    for start in range(0, len(query), 128):
        batch = query[start : start + 128]
        candidates = _segment_positions(batch, starts, ends)
        distance = np.linalg.norm(candidates - batch[:, None, :], axis=2)
        nearest = distance.argmin(axis=1)
        positions.append(candidates[np.arange(len(batch)), nearest])
        distances.append(distance[np.arange(len(batch)), nearest])
    return np.vstack(positions), np.concatenate(distances)


def training_root_targets(candidates, roots, *, association_mm=5.0):
    """Bind training-only roots as offset targets after extracting features.

    The eligible mask is supervised training selection. Prediction never
    receives this mask, a root, or a reference-based candidate filter.
    """
    if not np.isfinite(association_mm) or association_mm <= 0:
        raise ValueError("Training association distance must be positive")
    count = len(candidates.points_m)
    if not roots or not count:
        return (
            candidates.features[:0],
            np.empty(0),
            {
                "candidate_count": count,
                "supervised_count": 0,
            },
        )
    nearest, distances = _nearest_reference(candidates.points_m, roots)
    eligible = distances * 1000 <= association_mm
    targets = np.einsum(
        "ij,ij->i",
        (nearest - candidates.points_m) * 1000,
        candidates.lateral,
    )
    return (
        candidates.features[eligible],
        targets[eligible],
        {
            "candidate_count": count,
            "supervised_count": int(eligible.sum()),
            "excluded_training_candidates": int((~eligible).sum()),
        },
    )


def _root_stations(roots, spacing_mm):
    rows = []
    for root_index, root in enumerate(roots):
        length_m = root.arc_m[-1]
        arc = np.arange(0, length_m + 1e-12, spacing_mm / 1000)
        if length_m - arc[-1] > 1e-10:
            arc = np.append(arc, length_m)
        points = np.column_stack(
            [
                np.interp(arc, root.arc_m, root.points_m[:, axis])
                for axis in range(3)
            ]
        )
        normals = np.column_stack(
            [
                np.interp(arc, root.arc_m, root.normals[:, axis])
                for axis in range(3)
            ]
        )
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        tangents = np.gradient(points, axis=0)
        tangents /= np.linalg.norm(tangents, axis=1)[:, None]
        lateral = np.cross(normals, tangents)
        lateral /= np.linalg.norm(lateral, axis=1)[:, None]
        for index in range(len(arc)):
            rows.append(
                (
                    root_index,
                    arc[index],
                    points[index],
                    tangents[index],
                    normals[index],
                    lateral[index],
                )
            )
    return rows


def _error_summary(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    return {
        "count": int(len(values)),
        "mae_mm": float(np.abs(values).mean()),
        "rmse_mm": float(np.sqrt(np.mean(values**2))),
        "p95_mm": float(np.quantile(np.abs(values), 0.95)),
        "max_mm": float(np.abs(values).max()),
    }


def score_root_predictions(
    prediction,
    roots,
    *,
    station_spacing_mm=2.0,
    within_mm=0.5,
    association_mm=5.0,
    longitudinal_mm=1.0,
):
    """Score only after prediction, retaining the full reference denominator.

    A reference station is associated within 5 mm in 3D and 1 mm along its
    tangent. The 0.5 mm acceptance statistic concerns transverse error; normal
    and 3D prediction precision are reported separately. Missing stations are
    failures in the full-denominator statistic, never zero-error observations.
    """
    gates = [station_spacing_mm, within_mm, association_mm, longitudinal_mm]
    if not np.isfinite(gates).all() or min(gates) <= 0:
        raise ValueError("Root scoring requires positive millimetre gates")
    if within_mm != 0.5:
        raise ValueError("The named within_0_5mm metric requires a 0.5 mm gate")
    root_rows = _root_stations(roots, station_spacing_mm)
    starts, ends = _prediction_segments(prediction)
    stations, lateral_errors, normal_errors = [], [], []
    for root_index, arc, point, tangent, normal, lateral in root_rows:
        match = None
        if len(starts):
            candidates = _segment_positions(point[None, :], starts, ends)[0]
            delta_mm = (candidates - point) * 1000
            distance_mm = np.linalg.norm(delta_mm, axis=1)
            valid = (distance_mm <= association_mm) & (
                np.abs(delta_mm @ tangent) <= longitudinal_mm + 1e-9
            )
            if valid.any():
                index = int(np.where(valid, distance_mm, np.inf).argmin())
                match = delta_mm[index]
                lateral_errors.append(float(match @ lateral))
                normal_errors.append(float(match @ normal))
        stations.append(
            {
                "root_index": root_index,
                "arc_mm": float(arc * 1000),
                "point_m": point.tolist(),
                "matched": match is not None,
                "lateral_error_mm": (
                    None if match is None else float(match @ lateral)
                ),
                "normal_error_mm": (
                    None if match is None else float(match @ normal)
                ),
                "within_0_5mm": (
                    match is not None
                    and abs(float(match @ lateral)) <= within_mm
                ),
            }
        )
    good = sum(row["within_0_5mm"] for row in stations)
    false_points = len(prediction.points_m)
    if roots and len(prediction.points_m):
        _, distances = _nearest_reference(prediction.points_m, roots)
        false_points = int((distances * 1000 > within_mm).sum())
    joined = prediction.track_ids[:-1] == prediction.track_ids[1:]
    lengths = np.linalg.norm(np.diff(prediction.points_m, axis=0), axis=1)
    return {
        "reference_stations": len(stations),
        "matched_stations": len(lateral_errors),
        "missing_stations": len(stations) - len(lateral_errors),
        "within_0_5mm": good,
        "within_0_5mm_fraction": good / len(stations) if stations else None,
        "conditional_within_0_5mm_fraction": (
            good / len(lateral_errors) if lateral_errors else None
        ),
        "lateral_error": _error_summary(lateral_errors),
        "normal_error": _error_summary(normal_errors),
        "predicted_points": len(prediction.points_m),
        "predicted_tracks": len(np.unique(prediction.track_ids)),
        "predicted_length_mm": float(lengths[joined].sum() * 1000),
        "false_positive_points_3d_0_5mm": false_points,
        "prediction_precision_3d_0_5mm": (
            1 - false_points / len(prediction.points_m)
            if len(prediction.points_m)
            else None
        ),
        "stations": stations,
    }
