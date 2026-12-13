"""Metric comparisons of point clouds in one known workpiece frame.

Inputs are metres. Distance thresholds and dimensional results explicitly use
millimetres. These measures compare supplied geometry; they neither register
scans nor establish that a synthetic shape represents a real casting defect.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


def _points(value, name, *, empty=False):
    points = np.asarray(value, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"{name} requires XYZ rows in metres")
    if not np.isfinite(points).all() or (not empty and not len(points)):
        raise ValueError(f"{name} requires finite, nonempty XYZ rows")
    return points


def point_cloud_fscore(generated_m, reference_m, thresholds_mm=(0.5, 1.0, 2.0)):
    """Return directional nearest-point coverage and its harmonic mean.

    Precision uses generated points as its denominator; recall uses reference
    points. Empty-reference similarity is undefined, including two empty
    clouds. A nonempty reference with no generated points has F-score zero.
    No alignment, scale normalization, deduplication or truth cropping occurs.
    """
    generated = _points(generated_m, "generated", empty=True)
    reference = _points(reference_m, "reference", empty=True)
    thresholds = np.asarray(thresholds_mm, dtype=float)
    if (
        thresholds.ndim != 1
        or not len(thresholds)
        or not np.isfinite(thresholds).all()
        or np.any(thresholds <= 0)
    ):
        raise ValueError("Distance thresholds must be positive millimetres")
    generated_distances = (
        cKDTree(reference).query(generated, workers=1)[0] * 1000
        if len(generated) and len(reference)
        else np.full(len(generated), np.inf)
    )
    reference_distances = (
        cKDTree(generated).query(reference, workers=1)[0] * 1000
        if len(generated) and len(reference)
        else np.full(len(reference), np.inf)
    )
    rows = []
    for threshold in thresholds:
        precision = (
            float(np.mean(generated_distances <= threshold))
            if len(generated) and len(reference)
            else (0.0 if len(reference) else None)
        )
        recall = (
            float(np.mean(reference_distances <= threshold))
            if len(reference)
            else None
        )
        fscore = (
            2 * precision * recall / (precision + recall)
            if recall is not None and precision + recall > 0
            else (0.0 if recall is not None else None)
        )
        rows.append(
            {
                "threshold_mm": float(threshold),
                "generated_points": len(generated),
                "reference_points": len(reference),
                "precision": precision,
                "recall": recall,
                "fscore": fscore,
            }
        )
    return rows


def contour_dtw(first, second, *, band=8):
    """Compare ordered 2D contours using Euclidean cost and bounded warping.

    The selected path minimizes summed cost, with diagonal-first tie breaking.
    Mean cost divides that sum by its path length. Units follow the supplied
    contours: millimetres for raw contours or dimensionless for normalized
    contours. Endpoints are fixed, so an arbitrary contour shift cannot rotate
    or translate itself into a perfect match.
    """
    first, second = np.asarray(first, float), np.asarray(second, float)
    if (
        first.ndim != 2
        or second.ndim != 2
        or first.shape[1:] != (2,)
        or second.shape[1:] != (2,)
        or not len(first)
        or not len(second)
        or not np.isfinite(first).all()
        or not np.isfinite(second).all()
    ):
        raise ValueError("DTW requires finite, nonempty ordered 2D contours")
    if type(band) is not int or band < abs(len(first) - len(second)):
        raise ValueError("DTW band must allow the endpoint length difference")
    costs = np.full((len(first) + 1, len(second) + 1), np.inf)
    lengths = np.zeros(costs.shape, dtype=int)
    costs[0, 0] = 0
    for row in range(1, len(first) + 1):
        for col in range(max(1, row - band), min(len(second), row + band) + 1):
            previous = ((row - 1, col - 1), (row - 1, col), (row, col - 1))
            chosen = min(previous, key=lambda index: costs[index])
            costs[row, col] = costs[chosen] + np.linalg.norm(
                first[row - 1] - second[col - 1]
            )
            lengths[row, col] = lengths[chosen] + 1
    total, length = float(costs[-1, -1]), int(lengths[-1, -1])
    return {
        "total_cost": total,
        "path_length": length,
        "mean_cost": total / length,
        "band": band,
    }


@dataclass(frozen=True)
class PartingLine:
    """An ordered candidate root with known outward normals, in metres."""

    points_m: np.ndarray
    normals: np.ndarray

    def __post_init__(self):
        points = _points(self.points_m, "parting line")
        normals = _points(self.normals, "parting-line normals")
        if len(points) < 2 or normals.shape != points.shape:
            raise ValueError("Root requires two points and one normal per row")
        segments = np.diff(points, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        norm_lengths = np.linalg.norm(normals, axis=1)
        if np.any(lengths <= 1e-12) or np.any(norm_lengths <= 1e-12):
            raise ValueError("Root segments and normals must have length")
        normals = normals / norm_lengths[:, None]
        tangents = segments / lengths[:, None]
        if np.max(np.abs(np.sum(normals[:-1] * tangents, axis=1))) > 0.01:
            raise ValueError("Outward root normals must be transverse")
        points, normals = points.copy(), normals.copy()
        points.setflags(write=False)
        normals.setflags(write=False)
        object.__setattr__(self, "points_m", points)
        object.__setattr__(self, "normals", normals)

    @property
    def arc_m(self):
        return np.r_[
            0.0,
            np.cumsum(np.linalg.norm(np.diff(self.points_m, axis=0), axis=1)),
        ]

    def coordinates(self, points_m):
        """Find exact closest segments, then local arc, lateral and height."""
        points = _points(points_m, "section cloud", empty=True)
        starts = self.points_m[:-1]
        segments = np.diff(self.points_m, axis=0)
        length2 = np.sum(segments**2, axis=1)
        arc = self.arc_m
        result = np.empty((len(points), 3), float)
        for begin in range(0, len(points), 256):
            chunk = points[begin : begin + 256]
            delta = chunk[:, None, :] - starts
            fraction = np.clip(
                np.einsum("ijk,jk->ij", delta, segments) / length2, 0, 1
            )
            projected = starts + fraction[..., None] * segments
            distances = np.sum((chunk[:, None, :] - projected) ** 2, axis=2)
            indices = np.argmin(distances, axis=1)
            rows = np.arange(len(chunk))
            factor = fraction[rows, indices]
            normal = (1 - factor[:, None]) * self.normals[indices] + factor[
                :, None
            ] * self.normals[indices + 1]
            tangent = segments[indices] / np.sqrt(length2[indices, None])
            # Orthogonalize the interpolated normal against this segment.
            normal -= np.sum(normal * tangent, axis=1)[:, None] * tangent
            normal /= np.linalg.norm(normal, axis=1)[:, None]
            lateral = np.cross(normal, tangent)
            displacement = chunk - projected[rows, indices]
            result[begin : begin + len(chunk)] = np.column_stack(
                [
                    arc[indices] + factor * np.sqrt(length2[indices]),
                    np.sum(displacement * lateral, axis=1),
                    np.sum(displacement * normal, axis=1),
                ]
            )
        return result


def _section_contour(lateral_mm, height_mm, samples, roundoff_mm):
    # Collapse neighboring lateral samples into an upper envelope. Different
    # longitudinal samples in a slab must not become a zigzag contour. Snap
    # only floating-point-sized boundary errors before assigning bins.
    scaled = lateral_mm / 0.04
    boundary = np.rint(scaled)
    scaled = np.where(
        np.abs(lateral_mm - boundary * 0.04) <= roundoff_mm, boundary, scaled
    )
    bins = np.floor(scaled).astype(int)
    groups = np.unique(bins)
    lateral = np.array([np.mean(lateral_mm[bins == key]) for key in groups])
    height = np.array([np.max(height_mm[bins == key]) for key in groups])
    if (
        len(lateral) < 3
        or np.ptp(lateral) < 1e-6
        or height.max() <= roundoff_mm
    ):
        return None, None
    sampled = np.linspace(lateral.min(), lateral.max(), samples)
    raw = np.column_stack([sampled, np.interp(sampled, lateral, height)])
    normalized = raw.copy()
    normalized[:, 0] = (
        normalized[:, 0] - (lateral.min() + lateral.max()) / 2
    ) / np.ptp(lateral)
    normalized[:, 1] /= height.max()
    return raw.tolist(), normalized.tolist()


def section_profiles(
    points_m,
    root,
    *,
    spacing_mm=2.0,
    minimum_points=6,
    contour_samples=32,
):
    """Measure equal-arc slabs without filling absent longitudinal sections.

    Height is maximum outward displacement in a supported slab. Thickness is
    the *observed lateral span*, not inferred plate wall thickness. Its
    two-flank flag requires samples on both sides of the supplied root.
    Contours interpolate only inside their observed lateral extent; no absent
    slab or invisible flank is completed.
    """
    if (
        not np.isfinite(spacing_mm)
        or spacing_mm <= 0
        or type(minimum_points) is not int
        or minimum_points < 3
        or type(contour_samples) is not int
        or contour_samples < 3
    ):
        raise ValueError("Section spacing and sample counts must be positive")
    points = _points(points_m, "section cloud", empty=True)
    coordinates = root.coordinates(points) * 1000
    length = float(root.arc_m[-1] * 1000)
    magnitude_m = max(
        np.max(np.abs(root.points_m)), np.max(np.abs(points), initial=0)
    )
    # Subtractions, interpolation and frame projections need a small multiple
    # of the input-coordinate ULP. This is an arithmetic tolerance, not a
    # sensor or shape tolerance. Arc accumulation also depends on root length.
    roundoff_mm = 64 * np.finfo(float).eps * magnitude_m * 1000
    arc_roundoff_mm = len(root.points_m) * roundoff_mm
    intervals = length / spacing_mm
    nearest = np.rint(intervals)
    if abs(length - nearest * spacing_mm) <= arc_roundoff_mm:
        intervals = nearest
    stations = np.linspace(0, length, max(1, int(np.ceil(intervals))) + 1)
    midpoints = (stations[:-1] + stations[1:]) / 2
    ids = np.searchsorted(
        midpoints, coordinates[:, 0] + arc_roundoff_mm, side="right"
    )
    rows = []
    for index, station in enumerate(stations):
        selected = coordinates[ids == index]
        supported = len(selected) >= minimum_points
        contour, normalized = None, None
        height, thickness = None, None
        both_flanks = False
        if supported:
            lateral, heights = selected[:, 1], selected[:, 2]
            peak = heights.max()
            height = float(peak) if peak > roundoff_mm else 0.0
            thickness = float(np.ptp(lateral))
            both_flanks = bool(lateral.min() < -0.02 and lateral.max() > 0.02)
            contour, normalized = _section_contour(
                lateral, heights, contour_samples, roundoff_mm
            )
        rows.append(
            {
                "station": index,
                "arc_mm": float(station),
                "point_count": len(selected),
                "supported": supported,
                "height_mm": height,
                "observed_thickness_mm": thickness,
                "two_flanks_observed": both_flanks,
                "contour_mm": contour,
                "normalized_contour": normalized,
            }
        )
    return {
        "length_mm": length,
        "requested_spacing_mm": float(spacing_mm),
        "actual_spacing_mm": float(stations[1] - stations[0]),
        "minimum_points": minimum_points,
        "contour_samples": contour_samples,
        "coordinate_roundoff_mm": float(roundoff_mm),
        "arc_roundoff_mm": float(arc_roundoff_mm),
        "sections": rows,
    }


def _errors(values):
    if not values:
        return {"count": 0, "rmse": None, "mae": None, "maximum_absolute": None}
    values = np.asarray(values, float)
    return {
        "count": len(values),
        "rmse": float(np.sqrt(np.mean(values**2))),
        "mae": float(np.mean(np.abs(values))),
        "maximum_absolute": float(np.max(np.abs(values))),
    }


def compare_sections(generated, reference):
    """Report dimensional and contour errors together with missing coverage."""
    first, second = generated["sections"], reference["sections"]
    if len(first) != len(second) or not np.allclose(
        [row["arc_mm"] for row in first],
        [row["arc_mm"] for row in second],
        rtol=0,
        atol=1e-8,
    ):
        raise ValueError("Section comparison requires the same root stations")
    pairs = [
        (a, b)
        for a, b in zip(first, second)
        if a["supported"] and b["supported"]
    ]
    two_flanks = [
        (a, b)
        for a, b in pairs
        if a["two_flanks_observed"] and b["two_flanks_observed"]
    ]
    contours = [
        (a, b)
        for a, b in pairs
        if a["contour_mm"] is not None and b["contour_mm"] is not None
    ]
    normalized = [
        contour_dtw(a["normalized_contour"], b["normalized_contour"])[
            "mean_cost"
        ]
        for a, b in contours
    ]
    raw = [
        contour_dtw(a["contour_mm"], b["contour_mm"])["mean_cost"]
        for a, b in contours
    ]
    supported_first = sum(row["supported"] for row in first)
    supported_second = sum(row["supported"] for row in second)
    return {
        "station_count": len(first),
        "generated_supported_sections": supported_first,
        "reference_supported_sections": supported_second,
        "joint_supported_sections": len(pairs),
        "joint_supported_fraction": len(pairs) / len(first),
        "reference_section_recall": (
            len(pairs) / supported_second if supported_second else None
        ),
        "reference_sections_missing_in_generated": supported_second
        - len(pairs),
        "generated_sections_missing_in_reference": supported_first - len(pairs),
        "joint_two_flank_sections": len(two_flanks),
        "height_mm": _errors(
            [a["height_mm"] - b["height_mm"] for a, b in pairs]
        ),
        "observed_thickness_mm": _errors(
            [
                a["observed_thickness_mm"] - b["observed_thickness_mm"]
                for a, b in pairs
            ]
        ),
        "two_flank_thickness_mm": _errors(
            [
                a["observed_thickness_mm"] - b["observed_thickness_mm"]
                for a, b in two_flanks
            ]
        ),
        "normalized_contour_dtw": {
            "count": len(normalized),
            "mean": float(np.mean(normalized)) if normalized else None,
            "maximum": float(np.max(normalized)) if normalized else None,
        },
        "raw_contour_dtw_mm": {
            "count": len(raw),
            "mean": float(np.mean(raw)) if raw else None,
            "maximum": float(np.max(raw)) if raw else None,
        },
    }


def voxel_sample(points_m, spacing_mm):
    """Keep one original point per metric voxel, without adding centroids."""
    points = _points(points_m, "voxel cloud", empty=True)
    if not np.isfinite(spacing_mm) or spacing_mm <= 0:
        raise ValueError("Voxel spacing must be positive millimetres")
    cells = np.floor(points * (1000 / spacing_mm)).astype(np.int64)
    _, indices = np.unique(cells, axis=0, return_index=True)
    return points[np.sort(indices)].copy()


def detection_counts(prediction, labels):
    """Score a point detector; normal-only recall and F1 remain undefined."""
    prediction, labels = np.asarray(prediction), np.asarray(labels)
    if (
        prediction.dtype != bool
        or labels.dtype != bool
        or prediction.ndim != 1
        or prediction.shape != labels.shape
        or not len(labels)
    ):
        raise ValueError("Detection requires matching nonempty boolean rows")
    tp, fp = int(np.sum(prediction & labels)), int(np.sum(prediction & ~labels))
    fn, tn = (
        int(np.sum(~prediction & labels)),
        int(np.sum(~prediction & ~labels)),
    )
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fn else None,
        "normal_false_positive_rate": fp / (fp + tn) if fp + tn else None,
    }
