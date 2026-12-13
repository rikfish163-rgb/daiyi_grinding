"""Discover excess anywhere on visible registered normal RGB-D surfaces.

Only the sensor whitelist crosses the input boundary. No process-input,
candidate-anchor, ideal-render, annotation or quality field is accessed.
Registration is supplied by the normal depth view and camera-to-CAD transform;
this module does not claim to estimate unknown real camera calibration.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .company_station_process import surface_basis
from .perception import project, unproject

SENSOR_FIELDS = (
    "rgb",
    "depth",
    "reference_depth",
    "surface",
    "K",
    "T_workpiece_camera",
)


@dataclass(frozen=True)
class DiscoveryConfig:
    """Fixed metric gates, shared by every sample and position control."""

    support_mm: float = 0.16
    seed_mm: float = 0.40
    signed_limit_mm: float = 0.30
    support_sigma: float = 2.5
    seed_sigma: float = 4.0
    minimum_pixels: int = 6
    minimum_views: int = 2
    reference_jump_mm: float = 2.0
    minimum_view_cosine: float = 0.25
    edge_margin_mm: float = 1.0
    fusion_radius_mm: float = 2.0
    support_match_mm: float = 0.85
    maximum_trace_step_mm: float = 0.4
    maximum_component_span_mm: float = 16.0
    maximum_height_mm: float = 5.0
    normal_cosine: float = 0.98
    control_distance_mm: float = 8.0


CONFIG = DiscoveryConfig()


@dataclass(frozen=True)
class SensorView:
    """Measured image and registered normal reference, in metres."""

    rgb: np.ndarray
    depth: np.ndarray
    reference_depth: np.ndarray
    surface: np.ndarray
    K: np.ndarray
    T_workpiece_camera: np.ndarray

    @classmethod
    def from_fields(cls, fields):
        """Read exact whitelist keys, including from an NPZ with other keys."""
        values = {
            key: np.array(fields[key], copy=True) for key in SENSOR_FIELDS
        }
        depth, reference = values["depth"], values["reference_depth"]
        k, t = values["K"], values["T_workpiece_camera"]
        if (
            depth.ndim != 2
            or reference.shape != depth.shape
            or values["rgb"].shape != (*depth.shape, 3)
            or values["surface"].shape != depth.shape
            or values["surface"].dtype != np.bool_
            or k.shape != (3, 3)
            or t.shape != (4, 4)
            or not np.isfinite(k).all()
            or not np.isfinite(t).all()
            or k[0, 0] <= 0
            or k[1, 1] <= 0
            or not np.allclose(k[2], [0, 0, 1])
            or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-6)
        ):
            raise ValueError("Invalid RGB-D/reference mask or calibrated K/T")
        for value in values.values():
            value.setflags(write=False)
        return cls(**values)

    @classmethod
    def load(cls, path):
        """Load measured fields without unpacking or iterating other arrays."""
        with np.load(path, allow_pickle=False) as fields:
            return cls.from_fields(fields)

    def fingerprint(self):
        """Hash only allowed input arrays, independently of private metadata."""
        digest = hashlib.sha256()
        for key in SENSOR_FIELDS:
            array = np.ascontiguousarray(getattr(self, key))
            digest.update(key.encode())
            digest.update(str((array.dtype.str, array.shape)).encode())
            digest.update(array.tobytes())
        return digest.hexdigest()


def measured_geometry(view, config=CONFIG):
    """Unproject real samples; leave missing depths missing in XYZ."""
    reference = np.asarray(view.reference_depth, dtype=float)
    depth = np.asarray(view.depth, dtype=float)
    k, t = view.K, view.T_workpiece_camera
    reference_valid = np.isfinite(reference) & (reference > 0.05)
    measured_valid = np.isfinite(depth) & (depth > 0.05)
    ref_xyz = unproject(reference, k, t)
    xyz = unproject(depth, k, t)
    right, down = np.gradient(ref_xyz, axis=1), np.gradient(ref_xyz, axis=0)
    normals = np.cross(right, down)
    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals /= np.maximum(norms, 1e-12)
    toward = t[:3, 3] - ref_xyz
    toward /= np.maximum(np.linalg.norm(toward, axis=-1, keepdims=True), 1e-12)
    cosine = np.einsum("ijk,ijk->ij", normals, toward)
    normals[cosine < 0] *= -1
    cosine = np.abs(cosine)
    inverse = np.divide(
        1, reference, out=np.zeros_like(reference), where=reference_valid
    )
    curvature = np.pad(
        np.abs(np.diff(inverse, n=2, axis=0)), ((1, 1), (0, 0))
    ) + np.pad(np.abs(np.diff(inverse, n=2, axis=1)), ((0, 0), (1, 1)))
    discontinuity = curvature * reference**2 > config.reference_jump_mm / 1000
    normal_coherent = np.ones(depth.shape, bool)
    for axis in (0, 1):
        dot = np.sum(normals * np.roll(normals, 1, axis=axis), axis=-1)
        normal_coherent &= dot >= config.normal_cosine
        normal_coherent &= np.roll(dot, -1, axis=axis) >= config.normal_cosine
    smooth = (
        view.surface
        & reference_valid
        & np.isfinite(normals).all(axis=-1)
        & (norms[..., 0] > 1e-12)
        & ~ndimage.binary_dilation(discontinuity, iterations=1)
        & normal_coherent
        & (cosine >= config.minimum_view_cosine)
    )
    smooth[[0, -1], :] = False
    smooth[:, [0, -1]] = False
    paired = smooth & measured_valid
    optical = (reference - depth) * 1000
    bias = float(np.median(optical[paired])) if paired.any() else 0.0
    values = optical[paired] - bias
    sigma = (
        float(np.median(np.abs(values - np.median(values))) / 0.67449)
        if len(values)
        else 0.0
    )
    rows, cols = np.indices(depth.shape)
    rays = (
        np.stack(
            [
                (cols - k[0, 2]) / k[0, 0],
                (rows - k[1, 2]) / k[1, 1],
                np.ones_like(depth),
            ],
            axis=-1,
        )
        @ t[:3, :3].T
    )
    normal_projection = np.abs(np.einsum("ijk,ijk->ij", rays, normals))
    signed = (optical - bias) * normal_projection
    normal_sigma = sigma * normal_projection
    # Pixel distance times depth/f is a conservative metric surface distance.
    # Missing sensor values are kept out of both support and path permission.
    distance = ndimage.distance_transform_edt(np.pad(paired, 1))[1:-1, 1:-1]
    edge_distance_mm = distance * reference / max(k[0, 0], k[1, 1]) * 1000
    return {
        "xyz": xyz,
        "reference_xyz": ref_xyz,
        "normals": normals,
        "surface": paired,
        "selection": np.ones(depth.shape, bool),
        "K": k,
        "T": t,
        "noise_sigma_mm": sigma,
        "signed_mm": signed,
        "normal_sigma_mm": normal_sigma,
        "edge_distance_mm": edge_distance_mm,
        "bias_mm": bias,
        "missing_surface_pixels": int((view.surface & ~measured_valid).sum()),
    }


def _view_components(view, geometry, index, config):
    signed, sigma = geometry["signed_mm"], geometry["normal_sigma_mm"]
    support = geometry["surface"] & (
        signed > np.maximum(config.support_mm, config.support_sigma * sigma)
    )
    seeds = geometry["surface"] & (
        signed > np.maximum(config.seed_mm, config.seed_sigma * sigma)
    )
    components, _ = ndimage.label(support, structure=np.ones((3, 3), bool))
    rows = []
    for identity in np.unique(components[seeds]):
        if not identity:
            continue
        pixels = np.argwhere(components == identity)
        rc = tuple(pixels.T)
        points = geometry["reference_xyz"][rc]
        normals = geometry["normals"][rc]
        normal = np.median(normals, axis=0)
        normal /= np.linalg.norm(normal)
        values, errors = signed[rc], sigma[rc]
        lower = values - 2 * errors
        core = lower > config.signed_limit_mm
        center = (
            np.average(points[core], axis=0, weights=lower[core])
            if core.any()
            else points.mean(axis=0)
        )
        edge = float(geometry["edge_distance_mm"][rc].min())
        reason = (
            "insufficient_measured_support"
            if len(points) < config.minimum_pixels or core.sum() < 2
            else "near_hole_lip_or_missing_surface"
            if edge < config.edge_margin_mm
            else "incoherent_nominal_normals"
            if (normals @ normal).min() < config.normal_cosine
            else "broad_or_large_mismatch"
            if np.linalg.norm(np.ptp(points, axis=0)) * 1000
            > config.maximum_component_span_mm
            or values.max() > config.maximum_height_mm
            else None
        )
        rows.append(
            {
                "view_index": index,
                "pixel_count": len(points),
                "pixels_rc": pixels.tolist(),
                "center_m": center.tolist(),
                "normal": normal.tolist(),
                "nominal_support_m": points.tolist(),
                "normal_heights_mm": values.tolist(),
                "normal_lower_mm": lower.tolist(),
                "minimum_edge_distance_mm": edge,
                "reason": reason,
            }
        )
    negative, count = ndimage.label(
        geometry["surface"] & (signed + 2 * sigma < -config.signed_limit_mm),
        structure=np.ones((3, 3), bool),
    )
    negative_sizes = np.bincount(negative.ravel(), minlength=count + 1)[1:]
    report = {
        "index": index,
        "sensor_sha256": view.fingerprint(),
        "normal_reference_pixels": int(view.surface.sum()),
        "paired_pixels": int(geometry["surface"].sum()),
        "missing_surface_pixels": geometry["missing_surface_pixels"],
        "optical_noise_sigma_mm": geometry["noise_sigma_mm"],
        "optical_bias_mm": geometry["bias_mm"],
        "reference_bias_hold": abs(geometry["bias_mm"])
        > config.signed_limit_mm,
        "negative_components": int(
            (negative_sizes >= config.minimum_pixels).sum()
        ),
        "positive_components": len(rows),
    }
    return rows, report


def _groups(components, config):
    """Fuse repeated 3D regions, preserving every per-view rejection."""
    groups = []
    for component in components:
        center, normal = (
            np.array(component["center_m"]),
            np.array(component["normal"]),
        )
        matched = next(
            (
                group
                for group in groups
                if np.linalg.norm(
                    np.mean([row["center_m"] for row in group], axis=0) - center
                )
                <= config.fusion_radius_mm / 1000
                and np.dot(group[0]["normal"], normal) >= config.normal_cosine
            ),
            None,
        )
        if matched is None:
            groups.append([component])
        else:
            matched.append(component)
    return groups


def _supported_trace(group, config):
    """Fit a local nominal trace inside confirmed measured positive support."""
    points = np.concatenate([row["nominal_support_m"] for row in group])
    lower = np.concatenate([row["normal_lower_mm"] for row in group])
    points = points[lower > config.signed_limit_mm]
    normal = np.median([row["normal"] for row in group], axis=0)
    normal /= np.linalg.norm(normal)
    center = np.median(points, axis=0)
    tangent_points = points - center
    tangent_points -= (tangent_points @ normal)[:, None] * normal
    _, _, axes = np.linalg.svd(tangent_points, full_matrices=False)
    tangent = axes[0]
    tangent -= np.dot(tangent, normal) * normal
    tangent /= np.linalg.norm(tangent)
    if tangent[np.abs(tangent).argmax()] < 0:
        tangent *= -1
    positions = tangent_points @ tangent
    low, high = np.quantile(positions, [0.25, 0.75])
    if high - low < 0.0002:
        return None, normal, center
    count = max(
        3, int(np.ceil((high - low) * 1000 / config.maximum_trace_step_mm)) + 1
    )
    path = center + np.linspace(low, high, count)[:, None] * tangent
    distance, _ = cKDTree(points).query(path)
    if np.any(distance > config.support_match_mm / 1000):
        return None, normal, center
    return path, normal, center


def _confirm_trace(path, normal, group, views, geometries, config):
    """Require repeated real positive witnesses at every planned anchor."""
    confirmations = np.zeros(len(path), dtype=int)
    seen = set()
    for row in group:
        if row["reason"] or row["view_index"] in seen:
            continue
        seen.add(row["view_index"])
        view = views[row["view_index"]]
        g = geometries[row["view_index"]]
        uv = project(path, view.K, view.T_workpiece_camera)
        inside = (
            np.isfinite(uv).all(axis=1)
            & (uv[:, 0] >= 0)
            & (uv[:, 1] >= 0)
            & (uv[:, 0] < view.depth.shape[1] - 0.5)
            & (uv[:, 1] < view.depth.shape[0] - 0.5)
        )
        indices = np.flatnonzero(inside)
        u, v = np.rint(uv[inside]).astype(int).T
        matched = (
            g["surface"][v, u]
            & (
                np.linalg.norm(g["reference_xyz"][v, u] - path[inside], axis=1)
                <= config.support_match_mm / 1000
            )
            & (g["edge_distance_mm"][v, u] >= config.edge_margin_mm)
            & (
                np.sum(g["normals"][v, u] * normal, axis=1)
                >= config.normal_cosine
            )
            & (
                g["signed_mm"][v, u] - 2 * g["normal_sigma_mm"][v, u]
                > config.signed_limit_mm
            )
        )
        confirmations[indices[matched]] += 1
    return confirmations


def _normal_controls(
    center, normal, views, geometries, config, *, support_radius_m
):
    """Find bilateral unchanged normal witnesses using only measured RGB-D."""
    basis = surface_basis(normal)
    # Search outside the complete measured component, including an unchanged
    # edge margin. Fixed-radius points need not exist on a narrow CAD face.
    # All normal/noise/missing/edge gates remain identical to path witnesses.
    inner = support_radius_m + config.edge_margin_mm / 1000
    outer = config.control_distance_mm / 1000
    if inner > outer:
        return np.empty((0, 3))
    for radius in np.linspace(outer, inner, 9):
        pair = _control_pair_at_radius(
            center, normal, views, geometries, config, basis, radius
        )
        if len(pair) == 2:
            return pair
    return np.empty((0, 3))


def _control_pair_at_radius(
    center, normal, views, geometries, config, basis, radius
):
    controls = []
    for angle in np.linspace(0, np.pi, 16, endpoint=False):
        direction = np.cos(angle) * basis[:, 0] + np.sin(angle) * basis[:, 1]
        pair = []
        for side in (-1, 1):
            proposal = center + side * radius * direction
            witnesses = []
            for view, g in zip(views, geometries):
                uv = project([proposal], view.K, view.T_workpiece_camera)[0]
                if not np.isfinite(uv).all():
                    continue
                u, v = np.rint(uv).astype(int)
                if not (
                    1 <= v < view.depth.shape[0] - 1
                    and 1 <= u < view.depth.shape[1] - 1
                ):
                    continue
                if (
                    g["surface"][v, u]
                    and np.dot(g["normals"][v, u], normal)
                    >= config.normal_cosine
                    and np.linalg.norm(g["reference_xyz"][v, u] - proposal)
                    <= config.support_match_mm / 1000
                    and abs(g["signed_mm"][v, u])
                    + 2 * g["normal_sigma_mm"][v, u]
                    < config.support_mm
                    and g["edge_distance_mm"][v, u] >= config.edge_margin_mm
                ):
                    witnesses.append(g["reference_xyz"][v, u])
            if len(witnesses) >= config.minimum_views:
                pair.append(np.median(witnesses, axis=0))
        if len(pair) == 2:
            controls = pair
            break
    return np.array(controls).reshape(-1, 3)


def discover(
    views, *, coordinate_frame, material_allowance_mm=0.08, config=CONFIG
):
    """Predict full-image excess and local CAD traces without region hints.

    A result is visibility-limited: zero detections never certifies unseen or
    missing surfaces. Every local path still requires CAD/tooling admission,
    fresh signed reinspection and whole-cell motion preflight.
    """
    views = tuple(views)
    if (
        not views
        or not coordinate_frame
        or not np.isfinite(material_allowance_mm)
        or material_allowance_mm < 0
    ):
        raise ValueError(
            "Discovery requires sensor views, CAD identity and allowance"
        )
    components, reports, geometries = [], [], []
    for index, view in enumerate(views):
        geometry = measured_geometry(view, config)
        geometries.append(geometry)
        found, report = _view_components(view, geometry, index, config)
        components.extend(found)
        reports.append(report)
    candidates, paths, targets = [], [], []
    negative_count = sum(row["negative_components"] for row in reports)
    bias_hold = any(row["reference_bias_hold"] for row in reports)
    for identity, group in enumerate(_groups(components, config), 1):
        usable = [row for row in group if row["reason"] is None]
        reason = None
        path = None
        center = np.median([row["center_m"] for row in group], axis=0)
        normal = np.array(group[0]["normal"])
        counts = []
        controls = np.empty((0, 3))
        if negative_count or bias_hold:
            reason = "negative_or_registration_mismatch"
        elif len({row["view_index"] for row in usable}) < config.minimum_views:
            reason = "insufficient_independent_views"
        elif any(
            row["reason"] == "near_hole_lip_or_missing_surface" for row in group
        ):
            reason = "near_hole_lip_or_missing_surface"
        else:
            path, normal, center = _supported_trace(usable, config)
            if path is None:
                reason = "no_continuous_measured_trace"
            else:
                counts = _confirm_trace(
                    path, normal, usable, views, geometries, config
                ).tolist()
                if min(counts) < config.minimum_views:
                    reason = "trace_not_repeatedly_positive"
                else:
                    support_points = np.concatenate(
                        [item["nominal_support_m"] for item in usable]
                    )
                    controls = _normal_controls(
                        center,
                        normal,
                        views,
                        geometries,
                        config,
                        support_radius_m=float(
                            np.linalg.norm(
                                support_points - center, axis=1
                            ).max()
                        ),
                    )
                    if len(controls) != 2:
                        reason = "missing_bilateral_normal_controls"
        row = {
            "id": identity,
            "center_m": center.tolist(),
            "normal": normal.tolist(),
            "view_indices": sorted({item["view_index"] for item in group}),
            "views": group,
            "trace_positive_view_counts": counts,
            "status": "held" if reason else "local_path_proposed",
            "hold_reason": reason,
        }
        candidates.append(row)
        if reason:
            continue
        target_id = 2 * identity - 1
        targets.extend(
            [
                {
                    "id": target_id,
                    "kind": "burr",
                    "points": path.tolist(),
                    "normals": [normal.tolist()] * len(path),
                },
                {
                    "id": target_id + 1,
                    "kind": "normal",
                    "points": controls.tolist(),
                    "normals": [normal.tolist()] * len(controls),
                },
            ]
        )
        paths.append(
            {
                "segment_id": identity,
                "detection_id": target_id,
                "kind": "burr",
                "coordinate_frame": coordinate_frame,
                "xyz": path.tolist(),
                "nominal_xyz": path.tolist(),
                "normal": normal.tolist(),
                "normal_height_mm": float(
                    max(max(item["normal_heights_mm"]) for item in usable)
                ),
                "recipe": {"feed_mm_s": 7},
                "material_allowance_mm": material_allowance_mm,
                "root_source": "full-image signed sensor residual, registered normal surface; no supplied candidate anchors",
                "discovery_id": identity,
                "requires_fresh_motion_plan": True,
            }
        )
    return {
        "schema_version": 1,
        "scope": "visible_registered_normal_surfaces_only",
        "coordinate_frame": coordinate_frame,
        "sensor_fields": list(SENSOR_FIELDS),
        "configuration": asdict(config),
        "truth_used_for_prediction": False,
        "candidate_hints_used": False,
        "global_workpiece_release": False,
        "views": reports,
        "candidates": candidates,
        "paths": paths,
        "targets": targets,
        "missing_surface_pixels": sum(
            row["missing_surface_pixels"] for row in reports
        ),
        "negative_components": negative_count,
        "reference_bias_hold": bias_hold,
        "coverage_hold": any(
            not row["paired_pixels"] or row["missing_surface_pixels"]
            for row in reports
        ),
        "status": "local_paths_require_admission"
        if paths
        else "holds_without_path"
        if candidates
        or negative_count
        or bias_hold
        or any(not row["paired_pixels"] for row in reports)
        else "no_confirmed_excess_on_observed_surfaces",
    }


def freeze_prediction(output, prediction):
    """Write once before any scoring truth can be loaded by the caller."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    data = (
        json.dumps(prediction, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n"
    ).encode()
    with output.open("xb") as stream:
        stream.write(data)
    digest = hashlib.sha256(data).hexdigest()
    with output.with_suffix(".sha256").open("x") as stream:
        stream.write(digest + "\n")
    return digest
