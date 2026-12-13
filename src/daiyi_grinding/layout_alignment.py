"""Corresponded CAD landmarks with explicit units and independent checks.

``T_target_source_m`` maps source-frame metre column vectors to the target
frame. A successful fit verifies the supplied correspondences; it does not
authenticate their origin or certify a measured physical workstation.
"""

from __future__ import annotations

import numpy as np

LANDMARK_SCHEMA = "daiyi-layout-landmarks-v1"
POINT_LIMIT_MM = 2.0
SCALE_RELATIVE_LIMIT = 0.002


def rigid_matrix(value):
    """Validate a proper rigid metre transform without repairing it."""
    matrix = np.asarray(value, dtype=float)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-10, rtol=0)
        or not np.allclose(
            matrix[:3, :3].T @ matrix[:3, :3],
            np.eye(3),
            atol=1e-8,
            rtol=0,
        )
        or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-8, rtol=0)
    ):
        raise ValueError("transform_is_not_rigid_metres")
    return matrix


def points_in_metres(value, units):
    """Convert finite XYZ rows once; ambiguous or missing units are rejected."""
    if units not in {"mm", "m"}:
        raise ValueError("length_units_must_be_explicit_mm_or_m")
    points = np.asarray(value, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not len(points)
        or not np.isfinite(points).all()
    ):
        raise ValueError("landmarks_require_finite_xyz_rows")
    return points * (0.001 if units == "mm" else 1.0)


def apply_transform(points_m, matrix):
    """Apply a validated rigid transform to row-stored metre points."""
    points = points_in_metres(points_m, "m")
    matrix = rigid_matrix(matrix)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def _spread(points):
    centered = points - points.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    if (
        len(points) < 3
        or singular[0] < 1e-9
        or singular[1] <= 1e-6 * singular[0]
    ):
        raise ValueError("unobserved_landmark_rotation")
    return centered, singular


def fit_landmarks(source_m, target_m):
    """Fit a proper rigid pose, rejecting scale errors and collinear points.

    Corresponded planar points can determine a rigid pose; unlike a
    point-to-plane fit, they must not be rejected solely for being planar.
    """
    source = points_in_metres(source_m, "m")
    target = points_in_metres(target_m, "m")
    if source.shape != target.shape:
        raise ValueError("landmark_row_counts_differ")
    centered_source, source_singular = _spread(source)
    centered_target, target_singular = _spread(target)
    scale = float(
        np.linalg.norm(centered_target) / np.linalg.norm(centered_source)
    )
    if abs(scale - 1) > SCALE_RELATIVE_LIMIT:
        raise ValueError("landmark_distance_scale_mismatch")
    left, _, right = np.linalg.svd(centered_source.T @ centered_target)
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(right.T @ left.T)
    rotation = right.T @ correction @ left.T
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = target.mean(axis=0) - rotation @ source.mean(axis=0)
    return rigid_matrix(matrix), {
        "distance_scale_ratio": scale,
        "source_spread_singular_values_m": source_singular.tolist(),
        "target_spread_singular_values_m": target_singular.tolist(),
    }


def residuals(source_m, target_m, matrix):
    """Evaluate full three-dimensional point errors, rather than fit cost."""
    source = points_in_metres(source_m, "m")
    target = points_in_metres(target_m, "m")
    if source.shape != target.shape:
        raise ValueError("landmark_row_counts_differ")
    distances = (
        np.linalg.norm(apply_transform(source, matrix) - target, axis=1) * 1000
    )
    return {
        "point_count": len(distances),
        "rms_mm": float(np.sqrt(np.mean(distances**2))),
        "p95_mm": float(np.percentile(distances, 95)),
        "max_mm": float(distances.max()),
        "point_errors_mm": distances.tolist(),
    }


def read_landmarks(manifest, expected_cad_sha256):
    """Validate source identity, explicit frames, row identity and observation.

    Missing observations remain missing. Neither CAD coordinates nor an
    expected pose fill them in. Split membership is fixed before fitting.
    """
    if manifest.get("schema") != LANDMARK_SCHEMA:
        raise ValueError("layout_landmark_schema_mismatch")
    if manifest.get("cad_sha256") != expected_cad_sha256:
        raise ValueError("layout_cad_identity_mismatch")
    for name in ("source_frame", "target_frame"):
        if not isinstance(manifest.get(name), str) or not manifest[name]:
            raise ValueError("layout_frames_must_be_named")
    if manifest["source_frame"] == manifest["target_frame"]:
        raise ValueError("layout_frames_must_differ")
    kind = manifest.get("observation_kind")
    if kind == "pending_site_measurement":
        raise ValueError("site_measurements_pending")
    if kind not in {"synthetic_control", "supplied_site_measurement"}:
        raise ValueError("landmark_observation_origin_missing")
    rows = manifest.get("landmarks")
    if not isinstance(rows, list) or not rows:
        raise ValueError("landmark_rows_missing")
    identifiers = [row.get("id") for row in rows]
    if any(
        not isinstance(item, str) or not item for item in identifiers
    ) or len(set(identifiers)) != len(rows):
        raise ValueError("landmark_ids_must_be_unique")
    if any(row.get("split") not in {"fit", "check"} for row in rows):
        raise ValueError("landmark_split_must_be_fit_or_check")
    source = points_in_metres(
        [row.get("cad_point") for row in rows], manifest.get("source_units")
    )
    observed = points_in_metres(
        [row.get("observed_point") for row in rows],
        manifest.get("target_units"),
    )
    fit = np.asarray([row["split"] == "fit" for row in rows])
    if fit.sum() < 3 or (~fit).sum() < 3:
        raise ValueError("independent_landmark_checks_required")
    # Repeated coordinates under different IDs cannot disguise overlap.
    if any(
        np.any(np.linalg.norm(source[fit] - point, axis=1) < 1e-9)
        for point in source[~fit]
    ):
        raise ValueError("fit_and_check_landmarks_overlap")
    _spread(source[fit])
    _spread(source[~fit])
    return source, observed, fit


def check_alignment(manifest, expected_cad_sha256, *, candidate_transform=None):
    """Fit with training rows or check a candidate against unchanged checks."""
    source, observed, fit = read_landmarks(manifest, expected_cad_sha256)
    fitted, spread = fit_landmarks(source[fit], observed[fit])
    matrix = (
        fitted
        if candidate_transform is None
        else rigid_matrix(candidate_transform)
    )
    training = residuals(source[fit], observed[fit], matrix)
    checks = residuals(source[~fit], observed[~fit], matrix)
    return {
        "schema": LANDMARK_SCHEMA,
        "observation_kind": manifest["observation_kind"],
        "source_frame": manifest["source_frame"],
        "target_frame": manifest["target_frame"],
        "transform_convention": (
            "T_target_source_m maps source metre column vectors to target; "
            "unit conversion precedes the rigid transform"
        ),
        "T_target_source_m": matrix.tolist(),
        "fitted_transform_used": candidate_transform is None,
        "fit": training,
        "independent_check": checks,
        "spread": spread,
        "limits": {
            "point_max_mm": POINT_LIMIT_MM,
            "scale_relative_limit": SCALE_RELATIVE_LIMIT,
            "scope": "offline diagnostic, not enterprise acceptance",
        },
        "alignment_passed": (
            training["max_mm"] <= POINT_LIMIT_MM
            and checks["max_mm"] <= POINT_LIMIT_MM
        ),
        "physical_measurement_authenticated": False,
        "enterprise_measured": False,
    }


def motion_excitation(gripper_poses):
    """Require rotations about at least two observable, nonparallel axes."""
    poses = [rigid_matrix(pose) for pose in gripper_poses]
    if len(poses) < 6:
        raise ValueError("need_at_least_six_diverse_poses")
    from scipy.spatial.transform import Rotation

    reference = poses[0][:3, :3]
    rotvecs = np.asarray(
        [
            Rotation.from_matrix(pose[:3, :3] @ reference.T).as_rotvec()
            for pose in poses[1:]
        ]
    )
    angles = np.linalg.norm(rotvecs, axis=1)
    usable = angles > np.deg2rad(0.1)
    if usable.sum() < 2:
        raise ValueError("unobserved_hand_eye_rotation")
    singular = np.linalg.svd(
        rotvecs[usable] / angles[usable, None], compute_uv=False
    )
    if singular[1] <= 0.05 * singular[0]:
        raise ValueError("unobserved_hand_eye_rotation_axis")
    return {
        "pose_count": len(poses),
        "rotation_axis_singular_values": singular.tolist(),
        "relative_rotation_min_deg": float(np.rad2deg(angles[usable].min())),
        "relative_rotation_max_deg": float(np.rad2deg(angles.max())),
        "criterion": (
            "at least two relative rotations >0.1 degree; normalized-axis "
            "second singular value >5% of first; offline diagnostic"
        ),
    }
