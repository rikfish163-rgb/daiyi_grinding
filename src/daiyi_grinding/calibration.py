"""Camera calibration from images and logged poses.

T_A_B maps column coordinates in frame B into frame A. The estimator accepts
images, known intrinsics, board dimensions and FK logs, never renderer poses.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

WIDTH, HEIGHT, FOVY = 768, 576, 26.0
PATTERN, SQUARE = (8, 5), 0.020


def transform(R=None, t=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = t
    return T


def inverse(T):
    return transform(T[:3, :3].T, -T[:3, :3].T @ T[:3, 3])


def board_points():
    x, y = np.meshgrid(np.arange(PATTERN[0]), np.arange(PATTERN[1]))
    return np.c_[
        (x.ravel() - (PATTERN[0] - 1) / 2) * SQUARE,
        (y.ravel() - (PATTERN[1] - 1) / 2) * SQUARE,
        np.zeros(x.size),
    ].astype(np.float64)


def known_intrinsics(width=WIDTH, height=HEIGHT):
    f = 0.5 * height / np.tan(np.deg2rad(FOVY) / 2)
    return np.array(
        [[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1.0]]
    )


def estimate_board_pose(rgb, K):
    """Detect actual rendered corners; red marker identifies board origin corner."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ok, corners = cv2.findChessboardCornersSB(
        gray, PATTERN, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    )
    if not ok:
        raise ValueError("checkerboard_not_detected")
    red = (rgb[:, :, 0].astype(float) > 1.7 * rgb[:, :, 1]) & (
        rgb[:, :, 0] > 90
    )
    yy, xx = np.nonzero(red)
    if len(xx) < 12:
        raise ValueError("orientation_marker_not_detected")
    marker = np.array([np.mean(xx), np.mean(yy)])
    grid = corners.reshape(PATTERN[1], PATTERN[0], 2)
    # SB may start at any of four corners. Check row/column reversals, using
    # only the colored marker detected in the image, never projected truth.
    alternatives = [grid, grid[::-1], grid[:, ::-1], grid[::-1, ::-1]]
    chosen = min(alternatives, key=lambda g: np.linalg.norm(g[0, 0] - marker))
    corners = chosen.reshape(-1, 2).copy()
    ok, rvec, tvec = cv2.solvePnP(
        board_points(), corners, K, None, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok or tvec[2, 0] <= 0:
        raise ValueError("pnp_failed_or_behind_camera")
    rvec, tvec = cv2.solvePnPRefineLM(
        board_points(), corners, K, None, rvec, tvec
    )
    projected, _ = cv2.projectPoints(board_points(), rvec, tvec, K, None)
    rms = float(
        np.sqrt(
            np.mean(np.sum((projected.reshape(-1, 2) - corners) ** 2, axis=1))
        )
    )
    return transform(cv2.Rodrigues(rvec)[0], tvec.ravel()), corners, rms


def solve_eye_to_hand(T_base_grippers, T_camera_targets):
    """OpenCV's eye-to-hand substitution returns T_base_camera.

    inverse(T_base_gripper) @ T_base_camera @ T_camera_target = constant
    T_gripper_target. This is the documented AX=XB convention.
    """
    if len(T_base_grippers) < 6:
        raise ValueError("need_at_least_six_diverse_poses")
    poses = [inverse(T) for T in T_base_grippers]
    R, t = cv2.calibrateHandEye(
        [T[:3, :3] for T in poses],
        [T[:3, 3] for T in poses],
        [T[:3, :3] for T in T_camera_targets],
        [T[:3, 3] for T in T_camera_targets],
        method=cv2.CALIB_HAND_EYE_PARK,
    )
    T_base_camera = transform(R, t.ravel())
    if not np.isfinite(T_base_camera).all():
        raise ValueError("hand_eye_not_finite")
    mounts = [
        inverse(g) @ T_base_camera @ c
        for g, c in zip(T_base_grippers, T_camera_targets)
    ]
    T_gripper_target = transform(
        Rotation.from_matrix(np.array([T[:3, :3] for T in mounts]))
        .mean()
        .as_matrix(),
        np.mean([T[:3, 3] for T in mounts], axis=0),
    )
    return T_base_camera, T_gripper_target


def pose_error(estimated, truth):
    return dict(
        translation_mm=float(
            np.linalg.norm(estimated[:3, 3] - truth[:3, 3]) * 1000
        ),
        rotation_deg=float(
            np.rad2deg(
                Rotation.from_matrix(
                    estimated[:3, :3] @ truth[:3, :3].T
                ).magnitude()
            )
        ),
    )


def load_inspection_calibration(
    path, width=WIDTH, height=HEIGHT, camera_position=None
):
    """Load matched successful calibration; reject a different camera placement."""
    report = json.loads(Path(path).read_text())
    if (
        not report.get("acceptance_passed")
        or report.get("camera") != "inspection"
    ):
        raise ValueError(
            "calibration failed acceptance or names a different camera"
        )
    if (width, height) != (report["width"], report["height"]):
        raise ValueError("calibration image dimensions differ")
    if camera_position is not None and not np.allclose(
        camera_position,
        report["camera_configuration"]["position_world_m"],
        atol=1e-9,
        rtol=0,
    ):
        raise ValueError(
            "camera placement differs; rerun calibration for this camera station"
        )
    return np.asarray(report["K"]), np.asarray(report["T_world_camera"])
