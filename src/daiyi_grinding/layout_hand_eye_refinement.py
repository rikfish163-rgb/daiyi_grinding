"""CPU joint pixel refinement of saved ESTUN eye-to-hand observations.

T_A_B maps metre column vectors from B to A. The fit boundary admits only
training pixels, saved FK, known K/board size and geometric initialization.
Rendering truth is read separately, after both estimates have been saved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from . import project
from .layout_alignment import (
    apply_transform,
    motion_excitation,
    residuals,
    rigid_matrix,
)

FIT_SCHEMA = "daiyi-layout-hand-eye-pixel-fit-v1"
BOARD = {"pattern": [8, 5], "square_m": 0.020}
CHECK_INDICES = (0, 5, 10, 15, 20, 25)
RUN_ROOT = (
    project.RUNS / "enterprise_offline_20261123/layout_alignment_20261202"
)
DEFAULT_INPUT = RUN_ROOT / "verification_05/camera"
SOLVER_OPTIONS = {
    "method": "trf",
    "jac": "3-point",
    "x_scale": "jac",
    "loss": "linear",
    "ftol": 1e-12,
    "xtol": 1e-12,
    "gtol": 1e-12,
    "max_nfev": 100,
}


def _write(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _intrinsics(value):
    matrix = np.asarray(value, dtype=float)
    if (
        matrix.shape != (3, 3)
        or not np.isfinite(matrix).all()
        or matrix[0, 0] <= 0
        or matrix[1, 1] <= 0
        or not np.array_equal(matrix[2], [0, 0, 1])
        or matrix[0, 1] != 0
        or matrix[1, 0] != 0
    ):
        raise ValueError("known_pinhole_intrinsics_required")
    return matrix


def make_fit_inputs(observations, K, initial_camera, initial_mount):
    """Select the original fit rows without reading held-out pixels or FK."""
    return {
        "schema": FIT_SCHEMA,
        "length_units": "m",
        "pixel_units": "px",
        "board": BOARD.copy(),
        "K": np.asarray(K).tolist(),
        "initialization": {
            "T_base_camera_m": np.asarray(initial_camera).tolist(),
            "T_gripper_board_m": np.asarray(initial_mount).tolist(),
        },
        "observations": [
            {
                "index": row["index"],
                "split": "fit",
                "T_base_gripper_m": row["T_base_gripper_m"],
                "corners_px": row["corners_px"],
            }
            for row in observations
            if row["split"] == "fit"
        ],
    }


def _observation_arrays(rows):
    if not rows:
        raise ValueError("pixel_observations_missing")
    indices = [row["index"] for row in rows]
    if any(type(index) is not int or index < 0 for index in indices) or len(
        set(indices)
    ) != len(indices):
        raise ValueError("pixel_observation_indices_must_be_unique")
    poses = np.asarray([rigid_matrix(row["T_base_gripper_m"]) for row in rows])
    corners = np.asarray([row["corners_px"] for row in rows], dtype=float)
    if corners.shape != (len(rows), 40, 2) or not np.isfinite(corners).all():
        raise ValueError("forty_observed_finite_pixel_corners_required")
    return indices, poses, corners


def _read_fit_inputs(inputs):
    """Reject check rows and truth/PnP fields at the optimization boundary."""
    if set(inputs) != {
        "schema",
        "length_units",
        "pixel_units",
        "board",
        "K",
        "initialization",
        "observations",
    }:
        raise ValueError("unexpected_hand_eye_fit_input_fields")
    if inputs["schema"] != FIT_SCHEMA:
        raise ValueError("hand_eye_fit_schema_mismatch")
    if inputs["length_units"] != "m" or inputs["pixel_units"] != "px":
        raise ValueError("hand_eye_fit_requires_explicit_metres_and_pixels")
    if inputs["board"] != BOARD:
        raise ValueError("original_known_board_dimensions_required")
    initial = inputs["initialization"]
    if set(initial) != {"T_base_camera_m", "T_gripper_board_m"}:
        raise ValueError("unexpected_hand_eye_initialization_fields")
    rows = inputs["observations"]
    for row in rows:
        if row["split"] != "fit":
            raise ValueError("held_out_rows_forbidden_in_hand_eye_fit")
        if set(row) != {
            "index",
            "split",
            "T_base_gripper_m",
            "corners_px",
        }:
            raise ValueError("unexpected_hand_eye_fit_observation_fields")
    indices, poses, corners = _observation_arrays(rows)
    return (
        indices,
        poses,
        corners,
        _intrinsics(inputs["K"]),
        rigid_matrix(initial["T_base_camera_m"]),
        rigid_matrix(initial["T_gripper_board_m"]),
    )


def _project(poses, K, camera, mount):
    from .calibration import board_points

    board_in_gripper = apply_transform(board_points(), mount)
    board_in_base = (
        np.einsum("nij,kj->nki", poses[:, :3, :3], board_in_gripper)
        + poses[:, None, :3, 3]
    )
    board_in_camera = (board_in_base - camera[:3, 3]) @ camera[:3, :3]
    if np.any(board_in_camera[:, :, 2] <= 0):
        raise ValueError("board_corner_behind_camera")
    homogeneous = board_in_camera @ K.T
    return homogeneous[:, :, :2] / homogeneous[:, :, 2, None]


def _update_pose(initial, correction):
    """Apply a parent-frame rotation in radians and translation in metres."""
    matrix = initial.copy()
    matrix[:3, :3] = (
        Rotation.from_rotvec(correction[:3]).as_matrix() @ initial[:3, :3]
    )
    matrix[:3, 3] += correction[3:]
    return matrix


def _pixel_summary(errors):
    distances = np.linalg.norm(errors, axis=-1)
    return {
        "point_count": int(distances.size),
        "rms_px": float(np.sqrt(np.mean(distances**2))),
        "p95_px": float(np.percentile(distances, 95)),
        "max_px": float(distances.max()),
        "mean_frame_rms_px": float(
            np.mean(np.sqrt(np.mean(distances**2, axis=1)))
        ),
    }


def refine_eye_to_hand(inputs):
    """Jointly minimize fit-only pixel residuals for two unknown rigid poses.

    No per-view pose, intrinsics, board size or FK is optimized. There is no
    truth-derived prior, robust-loss tuning or held-out model selection.
    """
    indices, poses, corners, K, initial_camera, initial_mount = (
        _read_fit_inputs(inputs)
    )
    excitation = motion_excitation(poses)
    calls = 0

    def objective(correction):
        nonlocal calls
        calls += 1
        camera = _update_pose(initial_camera, correction[:6])
        mount = _update_pose(initial_mount, correction[6:])
        return (_project(poses, K, camera, mount) - corners).ravel()

    start = time.perf_counter()
    initial_errors = objective(np.zeros(12))
    solution = least_squares(objective, np.zeros(12), **SOLVER_OPTIONS)
    camera = _update_pose(initial_camera, solution.x[:6])
    mount = _update_pose(initial_mount, solution.x[6:])
    norms = np.linalg.norm(solution.jac, axis=0)
    normalized = solution.jac / np.where(norms > 0, norms, 1)
    singular = np.linalg.svd(normalized, compute_uv=False)
    rank = int(np.linalg.matrix_rank(normalized))
    if rank < 12:
        raise ValueError("unobserved_hand_eye_pixel_parameters")
    return {
        "T_base_camera_m": camera.tolist(),
        "T_gripper_board_m": mount.tolist(),
        "fit_indices": indices,
        "fit_frame_count": len(indices),
        "fit_point_count": len(indices) * 40,
        "initial_fit_reprojection": _pixel_summary(
            initial_errors.reshape(len(indices), 40, 2)
        ),
        "fit_reprojection": _pixel_summary(
            solution.fun.reshape(len(indices), 40, 2)
        ),
        "motion_excitation": excitation,
        "solver": {
            "success": bool(solution.success),
            "status": int(solution.status),
            "message": solution.message,
            "nfev": int(solution.nfev),
            "njev": int(solution.njev),
            "actual_residual_calls": calls,
            "initial_cost_px2": float(np.sum(initial_errors**2) / 2),
            "final_cost_px2": float(solution.cost),
            "optimality": float(solution.optimality),
            "elapsed_seconds": time.perf_counter() - start,
            "options": SOLVER_OPTIONS,
            "parameter_order": (
                "camera rotation xyz radians, camera translation xyz metres, "
                "mount rotation xyz radians, mount translation xyz metres; "
                "all are corrections to the archived geometric solution"
            ),
            "column_normalized_jacobian_rank": rank,
            "column_normalized_jacobian_singular_values": singular.tolist(),
            "column_normalized_jacobian_condition": float(
                singular[0] / singular[-1]
            ),
            "jacobian_rank_scope": (
                "numerical local identifiability, not physical calibration "
                "uncertainty; original motion-excitation criterion unchanged"
            ),
        },
    }


def evaluate_pixels(observations, K, camera, mount):
    """Score fixed pixels and PnP closure, without evaluation truth."""
    from .calibration import inverse, pose_error

    indices, poses, corners = _observation_arrays(observations)
    errors = (
        _project(
            poses, _intrinsics(K), rigid_matrix(camera), rigid_matrix(mount)
        )
        - corners
    )
    frames = []
    for index, row, pose, frame_errors in zip(
        indices, observations, poses, errors
    ):
        closure = inverse(camera) @ pose @ mount
        frames.append(
            {
                "index": index,
                "split": row["split"],
                "reprojection": _pixel_summary(frame_errors[None]),
                "pixel_residuals": frame_errors.tolist(),
                "pnp_closure": pose_error(
                    closure, rigid_matrix(row["T_camera_target_m"])
                ),
            }
        )
    translation = np.array(
        [frame["pnp_closure"]["translation_mm"] for frame in frames]
    )
    rotation = np.array(
        [frame["pnp_closure"]["rotation_deg"] for frame in frames]
    )
    return {
        "frame_indices": indices,
        "reprojection": _pixel_summary(errors),
        "pnp_closure": {
            "translation_rms_mm": float(np.sqrt(np.mean(translation**2))),
            "translation_p95_mm": float(np.percentile(translation, 95)),
            "translation_max_mm": float(translation.max()),
            "rotation_rms_deg": float(np.sqrt(np.mean(rotation**2))),
            "rotation_p95_deg": float(np.percentile(rotation, 95)),
            "rotation_max_deg": float(rotation.max()),
            "scope": "closure against fixed per-view pixel PnP, no truth",
        },
        "frames": frames,
    }


def evaluate_truth(observations, world_base, camera, mount, truth):
    """Score the original PnP points against fixed evaluator-only references.

    The reference mount is read only here. The optimized mount does not alter
    the reference points or the fixed camera-frame PnP point reconstruction.
    """
    from .calibration import board_points, pose_error

    world_base = rigid_matrix(world_base)
    world_camera = world_base @ rigid_matrix(camera)
    reference_mount = rigid_matrix(truth["T_gripper_board_m"])
    camera_points, references = [], []
    for row in observations:
        camera_points.append(
            apply_transform(
                board_points(), rigid_matrix(row["T_camera_target_m"])
            )
        )
        references.append(
            apply_transform(
                board_points(),
                world_base
                @ rigid_matrix(row["T_base_gripper_m"])
                @ reference_mount,
            )
        )
    points = residuals(
        np.vstack(camera_points), np.vstack(references), world_camera
    )
    camera_error = pose_error(
        world_camera, rigid_matrix(truth["T_world_camera_m"])
    )
    return {
        "T_world_camera_m": world_camera.tolist(),
        "camera_truth_error": camera_error,
        "mount_truth_error": pose_error(mount, reference_mount),
        "independent_points": points,
        "frame_indices": [row["index"] for row in observations],
        "offline_diagnostic_passed": (
            camera_error["translation_mm"] < 2
            and camera_error["rotation_deg"] < 0.3
            and points["max_mm"] < 2
        ),
        "limits": {
            "camera_translation_mm": 2.0,
            "camera_rotation_deg": 0.3,
            "point_max_mm": 2.0,
            "scope": "unchanged offline diagnostic, not enterprise acceptance",
        },
        "scope": (
            "same fixed per-view pixel PnP camera points and renderer-only "
            "FK/reference-mount world points as verification_05; no fitting"
        ),
    }


def _check_original_data(observations, metadata):
    from .calibration import solve_eye_to_hand

    indices, _, _ = _observation_arrays(observations)
    if indices != list(range(30)) or any(
        row["split"] != ("check" if row["index"] in CHECK_INDICES else "fit")
        for row in observations
    ):
        raise ValueError("original_thirty_pose_split_required")
    K = _intrinsics(metadata["K_configured"])
    camera = rigid_matrix(metadata["T_base_camera_estimated_m"])
    mount = rigid_matrix(metadata["T_gripper_target_estimated_m"])
    training = [row for row in observations if row["split"] == "fit"]
    geometric_camera, geometric_mount = solve_eye_to_hand(
        [np.asarray(row["T_base_gripper_m"]) for row in training],
        [rigid_matrix(row["T_camera_target_m"]) for row in training],
    )
    if not np.allclose(camera, geometric_camera, atol=1e-10, rtol=0) or not (
        np.allclose(mount, geometric_mount, atol=1e-10, rtol=0)
    ):
        raise ValueError("original_fit_geometric_initializer_mismatch")
    differences = []
    for row in observations:
        projected = _project(
            np.eye(4)[None],
            K,
            np.eye(4),
            rigid_matrix(row["T_camera_target_m"]),
        )
        observed = np.asarray(row["corners_px"])
        recomputed = _pixel_summary(projected - observed[None])["rms_px"]
        difference = abs(recomputed - row["reprojection_rms_px"])
        if difference > 1e-8:
            raise ValueError("saved_pnp_pixel_reprojection_mismatch")
        differences.append(difference)
    return (
        K,
        camera,
        mount,
        {
            "fit_indices": [row["index"] for row in training],
            "check_indices": list(CHECK_INDICES),
            "original_geometric_initialization_reproduced": True,
            "saved_pnp_rms_recomputation_max_difference_px": max(differences),
            "known_board": BOARD,
            "length_units": "m",
            "pixel_units": "px",
        },
    )


def _redetect_full_scene(input_dir, observations, K):
    from PIL import Image

    from .calibration import estimate_board_pose

    detected, visibility = [], []
    for row in observations:
        image = (
            input_dir / "images" / (f"pose_{row['index']:02d}_full_scene.png")
        )
        with Image.open(image) as source:
            rgb = np.array(source.convert("RGB"))
        try:
            pose, corners, rms = estimate_board_pose(rgb, K)
        except ValueError as error:
            if str(error) not in {
                "checkerboard_not_detected",
                "orientation_marker_not_detected",
                "pnp_failed_or_behind_camera",
            }:
                raise
            visibility.append(
                {
                    "index": row["index"],
                    "split": row["split"],
                    "detected": False,
                    "reason": str(error),
                    "source_image": str(image),
                }
            )
            continue
        detected.append(
            {
                "index": row["index"],
                "split": row["split"],
                "T_base_gripper_m": row["T_base_gripper_m"],
                "T_camera_target_m": pose.tolist(),
                "corners_px": corners.tolist(),
                "reprojection_rms_px": rms,
            }
        )
        visibility.append(
            {
                "index": row["index"],
                "split": row["split"],
                "detected": True,
                "reprojection_rms_px": rms,
                "source_image": str(image),
            }
        )
    return detected, visibility


def _score_without_truth(observations, full, K, models):
    checks = [row for row in observations if row["split"] == "check"]
    full_fit = [row for row in full if row["split"] == "fit"]
    full_check = [row for row in full if row["split"] == "check"]
    evaluations = {}
    for name, model in models.items():
        camera = np.asarray(model["T_base_camera_m"])
        mount = np.asarray(model["T_gripper_board_m"])
        groups = {
            "isolated_fit": [
                row for row in observations if row["split"] == "fit"
            ],
            "common_isolated_check": checks,
            "visible_full_scene_fit": full_fit,
            "visible_full_scene_check": full_check,
        }
        evaluations[name] = {
            group: evaluate_pixels(rows, K, camera, mount) if rows else None
            for group, rows in groups.items()
        }
    return evaluations


def run(output, *, input_dir=DEFAULT_INPUT):
    """Refine saved observations in new storage; never create a simulator."""
    import cv2

    output, input_dir = Path(output).resolve(), Path(input_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    sources = [
        input_dir / name
        for name in (
            "observations.json",
            "camera_calibration.json",
            "full_scene_visibility.json",
        )
    ] + [
        input_dir / "images" / f"pose_{index:02d}_full_scene.png"
        for index in range(30)
    ]
    code = [
        Path(__file__),
        project.SOURCE / "calibration.py",
        project.SOURCE / "layout_alignment.py",
        project.ROOT / "tests/test_layout_hand_eye_refinement.py",
    ]
    hashes = {str(path): _sha(path) for path in sources}
    _write(output / "input_hashes.json", hashes)
    snapshot = output / "source_snapshot"
    snapshot.mkdir()
    for path in code:
        shutil.copyfile(path, snapshot / path.name)
    _write(
        output / "source_hashes.json",
        {str(path): _sha(path) for path in code},
    )
    status = {
        "stage": "fit_isolated",
        "started_at": datetime.now().astimezone().isoformat(),
        "cpu_only": True,
        "mujoco_created_or_executed": False,
        "shared_mujoco_lock_required": False,
        "opencv_threads": cv2.getNumThreads(),
        "environment": {
            name: os.environ.get(name)
            for name in (
                "MUJOCO_GL",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
            )
        },
    }
    _write(output / "status.json", status)
    _write(
        output / "command.json",
        {
            "cwd": str(project.ROOT),
            "argv": [
                sys.executable,
                "-m",
                "daiyi_grinding.layout_hand_eye_refinement",
                "--input",
                str(input_dir),
                "--output",
                str(output),
            ],
            "environment": status["environment"],
            "shared_mujoco_lock_required": False,
        },
    )
    _write(
        output / "software_versions.json",
        {
            name: version(name)
            for name in (
                "numpy",
                "scipy",
                "opencv-python-headless",
                "pillow",
            )
        },
    )
    try:
        observations = json.loads((input_dir / "observations.json").read_text())
        metadata = json.loads(
            (input_dir / "camera_calibration.json").read_text()
        )
        K, camera, mount, integrity = _check_original_data(
            observations, metadata
        )
        _write(output / "input_integrity.json", integrity)
        fit_inputs = make_fit_inputs(observations, K, camera, mount)
        _write(output / "fit_inputs_isolated.json", fit_inputs)
        isolated = refine_eye_to_hand(fit_inputs)
        _write(output / "fit_isolated.json", isolated)
        status["stage"] = "redetect_full_scene"
        _write(output / "status.json", status)
        full, visibility = _redetect_full_scene(input_dir, observations, K)
        _write(output / "full_scene_observations.json", full)
        _write(output / "full_scene_visibility_cpu.json", visibility)
        full_inputs = make_fit_inputs(full, K, camera, mount)
        _write(output / "fit_inputs_full_scene.json", full_inputs)
        status["stage"] = "fit_full_scene"
        _write(output / "status.json", status)
        full_solution = refine_eye_to_hand(full_inputs)
        _write(output / "fit_full_scene.json", full_solution)
        models = {
            "original_geometric": {
                "T_base_camera_m": camera.tolist(),
                "T_gripper_board_m": mount.tolist(),
                "fit_frame_count": 24,
                "scope": "archived 24-fit PnP/FK geometric initialization",
            },
            "joint_isolated_24": isolated,
            "joint_full_scene_visible": full_solution,
        }
        # Save both independent estimates before opening evaluation truth.
        _write(output / "estimates_before_truth.json", models)
        evaluations = _score_without_truth(observations, full, K, models)
        _write(output / "evaluation_without_truth.json", evaluations)
        status["stage"] = "evaluation_only"
        _write(output / "status.json", status)
        truth_path = input_dir / "evaluation_only_truth.json"
        truth_hash = _sha(truth_path)
        _write(
            output / "evaluation_only_input_hashes.json",
            {str(truth_path): truth_hash},
        )
        truth = json.loads(truth_path.read_text())
        checks = [row for row in observations if row["split"] == "check"]
        full_checks = [row for row in full if row["split"] == "check"]
        truth_scores = {}
        for name, model in models.items():
            truth_scores[name] = {
                "common_isolated_check": evaluate_truth(
                    checks,
                    metadata["T_world_base_m"],
                    np.asarray(model["T_base_camera_m"]),
                    np.asarray(model["T_gripper_board_m"]),
                    truth,
                ),
                "visible_full_scene_check": (
                    evaluate_truth(
                        full_checks,
                        metadata["T_world_base_m"],
                        np.asarray(model["T_base_camera_m"]),
                        np.asarray(model["T_gripper_board_m"]),
                        truth,
                    )
                    if full_checks
                    else None
                ),
            }
        _write(output / "evaluation_only_scores.json", truth_scores)
        original = truth_scores["original_geometric"]["common_isolated_check"]
        for key in ("rms_mm", "p95_mm", "max_mm"):
            if not np.isclose(
                original["independent_points"][key],
                metadata["independent_points"][key],
                rtol=0,
                atol=1e-9,
            ):
                raise ValueError("archived_independent_point_score_changed")
        archived_visibility = json.loads(
            (input_dir / "full_scene_visibility.json").read_text()
        )
        archived_detected = [
            row["index"] for row in archived_visibility if row["detected"]
        ]
        cpu_detected = [row["index"] for row in visibility if row["detected"]]
        unchanged = hashes == {
            str(path): _sha(path) for path in sources
        } and truth_hash == _sha(truth_path)
        result = {
            "input_directory": str(input_dir),
            "cpu_only": True,
            "enterprise_measured": False,
            "truth_used_for_fitting": False,
            "truth_usage": (
                "loaded only after both estimates and pixel-only scores were "
                "saved; renderer-only reference points and pose scoring"
            ),
            "original_geometric_and_independent_scores_reproduced": True,
            "original_split": integrity,
            "fixed_per_view_pnp": {
                "isolated_mean_rms_px": float(
                    np.mean(
                        [row["reprojection_rms_px"] for row in observations]
                    )
                ),
                "full_scene_cpu_mean_rms_px": float(
                    np.mean([row["reprojection_rms_px"] for row in full])
                ),
                "scope": (
                    "existing image detector/PnP unchanged; distinct from "
                    "joint FK/camera/mount pixel reprojection residuals"
                ),
            },
            "full_scene_visibility": {
                "total_frames": 30,
                "archived_detected_count": len(archived_detected),
                "archived_detected_indices": archived_detected,
                "cpu_detected_count": len(cpu_detected),
                "cpu_detected_indices": cpu_detected,
                "support_matches_archived": (archived_detected == cpu_detected),
                "fit_indices": full_solution["fit_indices"],
                "check_indices": [row["index"] for row in full_checks],
                "missing_indices": [
                    row["index"] for row in visibility if not row["detected"]
                ],
                "missing_frames_filled": False,
            },
            "input_files_unchanged": unchanged,
            "protected_input_count": len(sources) + 1,
            "models": {
                name: {
                    "fit_frame_count": model["fit_frame_count"],
                    "fit_solver_success": (
                        model["solver"]["success"]
                        if "solver" in model
                        else None
                    ),
                    "common_isolated_check": {
                        "reprojection": evaluations[name][
                            "common_isolated_check"
                        ]["reprojection"],
                        "pnp_closure": evaluations[name][
                            "common_isolated_check"
                        ]["pnp_closure"],
                        **truth_scores[name]["common_isolated_check"],
                    },
                    "visible_full_scene_check": {
                        "reprojection": evaluations[name][
                            "visible_full_scene_check"
                        ]["reprojection"],
                        **truth_scores[name]["visible_full_scene_check"],
                    }
                    if full_checks
                    else None,
                }
                for name, model in models.items()
            },
            "offline_refinement_completed": (
                isolated["solver"]["success"]
                and full_solution["solver"]["success"]
                and unchanged
            ),
            "limitations": [
                "saved rendered pixels and ideal ESTUN FK; no physical data",
                "known ideal K and zero distortion; no lens/FK uncertainty fit",
                "same original six held-out poses; not new capture evidence",
                "seven full-scene training frames remain unobserved",
                "local joint pixel optimization; no global optimum certificate",
                "physical 0.1 mm accuracy and grinding release remain untested",
            ],
        }
        _write(output / "result.json", result)
        status.update(
            stage="complete",
            completed_at=datetime.now().astimezone().isoformat(),
            input_files_unchanged=unchanged,
        )
        _write(output / "status.json", status)
        return result
    except Exception as error:
        status.update(
            stage="failed",
            error_type=type(error).__name__,
            error=str(error),
        )
        _write(output / "status.json", status)
        raise


def main():
    parser = argparse.ArgumentParser(
        description="纯 CPU 复用已存角点/FK，联合改进 ESTUN 手眼重投影"
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.output, input_dir=args.input)
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "offline_refinement_completed": result[
                    "offline_refinement_completed"
                ],
                "enterprise_measured": False,
            },
            ensure_ascii=False,
        )
    )
    return 0 if result["offline_refinement_completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
