"""CPU pixel refinement must preserve split, units and independent scoring."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from daiyi_grinding.calibration import (
    board_points,
    inverse,
    transform,
)
from daiyi_grinding.layout_hand_eye_refinement import (
    _check_original_data,
    evaluate_pixels,
    evaluate_truth,
    make_fit_inputs,
    refine_eye_to_hand,
    run,
)


def pixel_case():
    """Independent OpenCV projections with known diverse FK for a unit test."""
    rng = np.random.default_rng(1202)
    K = np.array([[900, 0, 511.5], [0, 900, 383.5], [0, 0, 1]])
    camera = transform(
        Rotation.from_euler("xyz", [10, -14, 17], degrees=True).as_matrix(),
        [0.3, -0.4, 0.2],
    )
    mount = transform(
        Rotation.from_euler("xyz", [6, -11, 8], degrees=True).as_matrix(),
        [0.02, -0.01, 0.12],
    )
    rows = []
    for index in range(30):
        camera_board = transform(
            Rotation.from_euler(
                "xyz", rng.uniform(-22, 22, 3), degrees=True
            ).as_matrix(),
            rng.uniform([-0.08, -0.05, 0.5], [0.08, 0.05, 0.8]),
        )
        gripper = camera @ camera_board @ inverse(mount)
        pixels, _ = cv2.projectPoints(
            board_points(),
            cv2.Rodrigues(camera_board[:3, :3])[0],
            camera_board[:3, 3],
            K,
            None,
        )
        rows.append(
            {
                "index": index,
                "split": "check" if index % 5 == 0 else "fit",
                "T_base_gripper_m": gripper.tolist(),
                "T_camera_target_m": camera_board.tolist(),
                "corners_px": pixels.reshape(-1, 2).tolist(),
                "reprojection_rms_px": 0.0,
            }
        )
    initial_camera = camera.copy()
    initial_camera[:3, :3] = (
        Rotation.from_euler(
            "xyz", [0.15, -0.12, 0.10], degrees=True
        ).as_matrix()
        @ camera[:3, :3]
    )
    initial_camera[:3, 3] += [0.0015, -0.0008, 0.001]
    initial_mount = mount.copy()
    initial_mount[:3, :3] = (
        Rotation.from_euler(
            "xyz", [-0.10, 0.13, -0.09], degrees=True
        ).as_matrix()
        @ mount[:3, :3]
    )
    initial_mount[:3, 3] += [-0.0009, 0.0007, -0.0011]
    return rows, K, camera, mount, initial_camera, initial_mount


class HandEyeRefinementTests(unittest.TestCase):
    def test_joint_pixel_fit_recovers_both_unknown_poses_without_mujoco(self):
        rows, K, camera, mount, initial_camera, initial_mount = pixel_case()
        inputs = make_fit_inputs(rows, K, initial_camera, initial_mount)
        with (
            patch.object(
                mujoco,
                "MjModel",
                side_effect=AssertionError("no_model_creation"),
            ) as model,
            patch.object(
                mujoco,
                "MjData",
                side_effect=AssertionError("no_simulation_data"),
            ) as data,
            patch.object(
                mujoco,
                "Renderer",
                side_effect=AssertionError("no_rendering"),
            ) as renderer,
            patch.object(
                mujoco,
                "mj_forward",
                side_effect=AssertionError("no_fk_execution"),
            ) as forward,
            patch.object(
                mujoco,
                "mj_step",
                side_effect=AssertionError("no_integration"),
            ) as step,
        ):
            result = refine_eye_to_hand(inputs)
        for boundary in (model, data, renderer, forward, step):
            boundary.assert_not_called()
            self.assertEqual(boundary.mock_calls, [])
        np.testing.assert_allclose(result["T_base_camera_m"], camera, atol=1e-9)
        np.testing.assert_allclose(
            result["T_gripper_board_m"], mount, atol=1e-9
        )
        self.assertTrue(result["solver"]["success"])
        self.assertEqual(
            result["solver"]["column_normalized_jacobian_rank"], 12
        )
        self.assertGreater(result["initial_fit_reprojection"]["rms_px"], 0.1)
        self.assertLess(result["fit_reprojection"]["max_px"], 1e-8)
        checks = [row for row in rows if row["split"] == "check"]
        score = evaluate_pixels(
            checks,
            K,
            np.array(result["T_base_camera_m"]),
            np.array(result["T_gripper_board_m"]),
        )
        self.assertLess(score["reprojection"]["max_px"], 1e-8)

    def test_check_pixel_fk_and_truth_fields_cannot_change_fit_inputs(self):
        rows, K, _, _, initial_camera, initial_mount = pixel_case()
        clean = make_fit_inputs(rows, K, initial_camera, initial_mount)
        changed = copy.deepcopy(rows)
        for row in changed:
            row["evaluation_only_truth"] = "must not enter fit"
            if row["split"] == "check":
                row["corners_px"] = None
                row["T_base_gripper_m"] = None
                row["T_camera_target_m"] = None
        isolated = make_fit_inputs(changed, K, initial_camera, initial_mount)
        self.assertEqual(clean, isolated)
        self.assertEqual(len(clean["observations"]), 24)
        self.assertTrue(all(row["index"] % 5 for row in clean["observations"]))
        self.assertTrue(refine_eye_to_hand(isolated)["solver"]["success"])

    def test_fit_boundary_rejects_check_pnp_and_truth_fields(self):
        rows, K, _, _, initial_camera, initial_mount = pixel_case()
        inputs = make_fit_inputs(rows, K, initial_camera, initial_mount)
        changed = copy.deepcopy(inputs)
        changed["observations"][0]["split"] = "check"
        with self.assertRaisesRegex(ValueError, "held_out_rows_forbidden"):
            refine_eye_to_hand(changed)
        for field in ("T_camera_target_m", "T_world_camera_truth_m"):
            with self.subTest(field=field):
                changed = copy.deepcopy(inputs)
                changed["observations"][0][field] = np.eye(4).tolist()
                with self.assertRaisesRegex(
                    ValueError, "unexpected_hand_eye_fit_observation"
                ):
                    refine_eye_to_hand(changed)
        changed = copy.deepcopy(inputs)
        changed["truth"] = {}
        with self.assertRaisesRegex(
            ValueError, "unexpected_hand_eye_fit_input"
        ):
            refine_eye_to_hand(changed)

    def test_units_size_missing_corners_and_nonrigid_fk_are_rejected(self):
        rows, K, _, _, initial_camera, initial_mount = pixel_case()
        inputs = make_fit_inputs(rows, K, initial_camera, initial_mount)
        changes = (
            ("length_units", "mm", "explicit_metres"),
            ("length_units", None, "explicit_metres"),
            ("pixel_units", None, "explicit_metres"),
            ("board", {"pattern": [8, 5], "square_m": 20}, "dimensions"),
        )
        for field, value, reason in changes:
            with self.subTest(field=field, value=value):
                changed = copy.deepcopy(inputs)
                changed[field] = value
                with self.assertRaisesRegex(ValueError, reason):
                    refine_eye_to_hand(changed)
        changed = copy.deepcopy(inputs)
        changed["observations"][0]["corners_px"] = None
        with self.assertRaises(ValueError):
            refine_eye_to_hand(changed)
        changed = copy.deepcopy(inputs)
        changed["observations"][0]["T_base_gripper_m"][0][0] *= 0.001
        with self.assertRaisesRegex(ValueError, "not_rigid_metres"):
            refine_eye_to_hand(changed)

    def test_original_pnp_unit_error_and_changed_split_are_not_repaired(self):
        rows, K, camera, mount, _, _ = pixel_case()
        metadata = {
            "K_configured": K.tolist(),
            "T_base_camera_estimated_m": camera.tolist(),
            "T_gripper_target_estimated_m": mount.tolist(),
        }
        _check_original_data(rows, metadata)
        changed = copy.deepcopy(rows)
        changed[0]["T_camera_target_m"][2][3] *= 1000
        with self.assertRaisesRegex(
            ValueError, "pnp_pixel_reprojection_mismatch"
        ):
            _check_original_data(changed, metadata)
        changed = copy.deepcopy(rows)
        changed[0]["split"] = "fit"
        with self.assertRaisesRegex(ValueError, "original_thirty_pose_split"):
            _check_original_data(changed, metadata)

    def test_single_axis_fk_cannot_claim_observable_refinement(self):
        rows, K, _, _, initial_camera, initial_mount = pixel_case()
        inputs = make_fit_inputs(rows, K, initial_camera, initial_mount)
        for index, row in enumerate(inputs["observations"]):
            row["T_base_gripper_m"] = transform(
                Rotation.from_euler("z", index * 4, degrees=True).as_matrix(),
                [0, 0, index * 0.01],
            ).tolist()
        with self.assertRaisesRegex(ValueError, "unobserved_hand_eye"):
            refine_eye_to_hand(inputs)

    def test_visible_training_subset_preserves_original_split(self):
        rows, K, _, _, initial_camera, initial_mount = pixel_case()
        missing = {6, 13, 16, 22, 26, 27, 28}
        visible = [row for row in rows if row["index"] not in missing]
        inputs = make_fit_inputs(visible, K, initial_camera, initial_mount)
        result = refine_eye_to_hand(inputs)
        self.assertEqual(result["fit_frame_count"], 17)
        self.assertEqual(result["fit_point_count"], 680)
        self.assertTrue(all(index % 5 for index in result["fit_indices"]))
        self.assertTrue(missing.isdisjoint(result["fit_indices"]))

    def test_reference_points_do_not_follow_the_refined_mount(self):
        rows, _, camera, mount, _, _ = pixel_case()
        checks = [row for row in rows if row["split"] == "check"]
        truth = {
            "T_world_camera_m": camera.tolist(),
            "T_gripper_board_m": mount.tolist(),
        }
        original = evaluate_truth(checks, np.eye(4), camera, mount, truth)
        moved_mount = mount.copy()
        moved_mount[:3, 3] += [0.01, 0, 0]
        changed = evaluate_truth(checks, np.eye(4), camera, moved_mount, truth)
        self.assertEqual(
            original["independent_points"], changed["independent_points"]
        )
        self.assertGreater(changed["mount_truth_error"]["translation_mm"], 9.9)
        self.assertLess(original["independent_points"]["max_mm"], 1e-9)

    def test_existing_output_is_rejected_before_input_or_simulation(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            marker = output / "keep.txt"
            marker.write_text("historical")
            with self.assertRaises(FileExistsError):
                run(output, input_dir=output / "missing")
            self.assertEqual(marker.read_text(), "historical")


if __name__ == "__main__":
    unittest.main()
