"""Checks for associating a fixed abrasive, moving casting, and observed pixels."""

import unittest

import numpy as np

from daiyi_grinding.process_examples import (
    join_trace,
    normal_control,
    observed_patch,
    scan_chronology,
    tool_in_workpiece,
)


class ProcessExamplesTests(unittest.TestCase):
    def test_failed_plan_with_zero_motion_cannot_label_a_normal_example(self):
        good = dict(
            normal_control_passed=True,
            observational_release=True,
            robot_grinding_motion_executed=False,
            executions=[],
            simulation_steps=0,
            stop_reason="normal_control_no_machining",
        )
        normal_control(good)
        with self.assertRaises(ValueError):
            normal_control({**good, "stop_reason": "motion_preflight_blocked"})

    def test_feedback_is_mapped_from_world_into_rotated_casting(self):
        pose = np.array(
            [[0, -1, 0, 3], [1, 0, 0, 4], [0, 0, 1, 5], [0, 0, 0, 1]]
        )
        np.testing.assert_allclose(
            tool_in_workpiece([1, 5, 5], pose), [1, 2, 0]
        )
        pose[2, 2] = -1
        with self.assertRaises(ValueError):
            tool_in_workpiece([1, 5, 5], pose)

    def test_observed_pixels_share_their_rgb_depth_and_labels(self):
        depth = np.array([[1.0, np.nan], [1.0, 1.0]])
        observation = dict(
            depth=depth,
            K=np.eye(3),
            T_workpiece_camera=np.eye(4),
            surface=np.array([[True, True], [False, True]]),
        )
        rgb = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        labels = np.array([[1, 2], [4, 0]])
        points = [[0, 0, 1], [1, 1, 1]]
        zones = [{"bounds_m": [[-0.1, -0.1, 0.9], [0.1, 0.1, 1.1]]}]
        cloud = observed_patch(observation, rgb, points, zones, 1.0, labels)
        np.testing.assert_array_equal(cloud["pixel_uv"], [[0, 0], [1, 1]])
        np.testing.assert_allclose(cloud["points_workpiece_m"], points)
        np.testing.assert_array_equal(cloud["rgb"], [rgb[0, 0], rgb[1, 1]])
        np.testing.assert_array_equal(cloud["label"], [1, 0])
        np.testing.assert_array_equal(
            cloud["protected_by_config"], [True, False]
        )
        self.assertNotIn(
            "label", observed_patch(observation, rgb, points, zones, 1.0, None)
        )
        with self.assertRaisesRegex(ValueError, "mask"):
            observed_patch(observation, rgb, points, zones, 1.0, labels[:1])

    def test_command_uses_interval_ending_after_the_pre_step_time(self):
        op = {
            "start": 10.0,
            "step": 0.002,
            "ends": [1.0, 2.0],
            "commands": [
                {"segment_id": s, "detection_id": s, "phase": "trace"}
                for s in (1, 2)
            ],
            "recorded": {1: [], 2: []},
            "rows": {s: {"tool_contact_world": [s, 0, 0]} for s in (1, 2)},
            "receipt": {"tool": {"key": "wheel"}},
        }
        frame = {
            "simulation_time_s": 11.001,
            "workpiece_id": "901",
            "grasp_attached": True,
            "fixture_attached": False,
            "tool": {"key": "wheel"},
            "detection_id": 1,
            "workpiece_transform": np.eye(4),
            "contact_force_n": 0.0,
        }
        join_trace(frame, op, "901")
        self.assertEqual(len(op["recorded"][1]), 1)
        with self.assertRaisesRegex(ValueError, "disagreement"):
            join_trace({**frame, "detection_id": 2}, op, "901")
        with self.assertRaisesRegex(ValueError, "disagreement"):
            join_trace(frame, op, "097")

    def test_same_scan_cannot_be_assigned_to_opposite_stages(self):
        before = [{"simulation_time_s": 5}]
        after = [{"simulation_time_s": 18}]
        self.assertEqual(
            scan_chronology(before, after, 6, 17), "simulation_timestamps"
        )
        with self.assertRaisesRegex(ValueError, "out of order"):
            scan_chronology(after, before, 6, 17)
        self.assertEqual(
            scan_chronology([{"simulation_time_s": None}], after, 6, 17),
            "archived_stage_order",
        )
