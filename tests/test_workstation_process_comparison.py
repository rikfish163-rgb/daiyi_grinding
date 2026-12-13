"""Contact-based estimation and bounded recipe changes in the cell pair."""

import unittest
from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

from daiyi_grinding.adaptive_process import AdaptiveProcessController
from daiyi_grinding.workstation_process_comparison import (
    adaptive_recipe,
    engagement_seconds,
    identify_rate,
)
from daiyi_grinding.workstation_tooling import fixed_tool


def belt_pose(tool):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("y", -90, degrees=True).as_matrix()
    pose[:3, 3] = tool.contact + [0.0001, 0, 0]
    return pose


def scan(heights):
    return {
        "invalid_observations": [],
        "regions": [
            {
                "id": 1,
                "anchor_positive_estimates_mm": heights,
                "anchor_positive_lower_mm": [
                    height - 0.02 for height in heights
                ],
                "anchor_positive_observation_counts": [9, 9, 9],
                "anchor_positive_view_indices": [2, 2, 2],
            }
        ],
    }


class WorkstationProcessComparisonTests(unittest.TestCase):
    def test_only_aligned_surface_inside_the_swept_volume_gets_exposure(self):
        tool = fixed_tool("belt")
        pose = belt_pose(tool)
        far = pose.copy()
        far[1, 3] += 0.5
        points = np.array([[0, 0, 0.0004], [0, 0, 0.00005], [0, 0, 0.0004]])
        normals = np.array([[0, 0, 1], [0, 0, 1], [0, 0, -1]])
        seconds = engagement_seconds(
            tool, np.array([far, pose]), np.array([30, 2]), points, normals
        )
        np.testing.assert_array_equal(seconds, [2, 0, 0])

    def test_matched_unsaturated_contacts_update_without_a_force_input(self):
        tool = fixed_tool("belt")
        targets = [
            {
                "id": 1,
                "kind": "seam",
                "points": np.array([[0, 0, 0], [0, 0.01, 0], [0, 0.02, 0]]),
                "normals": np.array([[0, 0, 1]] * 3),
            }
        ]
        before = scan([0.4, 0.39, 0.38])
        after = scan([0.355, 0.345, 0.02])
        controller = AdaptiveProcessController()
        evidence = identify_rate(
            controller,
            before,
            after,
            targets,
            tool,
            np.array([belt_pose(tool)]),
            np.array([10.0]),
        )
        self.assertEqual(evidence["status"], "updated")
        self.assertEqual(
            [row["anchor_index"] for row in evidence["anchors"]], [0, 1]
        )
        self.assertAlmostEqual(
            evidence["update"]["basis_mm_at_unit_gain"], 0.09
        )
        self.assertNotIn("force_n", evidence["update"])
        self.assertAlmostEqual(
            controller.estimate.relative_rate, 0.53, delta=0.03
        )

        after["regions"][0]["anchor_positive_view_indices"][0] = 3
        after["regions"][0]["anchor_positive_observation_counts"][1] = 1
        self.assertEqual(
            identify_rate(
                controller,
                before,
                after,
                targets,
                tool,
                np.array([belt_pose(tool)]),
                np.array([10.0]),
            )["status"],
            "insufficient_matched_contact",
        )
        self.assertEqual(controller.estimate.updates, 1)

    def test_adaptive_stage_changes_only_the_feed_on_the_permitted_trace(self):
        path = {
            "segment_id": 1,
            "normal_height_mm": 0.48,
            "nominal_xyz": [[0, 0, 0], [0, 0.02, 0]],
            "material_allowance_mm": 0.08,
            "recipe": {"feed_mm_s": 0.5, "force_target_n": None},
            "regrind": {"minimum_lower_mm": 0.32},
        }
        original = deepcopy(path)
        fast = AdaptiveProcessController(relative_rate=1.4, relative_sigma=0.05)
        slow = AdaptiveProcessController(
            relative_rate=0.45, relative_sigma=0.05
        )
        fast_path, fast_decision = adaptive_recipe(path, fast, time_scale=1.5)
        slow_path, slow_decision = adaptive_recipe(path, slow, time_scale=1.5)
        self.assertEqual(path, original)
        self.assertGreater(
            fast_path["recipe"]["feed_mm_s"], slow_path["recipe"]["feed_mm_s"]
        )
        for result, decision in (
            (fast_path, fast_decision),
            (slow_path, slow_decision),
        ):
            self.assertEqual({**result, "recipe": path["recipe"]}, path)
            self.assertEqual(decision["applied_stage"], "roughing")
            self.assertGreaterEqual(decision["feed_scale"], 0.35)
            self.assertLessEqual(decision["feed_scale"], 1.75)


if __name__ == "__main__":
    unittest.main()
