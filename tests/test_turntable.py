"""Fixture-held stage-one and reinspection regressions."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from daiyi_grinding.fixed_station.inspection import (
    SideInspection,
    covered_fragments,
    interrupted_seams,
    measured_plane,
    sparse_excess,
)
from daiyi_grinding.fixed_station.model import (
    HeadRemoval,
    MountedHead,
    TurntableStation,
)
from daiyi_grinding.fixed_station.planning import local_normals, recipe
from daiyi_grinding.perception import Detection
from daiyi_grinding.turntable import (
    cycle,
    execute_group,
    grade_clearance,
    inspection_hold,
    parser,
)
from daiyi_grinding.workstation_inspection import machining_required
from daiyi_grinding.workstation_motion import clip_excess
from daiyi_grinding.workstation_runtime import simulation_lock
from tests.test_workstation_session import inherited_mujoco_lock


class TurntableTests(unittest.TestCase):
    def test_group_requires_valid_tracking_home_and_contact_free_clearance(
        self,
    ):
        feedback = {
            "tracking_trace_p95_mm": 0.2,
            "surface_tracking_p95_mm": 0.3,
            "unexpected_contact_count": 0,
            "tool_contact_steps": 0,
            "interrupted": False,
            "last_phase": "home",
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("daiyi_grinding.turntable.plan_group") as plan,
            patch("daiyi_grinding.turntable.execute") as execute,
        ):
            sim = SimpleNamespace(
                output=Path(directory),
                gripper_weld=None,
                fixture_weld=0,
                data=SimpleNamespace(eq_active=np.array([1, 0])),
                cell_config={"planning": {"tracking_p95_limit_mm": 1.0}},
            )
            plan.return_value = ([], {"passed": True})
            for mode, changes, expected in (
                ("clearance", {}, True),
                ("clearance", {"tool_contact_steps": 1}, False),
                ("removal", {"tool_contact_steps": 1}, True),
                ("removal", {"last_phase": "trace"}, False),
                ("removal", {"surface_tracking_p95_mm": -0.1}, False),
                ("removal", {"tracking_trace_p95_mm": False}, False),
            ):
                with self.subTest(mode=mode, changes=changes):
                    execute.return_value = ({**feedback, **changes}, None)
                    result = execute_group(sim, [], mode, None, "test_")
                    self.assertIs(result["motion_passed"], expected)

    def test_budget_stops_after_final_scan_without_releasing_excess(self):
        normal = [0, 0, 1]
        points = [[0, 0, 0], [0.002, 0, 0]]
        target = {"id": 1, "points": points, "normals": [normal, normal]}
        path = {"detection_id": 1, "nominal_xyz": points, "normal": normal}
        metrics = {
            "review_path_guard": {"blocked_paths_count": 0},
            "metrics": {"matched_defect_count": 1},
            "generated_defects": 1,
        }
        residual = {
            "automatic_regrind_allowed": True,
            "overgrind": 0,
            "uncertain": 0,
            "regions": [{"observed_anchors": 2, "anchors": 2}],
            "local_regrind": {"unmapped_anchors": []},
            "observational_release": False,
            "needs_rework": 1,
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(SideInspection, "scan") as scan,
            patch.object(SideInspection, "rotate"),
            patch.object(
                SideInspection, "registered_targets", return_value=[target]
            ),
            patch("daiyi_grinding.turntable.execute_group") as execute,
        ):
            sim = SimpleNamespace(
                seed=42,
                case="seam",
                private_defects=[],
                output=Path(directory),
                workpiece_id="097",
                camera_config={},
                tool=MountedHead(),
            )
            scan.side_effect = [
                ([], [path], metrics),
                ([], [path], {**metrics, "region_reinspection": residual}),
            ]
            execute.return_value = {
                "motion_passed": True,
                "executed": True,
                "preflight": {"rows": [{"admitted": True}]},
            }
            result = cycle(sim, "removal", 1, 0.65, None)
            execute.assert_called_once()
            self.assertEqual(len(result["scans"]), 2)
            self.assertEqual(result["stop_reason"], "pass_budget_exhausted")
            self.assertTrue(result["motion_gate_passed"])
            self.assertFalse(result["observational_release"])
            self.assertFalse(result["goal_complete"])

    def test_broken_ridges_stay_separate_and_do_not_relabel_round_burrs(self):
        def fragment(start, angle, width=1.5):
            axis = np.array([np.cos(angle), np.sin(angle), 0])
            points = np.arange(11)[:, None] * 0.001 * axis + [start, 0, 0]
            return Detection(
                1, "burr", np.zeros((11, 2), int), points, 10, width, 1, 1, ""
            )

        pieces = [
            fragment(0, 0),
            fragment(0.016, 0.1),
            fragment(0.032, 1.57),
            fragment(0.033, 0, 6),
            fragment(0.08, 0),
        ]
        result = interrupted_seams(pieces)
        self.assertEqual(
            [item.kind for item in result],
            ["seam", "seam", "burr", "burr", "burr"],
        )
        for before, after in zip(pieces, result):
            np.testing.assert_array_equal(before.xyz, after.xyz)

    def test_low_shoulders_do_not_hide_a_thin_ridge(self):
        ridge = SimpleNamespace(
            kind="seam",
            pixels=np.column_stack([np.zeros(20, int), np.arange(20)]),
        )
        normals = np.tile([0.0, 0, 1], (1, 20, 1))
        measured = normals * 0.00024
        measured[:, 8:11, 2] = 0.00038
        observation = {
            "normals": normals,
            "xyz": measured,
            "reference_xyz": np.zeros_like(measured),
        }
        self.assertFalse(machining_required(ridge, observation))
        observation["seam_height_quantile"] = (
            SideInspection.seam_height_quantile
        )
        self.assertTrue(machining_required(ridge, observation))
        measured[:, 8:11, 2] = 0.00026
        self.assertFalse(machining_required(ridge, observation))

    def test_rotated_tip_clips_only_at_measured_axial_depth_and_radius(self):
        fixture = np.eye(4)
        fixture[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
        fixture[:3, 3] = [0.8, -1.2, 0.7]
        tip = fixture @ np.diag([1, -1, -1, 1])
        tip[0, 3] += 0.0001
        sim = SimpleNamespace(
            private_defects=[],
            gripper="tip",
            workpiece="part",
            body_transform={"tip": tip, "part": fixture}.__getitem__,
        )
        pose = HeadRemoval(sim, rate_mm_s=2).tool_pose()
        base = np.array([[0, 0, 0], [0.006, 0, 0], [0, 0.006, 0]])
        normals = np.tile([0, 0, 1], (3, 1))
        clipped, cut = clip_excess(
            base + normals * 0.002, base, normals, pose, MountedHead()
        )
        np.testing.assert_array_equal(cut, [True, False, False])
        np.testing.assert_allclose(clipped[:, 2], [0.0001, 0.002, 0.002])

    def test_clearance_default_and_recipe_limits(self):
        options = parser().parse_args(["--output", "new"])
        self.assertEqual(options.mode, "clearance")
        path = {
            "normal_height_mm": 2.5,
            "tool_diameter_mm": 10,
            "recipe": {"feed_mm_s": 10},
        }
        dry = recipe(path, options.mode)
        self.assertEqual(dry["spindle_rad_s"], 0)
        self.assertGreater(dry["offset_mm"], 5)
        thick = recipe(path, "removal")
        thin = recipe({**path, "normal_height_mm": 0.6}, "removal")
        self.assertGreater(thick["spindle_rad_s"], thin["spindle_rad_s"])
        self.assertLess(thick["feed_mm_s"], thin["feed_mm_s"])
        for value in (0, np.nan, 6):
            with self.assertRaises(ValueError):
                recipe({**path, "normal_height_mm": value}, "removal")
        with self.assertRaises(ValueError):
            cycle(None, "removal", 3, 2, None, detector="plane")

    def test_plane_moves_with_unseen_flat_part_and_rejects_dropout(self):
        camera = np.diag([1.0, -1, -1, 1])
        camera[2, 3] = 1
        intrinsics = np.array([[600, 0, 30], [0, 600, 30], [0, 0, 1]])
        for distance in (0.65, 0.71):
            depth = np.full((60, 60), distance)
            depth[20:40, 30:32] -= 0.002
            reference, mask = measured_plane(depth, intrinsics, camera)
            self.assertAlmostEqual(reference[30, 30], distance)
            self.assertTrue(mask[30, 30])
        with self.assertRaises(ValueError):
            measured_plane(np.full_like(depth, np.nan), intrinsics, camera)

    def test_only_fully_overlapping_fragments_are_deduplicated(self):
        seam = {"kind": "seam", "nominal_xyz": [[0, 0, 0], [0.002, 0, 0]]}
        burr = {
            "kind": "burr",
            "detection_id": 2,
            "nominal_xyz": [[0, 0.001, 0]],
        }
        separate = {**burr, "detection_id": 3, "nominal_xyz": [[0, 0.008, 0]]}
        self.assertEqual(covered_fragments([seam, burr, separate], 0.005), {2})
        self.assertEqual(covered_fragments([burr, separate], 0.005), set())

    def test_curve_normals_require_local_matching_face(self):
        path = {"normal": [0, 0, 1], "nominal_xyz": [[0, 0, 0], [0.002, 0, 0]]}
        target = {"points": [[0, 0, 0]], "normals": [[0, 0, 1]]}
        np.testing.assert_allclose(local_normals(path, target), [[0, 0, 1]] * 2)
        for change in ({"normals": [[0, 0, -1]]}, {"points": [[0.02, 0, 0]]}):
            with self.assertRaises(ValueError):
                local_normals(path, {**target, **change})

    def test_isolated_measured_residual_prevents_false_release(self):
        observation = {
            "surface": np.ones((1, 2), bool),
            "mask": np.zeros((1, 2), bool),
            "depth_sample_counts": np.array([[9, 0]]),
            "xyz": np.array([[[0, 0, 0.0004], [0, 0, 0.002]]]),
            "reference_xyz": np.zeros((1, 2, 3)),
            "normals": np.array([[[0, 0, 1], [0, 0, 1]]]),
            "noise_sigma_mm": 0.02,
        }
        self.assertEqual(sparse_excess(observation), 1)
        observation["xyz"][0, 0, 2] = 0.0001
        self.assertEqual(sparse_excess(observation), 0)

    def test_missing_or_negative_observation_stops_new_paths(self):
        quality = {
            "automatic_regrind_allowed": True,
            "overgrind": 0,
            "uncertain": 0,
            "regions": [{"observed_anchors": 2, "anchors": 3}],
        }
        metrics = {
            "review_path_guard": {"blocked_paths_count": 0},
            "region_reinspection": quality,
        }
        paths = [{"detection_id": 1}]
        self.assertEqual(
            inspection_hold([], paths, metrics), "incomplete_reinspection"
        )
        quality["automatic_regrind_allowed"] = False
        self.assertEqual(
            inspection_hold([], paths, metrics), "unsafe_reinspection"
        )
        self.assertEqual(
            inspection_hold([{"kind": "review"}], paths, metrics),
            "review_required",
        )

    def test_scoring_does_not_credit_a_missed_wall(self):
        part = {
            "name": "outer_wall",
            "kind": "burr",
            "base": np.zeros((1, 3)),
            "initial": np.array([[0.002, 0, 0]]),
            "normals": np.array([[1, 0, 0]]),
        }
        removal = SimpleNamespace(
            parts=[part], sim=SimpleNamespace(tool=MountedHead())
        )
        for sample, expected in (([0, 0, 0.007], 0), ([0.007, 0, 0], 1)):
            self.assertEqual(
                grade_clearance(removal, [sample])[0]["covered"], expected
            )

    def test_actual_fixed_fixture_keeps_camera_and_skips_normal_part(self):
        with simulation_lock(already_held=inherited_mujoco_lock(), wait=True):
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory)
                sim = TurntableStation(
                    output,
                    1211,
                    "normal",
                    workpiece_id="021",
                    camera_setup="low_side_simulation",
                )
                try:
                    camera = sim.camera_info(frame="world")[1]
                    self.assertIsNone(sim.gripper_weld)
                    self.assertEqual(
                        sim.model.body(sim.gripper).name, "tool_tip"
                    )
                    result = cycle(sim, "clearance", 1, 2, [0, 60])
                    self.assertEqual(
                        result["stop_reason"], "no_actionable_detection"
                    )
                    self.assertFalse(result["stage_one_passed"])
                    self.assertFalse(result["observational_release"])
                    self.assertEqual(result["passes"], [])
                    views = json.loads(
                        (output / "scan_00_views.json").read_text()
                    )
                    for view in views:
                        np.testing.assert_allclose(
                            view["T_world_camera"], camera
                        )
                    self.assertAlmostEqual(
                        views[1]["encoder_angle_deg"], 60, delta=0.1
                    )
                    self.assertTrue(sim.state()["fixture_attached"])
                finally:
                    sim.close()
