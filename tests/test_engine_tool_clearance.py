"""Check the EC06/ED01A full-geometry motion and endpoint contracts."""

import importlib.util
import json
import math
import unittest
from dataclasses import asdict

import numpy as np

from daiyi_grinding.engine_tool_clearance import (
    ec06_rack,
    ec06_worksteps,
    ed01a_endpoints,
    ed01a_scene,
    initial_spiral,
    lifted_transfer,
    repair_transfer,
)
from daiyi_grinding.tool_clearance import ClearanceScene, Pose, Solid


class SpiralInputTests(unittest.TestCase):
    def test_np_calculated_pose_and_geometry_can_be_archived(self):
        coordinates = tuple(np.array((1, 2, 3), dtype=np.int64))
        pose = Pose(coordinates)
        solid = Solid.cylinder("disc", coordinates, 40, 3)
        self.assertEqual(
            json.loads(json.dumps(asdict(pose)))["xyz_mm"], [1, 2, 3]
        )
        self.assertEqual(
            json.loads(json.dumps(asdict(solid)))["centre_mm"], [1, 2, 3]
        )

    def test_patent_radius_and_existing_recipe_share_the_endpoint_poses(self):
        a, b = ed01a_endpoints(8)
        spiral, parameters = initial_spiral(a, b)
        lift = lifted_transfer(a, b, (0, 0, 10))
        self.assertEqual((spiral[0], spiral[-1]), (lift[0], lift[-1]))
        self.assertEqual(parameters["a_mm"], 48)
        self.assertAlmostEqual(parameters["b_mm_per_rad"] * 2 * math.pi, 28)
        self.assertEqual(lift[1].xyz_mm[2] - a.xyz_mm[2], 10)


@unittest.skipUnless(importlib.util.find_spec("fcl"), "requires python-fcl")
class EngineClearanceTests(unittest.TestCase):
    def test_between_sample_overlap_is_not_released(self):
        moving = Solid.box("tip", (-0.01, -0.01, -0.01), (0.01, 0.01, 0.01))
        obstacle = Solid.box("foil", (0.24, -0.01, -0.01), (0.26, 0.01, 0.01))
        scene = ClearanceScene((moving,), (obstacle,))
        measured = scene.audit((Pose((0, 0, 0)), Pose((1, 0, 0))))
        self.assertEqual(measured["collision_samples"], 0)
        self.assertEqual(measured["separation_status"], "unresolved")
        self.assertEqual(measured["intervals_without_separation_proof"], 1)
        self.assertFalse(measured["gate_passed"])

    def test_rotation_sweeps_the_motor_when_origin_does_not_translate(self):
        arm = Solid.box("motor", (39, -1, -1), (41, 1, 1))
        y = 20 * math.sqrt(3)
        obstacle = Solid.box("rack", (19, y - 1, -1), (21, y + 1, 1))
        scene = ClearanceScene((arm,), (obstacle,))
        measured = scene.audit(
            (
                Pose((0, 0, 0)),
                Pose((0, 0, 0), (0, 0, 2 * math.pi / 3)),
            ),
            keep_samples=True,
        )
        self.assertGreater(measured["samples"][0]["signed_gap_mm"], 8)
        self.assertGreater(measured["samples"][-1]["signed_gap_mm"], 8)
        self.assertGreater(measured["collision_samples"], 0)
        self.assertLessEqual(measured["max_surface_step_bound_mm"], 0.5)
        self.assertEqual(measured["translation_length_mm"], 0)

    def test_nominal_precontact_requires_40_mm_continuously(self):
        disc = Solid.cylinder("disc", (0, 0, 0), 25, 3)
        surface = Solid.box("surface", (-40, -40, -10), (40, 40, 0))
        scene = ClearanceScene((disc,), (surface,))
        for gap, expected in ((40, True), (39.9, False)):
            with self.subTest(gap=gap):
                poses = (Pose((-5, 0, 25 + gap)), Pose((5, 0, 25 + gap)))
                measured = scene.audit(
                    poses, precontact_pairs=[("disc", "surface")]
                )
                self.assertEqual(measured["gate_passed"], expected)
                self.assertAlmostEqual(
                    measured["minimum_signed_gap_mm"], gap, places=4
                )

    def test_ec06_transfer_repair_sees_assembly_collision_missed_by_disc(self):
        case = next(ec06_worksteps())
        full = case["scene"]
        start, end = case["strokes"][1]["entry"]
        disc_only = ClearanceScene((full.solids["disc"],), full.fixed)
        self.assertTrue(disc_only.audit((start, end))["gate_passed"])
        direct, before, repair, rejected = repair_transfer(
            full, start, end, case["outward"]
        )
        self.assertEqual(before["closest"]["pair"], ("motor", "fixture_post"))
        self.assertGreater(before["collision_samples"], 0)
        self.assertEqual((repair[0], repair[-1]), direct)
        self.assertTrue(full.audit(repair)["gate_passed"])
        self.assertTrue(any(not attempt["gate_passed"] for attempt in rejected))

    def test_ed01a_recipe_reports_no_collision_and_a_failed_8_mm_gate(self):
        scene = ed01a_scene(ribs=True)
        start, end = ed01a_endpoints(8)
        spiral, _ = initial_spiral(start, end)
        measured_spiral = scene.audit(spiral)
        measured_lift = scene.audit(lifted_transfer(start, end, (0, 0, 10)))
        self.assertGreater(measured_spiral["collision_samples"], 0)
        self.assertGreater(
            measured_spiral["translation_length_mm"],
            measured_lift["translation_length_mm"],
        )
        self.assertEqual(measured_lift["separation_status"], "continuous_clear")
        self.assertFalse(measured_lift["gate_passed"])
        self.assertGreater(measured_lift["minimum_signed_gap_mm"], 0)
        self.assertLess(measured_lift["minimum_signed_gap_mm"], 8)

    def test_fixed_under_clearance_rack_endpoint_produces_no_replan(self):
        scene, (outside, predock, _) = ec06_rack(loaded=True)
        _, before, planned, attempted = repair_transfer(
            scene, outside, predock, 1
        )
        self.assertAlmostEqual(before["samples"][0]["signed_gap_mm"], 7)
        self.assertAlmostEqual(before["samples"][-1]["signed_gap_mm"], 7)
        self.assertIsNone(planned)
        self.assertFalse(attempted)

    def test_replanned_rack_reaches_same_seat_with_and_without_gripper(self):
        for loaded in (False, True):
            with self.subTest(loaded=loaded):
                baseline, original = ec06_rack(loaded)
                scene, (outside, predock, seat) = ec06_rack(
                    loaded, replan_rack=True
                )
                self.assertEqual(seat, original[-1])
                self.assertEqual(scene.fixed, baseline.fixed)
                for first, last in ((outside, predock), (predock, outside)):
                    direct, before, route, _ = repair_transfer(
                        scene, first, last, 1
                    )
                    self.assertEqual((route[0], route[-1]), direct)
                    self.assertTrue(scene.audit(route)["gate_passed"])
                    if loaded:
                        self.assertGreater(before["collision_samples"], 0)
                self.assertTrue(scene.audit((predock, seat))["gate_passed"])
                self.assertTrue(scene.audit((seat, predock))["gate_passed"])
