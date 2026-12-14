"""Regression tests for the optional higher fidelity turntable trial."""

import unittest
from types import SimpleNamespace

import mujoco
import numpy as np

from daiyi_grinding.fixed_station.inspection import SideInspection
from daiyi_grinding.fixed_station.model import HeadRemoval, MountedHead
from daiyi_grinding.fixed_station.planning import recipe
from daiyi_grinding.fixed_station.precision import (
    collision_lift,
    depth_stress,
    depth_uncertainty,
    footprint_lift,
    refine_normals,
)
from daiyi_grinding.perception import Detection
from daiyi_grinding.turntable import main, parser
from daiyi_grinding.workstation_inspection import sample_depth
from daiyi_grinding.workstation_motion import joint_curve
from daiyi_grinding.workstation_runtime import simulation_lock
from tests.test_workstation_session import inherited_mujoco_lock


class PrecisionTests(unittest.TestCase):
    def test_nominal_stock_collision_clearance_uses_only_rigid_proxies(self):
        scene = """
            <mujoco><worldbody>
              <geom name="wp_proxy_0" type="box" size=".02 .02 .01" pos="0 0 -.00995"/>
              <geom name="added_defect_0" type="box" size=".01 .01 .003"/>
              <geom name="head_abrasive" type="cylinder" size=".005 .004" pos="0 0 .1"/>
            </worldbody></mujoco>"""
        with simulation_lock(already_held=inherited_mujoco_lock(), wait=True):
            model = mujoco.MjModel.from_xml_string(scene)
            scratch = mujoco.MjData(model)
            mujoco.mj_forward(model, scratch)
            before = scratch.geom_xpos.copy(), scratch.geom_xmat.copy()
            args = (model, scratch, "head_abrasive")
            axes = np.array([[0, 0, 1.0]])
            lift = collision_lift(
                *args, np.zeros((1, 3)), axes, [0], 0.00008, 0.0003
            )
            self.assertAlmostEqual(lift[0], 0.00005, delta=1e-6)
            with self.assertRaisesRegex(ValueError, "间隙"):
                collision_lift(
                    *args, np.zeros((1, 3)), axes, [0], 0.00008, 0.0001
                )
            np.testing.assert_array_equal(before[0], scratch.geom_xpos)
            np.testing.assert_array_equal(before[1], scratch.geom_xmat)

    def test_turning_into_surface_does_not_blend_approach_and_trace(self):
        sim = SimpleNamespace(
            precision=True,
            mounted_tool=True,
            data=SimpleNamespace(qpos=np.zeros(6)),
            q_index=np.arange(6),
        )
        phases = ["approach", "trace", "trace", "retract"]
        commands = [
            {"t": index, "q": np.full(6, 0.01 * index), "phase": phase}
            for index, phase in enumerate(phases, 1)
        ]
        times, curve = joint_curve(sim, commands)
        np.testing.assert_allclose(
            curve(times[1:]), [item["q"] for item in commands]
        )
        np.testing.assert_allclose(curve([1, 3], 1), 0, atol=1e-12)
        np.testing.assert_allclose(curve(2, 1), 0.01)
        sim.precision = False
        _, original = joint_curve(sim, commands)
        np.testing.assert_allclose(original([1, 3], 1), 0.01)

    def test_footprint_respects_measured_surface_support_and_finish_limit(self):
        points = np.array([[0, 0, 0], [0.01, 0, 0]])
        axes = np.array([[0, 0, 1], [0, 0, 1]])
        target = {
            "points": [[0.004, 0, 0.00006], [0.01, 0, -0.0001]],
            "normals": axes,
        }
        lift = footprint_lift(points, axes, target, 0.005, 0.00022)
        np.testing.assert_allclose(lift, [0.00006, 0])
        path = {
            "kind": "seam",
            "normal_height_mm": 1,
            "tool_diameter_mm": 10,
            "recipe": {"feed_mm_s": 7},
            "footprint_lift_mm": lift * 1000,
        }
        np.testing.assert_allclose(
            recipe(path, "removal")["offset_profile_mm"], [0.14, 0.08]
        )
        self.assertEqual(recipe(path, "clearance")["offset_mm"], 7)
        target["points"][0][2] = 0.00025
        with self.assertRaisesRegex(ValueError, "余量"):
            footprint_lift(points, axes, target, 0.005, 0.00022)
        target["points"][0] = [0.006, 0, 0]
        with self.assertRaisesRegex(ValueError, "支持"):
            footprint_lift(points, axes, target, 0.005, 0.00022)

    def test_attached_compact_peak_separates_without_creating_pixels(self):
        along, across = np.meshgrid(np.arange(81) * 0.5, [-0.5, 0, 0.5])
        ridge = np.column_stack([along.ravel(), across.ravel()])
        along, across = np.meshgrid(np.arange(1, 5), [1.5, 2, 2.5, 3, 3.5])
        peak = np.column_stack([along.ravel(), across.ravel()])
        curved = np.vstack([ridge[ridge[:, 0] >= 6], peak])
        inspection = SideInspection(SimpleNamespace(precision=True), 1)
        for points, expected in (
            (ridge, ["seam"]),
            (curved, ["seam"]),
            (np.vstack([ridge, peak]), ["seam", "burr"]),
        ):
            xyz = np.column_stack([points, np.ones(len(points))]) / 1000
            pixels = np.column_stack(
                [np.zeros(len(points), int), np.arange(len(points))]
            )
            detection = Detection(1, "seam", pixels, xyz, 40, 2, 1, 0.9, "")
            normals = np.tile([0, 0, 1], (1, len(points), 1))
            observed = {"normals": normals, "residual": xyz[None, :, 2]}
            result = inspection.classify_components([detection], observed)
            self.assertEqual([part.kind for part in result], expected)
            self.assertEqual(
                sorted(np.vstack([part.pixels for part in result])[:, 1]),
                list(range(len(points))),
            )
            detection.kind = "review"
            self.assertEqual(
                inspection.classify_components([detection], observed),
                [detection],
            )

    def test_precision_options_are_explicit(self):
        options = parser().parse_args(["--output", "trial"])
        self.assertFalse(options.precision)
        self.assertFalse(options.sensor_stress)
        self.assertEqual(options.views, "multi")
        self.assertFalse(options.dense_scan)
        with self.assertRaisesRegex(ValueError, "单视角"):
            main(["--dense-scan", "--views", "single", "--output", "trial"])

    def test_followup_responds_only_to_confirmed_observation(self):
        path = {
            "normal_height_mm": 0.6,
            "tool_diameter_mm": 10,
            "recipe": {"feed_mm_s": 10},
            "confirmed_peak_upper_mm": 1.2,
        }
        self.assertEqual(recipe(path, "removal")["feed_mm_s"], 10)
        path["followup"] = True
        self.assertEqual(recipe(path, "removal")["feed_mm_s"], 2.5)
        path["confirmed_peak_upper_mm"] = 0.5
        self.assertEqual(recipe(path, "removal")["feed_mm_s"], 5)
        for invalid in (np.nan, 0, 5.1):
            path["confirmed_peak_upper_mm"] = invalid
            with self.assertRaises(ValueError):
                recipe(path, "removal")

    def test_short_burr_feed_accounts_for_slow_centre_of_rotating_face(self):
        path = {
            "kind": "burr",
            "normal_height_mm": 2,
            "tool_diameter_mm": 10,
            "recipe": {"feed_mm_s": 7},
        }
        nominal = recipe(path, "removal")["feed_mm_s"]
        short = recipe({**path, "sweep_length_mm": 4}, "removal")
        self.assertAlmostEqual(short["feed_mm_s"], nominal * 0.24)
        self.assertEqual(
            recipe({**path, "sweep_length_mm": 12}, "removal")["feed_mm_s"],
            nominal,
        )

    def test_range_edges_and_repeat_acquisition(self):
        depth = np.full((64, 64), 0.45)
        depth[:, 32:] = 0.90
        intrinsics = np.array([[600, 0, 32], [0, 600, 32], [0, 0, 1]])
        stress = depth_stress(depth, intrinsics, 0.000045, 0.003)
        self.assertAlmostEqual(stress["sigma_m"][30, 50], 0.00018)
        self.assertAlmostEqual(stress["sigma_m"][30, 10], 0.000045)
        self.assertGreater(stress["dropout"][30, 31], stress["dropout"][30, 10])
        frames = sample_depth(
            depth, np.random.default_rng(42), **stress, frame_count=5
        )
        repeated = sample_depth(
            depth, np.random.default_rng(42), **stress, frame_count=5
        )
        for actual, expected in zip(frames, repeated):
            np.testing.assert_array_equal(actual, expected)
        measured, _, counts = frames
        self.assertTrue(np.isnan(measured[counts == 0]).all())
        uncertainty = depth_uncertainty(
            measured, counts, 0.000045, 0.000015, 0.03
        )
        self.assertTrue(np.all(uncertainty >= 0.03))
        self.assertGreater(uncertainty[30, 50], uncertainty[30, 10])

    def test_local_exposure_depends_on_radius_and_overlap(self):
        sim = SimpleNamespace(
            precision=True, private_defects=[], tool=MountedHead()
        )
        removal = HeadRemoval(sim, rate_mm_s=2)
        vertices = np.zeros((4, 3))
        vertices[:, 1] = [0, 0.002, 0.004, 0.004]
        depth = np.array([0.001, 0.001, 0.001, 0.000075])
        limits = removal.depth_limit(
            {"vertices": vertices}, np.eye(4), depth, 0.002
        )
        np.testing.assert_allclose(limits * 1e6, [0, 2.4, 4.8, 2.4])
        sim.precision = False
        self.assertEqual(
            removal.depth_limit({}, np.eye(4), depth, 0.002), 0.000004
        )

    def test_blend_stays_on_same_face(self):
        points = [[0, 0, 0], [0.001, 0, 0], [0.002, 0, 0]]
        axes = np.array([[0, 0, 1], [0.1, 0, 0.995], [1, 0, 0]])
        blended = refine_normals(points, axes)
        np.testing.assert_allclose(np.linalg.norm(blended, axis=1), 1)
        np.testing.assert_array_equal(blended[-1], axes[-1])
        self.assertLess(blended[1, 0], 0.1)
