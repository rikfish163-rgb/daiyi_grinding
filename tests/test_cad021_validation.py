"""021 nominal CAD control and explicitly simulated process evidence."""

import copy
import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from daiyi_grinding.cad021_validation import (
    nominal_chart,
    observed_change,
    registered_targets,
    scan_021,
)
from daiyi_grinding.perception import unproject
from daiyi_grinding.project import ROOT
from daiyi_grinding.workpiece_packages import load_workpiece_package
from daiyi_grinding.workstation_defects import generate_cell_defects
from daiyi_grinding.workstation_quality import Reinspection
from daiyi_grinding.workstation_regrind import regrind_paths

CAD021_MESH = ROOT / "assets/ier220_workstation/meshes/workpiece/wp_021_c0.stl"
PROCESS_INPUT = {
    "workpiece_id": "021",
    "coordinate_frame": "workpiece_021",
    "units": "m",
    "nominal_xyz": [
        [-0.205, 0.089, 0.361],
        [-0.204, 0.089, 0.361],
        [-0.203, 0.089, 0.361],
    ],
    "normal": [0, 0, 1],
    "peak_height_mm": 1.5,
    "height_variation_mm": 0.05,
    "footprint_radius_mm": 3.5,
    "scope": "explicit_synthetic_process",
}


class Cad021DefectTests(unittest.TestCase):
    def test_explicit_excess_is_reproducible_attached_and_separate_from_cad(
        self,
    ):
        digest = hashlib.sha256(CAD021_MESH.read_bytes()).hexdigest()
        original = copy.deepcopy(PROCESS_INPUT)
        first = generate_cell_defects(
            CAD021_MESH, 20261202, "cad021_process", PROCESS_INPUT
        )
        second = generate_cell_defects(
            CAD021_MESH, 20261202, "cad021_process", PROCESS_INPUT
        )
        self.assertEqual(len(first), 1)
        mesh, metadata = first[0]
        np.testing.assert_array_equal(mesh.vertices, second[0][0].vertices)
        self.assertEqual(metadata["scope"], "explicit_synthetic_process")
        self.assertEqual(metadata["workpiece_id"], "021")
        self.assertGreater(metadata["height_peak_mm"], 1.0)
        np.testing.assert_allclose(
            np.asarray(metadata["base_vertices"])[:, 2], 0.361, atol=1e-8
        )
        self.assertEqual(PROCESS_INPUT, original)
        self.assertEqual(
            hashlib.sha256(CAD021_MESH.read_bytes()).hexdigest(), digest
        )

    def test_normal_021_has_no_injected_excess(self):
        self.assertEqual(
            generate_cell_defects(CAD021_MESH, 20261202, "normal"), []
        )

    def test_021_process_cannot_borrow_another_cad_identity(self):
        wrong_mesh = (
            ROOT / "assets/ier220_workstation/meshes/workpiece/wp_097_c0.stl"
        )
        with self.assertRaisesRegex(ValueError, "登记的 021 CAD"):
            generate_cell_defects(
                wrong_mesh, 20261202, "cad021_process", PROCESS_INPUT
            )

    def test_process_requires_explicit_metric_input_and_positive_height(self):
        for field, value in (
            ("units", "mm"),
            ("coordinate_frame", "workpiece_097"),
            ("peak_height_mm", -1),
            ("peak_height_mm", float("nan")),
            ("scope", "enterprise_measurement"),
        ):
            profile = {**PROCESS_INPUT, field: value}
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValueError):
                    generate_cell_defects(
                        CAD021_MESH, 20261202, "cad021_process", profile
                    )


def sensor_observation(height_mm, *, sample_count=25):
    """Build a measured planar RGB-D chart with independently known residual."""
    intrinsics = np.array(
        [[1000, 0, 31.5], [0, 1000, 31.5], [0, 0, 1]], dtype=float
    )
    camera = np.eye(4)
    camera[:3, :3] = np.diag([1, -1, -1])
    camera[:3, 3] = [-0.204, 0.089, 0.861]
    reference = np.full((64, 64), 0.5)
    nominal = unproject(reference, intrinsics, camera)
    disk = np.linalg.norm(nominal[..., :2] - [-0.204, 0.089], axis=2) < 0.0035
    depth = reference - disk * height_mm / 1000
    return {
        "K": intrinsics,
        "T": camera,
        "reference_xyz": nominal,
        "xyz": unproject(depth, intrinsics, camera),
        "surface": np.ones(reference.shape, bool),
        "selection": np.ones(reference.shape, bool),
        "normals": np.broadcast_to([0.0, 0.0, 1.0], (*reference.shape, 3)),
        "noise_sigma_mm": 0.025,
        "depth_sample_counts": np.full(reference.shape, sample_count, int),
        "depth_frame_count": sample_count,
        "depth": depth,
        "reference_depth": reference,
    }


class Cad021ObservedControlTests(unittest.TestCase):
    def setUp(self):
        self.chart = nominal_chart()
        self.targets = registered_targets(self.chart)
        self.sources = [
            {**self.chart["paths"][0], "material_allowance_mm": 0.08}
        ]

    def quality(self, height_mm, *, sample_count=25, missing=False):
        observation = sensor_observation(height_mm, sample_count=sample_count)
        if missing:
            observation["surface"][32, 30] = False
        tracker = Reinspection(self.targets, coordinate_frame="workpiece_021")
        tracker.observe(observation, 0)
        return tracker.report(0.3)

    def test_normal_chart_creates_no_machining_path(self):
        quality = self.quality(0.0)
        paths, report = regrind_paths(self.targets, quality, self.sources)
        self.assertTrue(quality["observational_release"])
        self.assertEqual(paths, [])
        self.assertEqual(report["positive_anchor_count"], 0)
        self.assertEqual(
            quality["signed_limits_mm"], {"lower": -0.3, "upper": 0.3}
        )

    def test_confirmed_depth_excess_selects_the_unchanged_nominal_trace(self):
        quality = self.quality(0.6)
        paths, report = regrind_paths(self.targets, quality, self.sources)
        self.assertEqual(len(paths), 1)
        self.assertEqual(report["positive_anchor_count"], 3)
        self.assertEqual(
            paths[0]["nominal_xyz"], self.chart["paths"][0]["nominal_xyz"]
        )
        self.assertEqual(paths[0]["recipe"]["feed_mm_s"], 7)
        self.assertGreater(paths[0]["normal_height_mm"], 0.3)
        self.assertFalse(paths[0]["regrind"]["truth_used_for_control"])

    def test_missing_uncertain_negative_or_single_sample_excess_is_held(self):
        for quality in (
            self.quality(0.0, missing=True),
            self.quality(0.29),
            self.quality(-0.36),
            self.quality(0.6, sample_count=1),
        ):
            with self.subTest(quality=quality["regions"][0]["status"]):
                paths, _ = regrind_paths(self.targets, quality, self.sources)
                self.assertEqual(paths, [])
                self.assertFalse(quality["observational_release"])

    def test_measured_removal_requires_identical_points_and_signed_intervals(
        self,
    ):
        before, after = self.quality(0.6), self.quality(0.1)
        change = observed_change(before, after)
        self.assertEqual(change["paired_anchors"], 5)
        self.assertGreater(change["largest_confirmed_removed_lower_mm"], 0.39)
        self.assertFalse(change["truth_used_for_measurement"])
        after["regions"][0]["points_m"][0][0] += 0.001
        with self.assertRaisesRegex(ValueError, "更换了登记测点"):
            observed_change(before, after)


class Observed021Fixture:
    """A sensor-only fixture whose private plant metadata is inaccessible."""

    def __init__(self, output, height_mm):
        self.output = Path(output)
        self.observation = sensor_observation(height_mm)
        self.workpiece_package = load_workpiece_package("021")
        self.cell_config = copy.deepcopy(self.workpiece_package.cell.config)
        self.cell_config["camera"].update(width=64, height=64)
        self.tool = SimpleNamespace(footprint_radius=0.079)
        self.data = SimpleNamespace(qpos=np.zeros(1), time=0.0)
        self.model = SimpleNamespace(geom=lambda name: SimpleNamespace(id=7))
        self.table_qadr = 0
        self.workpiece = 1

    @property
    def private_defects(self):
        raise AssertionError("021 observation read generated defect truth")

    @property
    def evaluation_stock(self):
        raise AssertionError("021 observation read removal truth")

    def render(self, *, mode="rgb", reference=False, **kwargs):
        del kwargs
        if mode == "depth":
            key = "reference_depth" if reference else "depth"
            return self.observation[key].copy()
        if mode == "segmentation":
            labels = np.zeros((64, 64, 2), dtype=int)
            labels[..., 0] = 7
            return labels
        return np.full((64, 64, 3), 127, dtype=np.uint8)

    def camera_info(self, **kwargs):
        del kwargs
        return self.observation["K"].copy(), self.observation["T"].copy()

    def body_transform(self, body):
        del body
        return np.eye(4)


class Cad021SensorTests(unittest.TestCase):
    def test_capture_and_decision_cannot_read_private_plant_truth(self):
        chart = nominal_chart()
        targets = registered_targets(chart)
        for excess in (0.0, 0.6):
            with (
                self.subTest(excess=excess),
                tempfile.TemporaryDirectory() as out,
            ):
                sim = Observed021Fixture(out, excess)
                with patch(
                    "daiyi_grinding.cad021_validation.Inspection.rotate"
                ):
                    quality, views = scan_021(
                        sim, targets, seed=20261202, prefix="observed_"
                    )
                self.assertFalse(quality["truth_used_for_decision"])
                self.assertEqual(
                    quality["observational_release"], excess == 0.0
                )
                self.assertEqual(len(views), 6)
                self.assertEqual(
                    len({view["acquisition_seed"] for view in views}), 6
                )
                with np.load(views[0]["observation"]["path"]) as observed:
                    self.assertEqual(
                        observed["raw_anchor_depth_samples_m"].shape, (25, 5)
                    )
                    np.testing.assert_array_equal(
                        observed["registered_points_m"],
                        np.vstack([target["points"] for target in targets]),
                    )


if __name__ == "__main__":
    unittest.main()
