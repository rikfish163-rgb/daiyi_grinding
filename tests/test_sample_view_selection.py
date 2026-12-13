"""View selection uses measured coverage; fusions contain only raw returns."""

import contextlib
import copy
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import trimesh

from daiyi_grinding import sample_acquisition_run as matrix_runner
from daiyi_grinding import sample_view_selection as selector
from daiyi_grinding.sample_acquisition import (
    CameraCalibration,
    NoiseModel,
    SurfaceReference,
    observe_surface,
    render_mesh,
)


def _cad_inputs(directory):
    directory.mkdir()
    for sample_id in ("s01", "s02", "s03"):
        mesh = trimesh.creation.annulus(
            r_min=0.025, r_max=0.04, height=0.045, sections=16
        )
        mesh.apply_translation([0, 0, 0.0225])
        path = directory / f"wp_{sample_id}_c0.stl"
        path.write_bytes(mesh.export(file_type="stl"))
        theta = np.linspace(0, 2 * np.pi, 49)
        curve = np.column_stack(
            [0.04 * np.cos(theta), 0.04 * np.sin(theta), np.full(49, 0.045)]
        )
        geometry = {
            "units": "m",
            "workpiece_id": sample_id,
            "outer_extents_mm": [80, 80, 45],
            "candidate_roots": [
                {
                    "name": "upper_interface",
                    "points_m": curve.tolist(),
                    "removal_authorized": False,
                }
            ],
        }
        (directory / f"wp_{sample_id}_geometry.json").write_text(
            json.dumps(geometry), encoding="utf-8"
        )
        (directory / f"wp_{sample_id}.json").write_text(
            json.dumps(
                {"cad_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            ),
            encoding="utf-8",
        )


class ViewSelectionTests(unittest.TestCase):
    def test_greedy_changes_station_only_from_measured_coverage(self):
        predictions = np.array([[True, True, False], [False, False, True]])
        weights = np.array([0.3, 0.3, 0.4])
        observed = np.zeros(3, bool)
        first, scores = selector.select_view(
            "cad_observed_greedy", 0, predictions, weights, observed, []
        )
        self.assertEqual(first, 0)
        np.testing.assert_allclose(scores, [0.6, 0.4])
        observed[:2] = True
        second, _ = selector.select_view(
            "cad_observed_greedy", 1, predictions, weights, observed, [first]
        )
        self.assertEqual(second, 1)

    def test_fixed_views_are_unique_and_ignore_observed_probe_scores(self):
        views = selector.candidate_views()
        predictions = np.ones((len(views), 3), bool)
        selected = []
        for step, direction in enumerate(selector.FIXED_VIEWS):
            choice, _ = selector.select_view(
                "fixed_multi_angle",
                step,
                predictions,
                np.ones(3),
                np.ones(3, bool),
                selected,
            )
            self.assertEqual(
                (views[choice].azimuth_deg, views[choice].elevation_deg),
                direction,
            )
            selected.append(choice)
        self.assertEqual(len(set(selected)), 12)

    def test_deterministic_probe_weights_integrate_area_and_preserve_normal_geometry(
        self,
    ):
        mesh = trimesh.creation.box(extents=[0.06, 0.05, 0.04])
        geometry = {
            "candidate_roots": [
                {
                    "name": "edge",
                    "points_m": [[-0.03, 0.025, 0.02], [0.03, 0.025, 0.02]],
                }
            ]
        }
        vertices_before = mesh.vertices.copy()
        reference, areas, weights, priorities = selector.normal_cad_probes(
            mesh, geometry
        )
        replay = selector.normal_cad_probes(mesh, geometry)
        np.testing.assert_array_equal(reference.points_m, replay[0].points_m)
        np.testing.assert_array_equal(mesh.vertices, vertices_before)
        self.assertAlmostEqual(float(areas.sum()), mesh.area)
        self.assertAlmostEqual(float(weights.sum()), sum(priorities.values()))
        self.assertTrue((areas > 0).all())
        self.assertFalse(
            selector.NOMINAL_CORRECTION["calibration_or_ICP_estimated"]
        )

    def test_empty_noisy_returns_never_gain_coverage_from_ideal_preview(self):
        mesh = trimesh.creation.box(extents=[0.08, 0.08, 0.04])
        camera = CameraCalibration(97, 73)
        transform = selector.view_transform(mesh, selector.CandidateView(0, 0))
        surface = render_mesh(mesh, transform, camera)
        reference, _, _, _ = selector.normal_cad_probes(
            mesh,
            {
                "candidate_roots": [
                    {
                        "name": "edge",
                        "points_m": [[0.04, 0, -0.02], [0.04, 0, 0.02]],
                    }
                ]
            },
        )
        predicted = selector.project_cad_targets(
            mesh, reference, surface, transform, camera
        )[1]
        self.assertTrue(predicted.any())
        empty = observe_surface(
            surface, transform, camera, NoiseModel(dropout_probability=1), 42
        )
        covered = selector.measured_target_mask(
            mesh, reference, surface, empty.depth_m, transform, camera
        )
        self.assertFalse(covered.any())
        self.assertTrue(np.isnan(empty.depth_m).all())

    def test_hidden_thin_backface_is_not_observed_by_nearby_front_return(self):
        front = trimesh.Trimesh(
            vertices=[
                [-0.02, -0.02, 0.45],
                [0.02, -0.02, 0.45],
                [0.02, 0.02, 0.45],
                [-0.02, 0.02, 0.45],
            ],
            faces=[[0, 2, 1], [0, 3, 2]],
            process=False,
        )
        back = front.copy()
        back.apply_translation([0, 0, 0.0004])
        back.faces = back.faces[:, ::-1]
        mesh = trimesh.util.concatenate([front, back])
        camera, transform = CameraCalibration(97, 73), np.eye(4)
        surface = render_mesh(mesh, transform, camera)
        depth = observe_surface(
            surface, transform, camera, NoiseModel(), 3
        ).depth_m
        reference = SurfaceReference(
            np.array([[0.002, 0, 0.45], [0.002, 0, 0.4504]]),
            np.array([0, 2]),
            {},
            {},
        )
        visible, _ = selector.project_cad_targets(
            mesh, reference, surface, transform, camera
        )
        np.testing.assert_array_equal(visible, [True, False])
        covered = selector.measured_target_mask(
            mesh, reference, surface, depth, transform, camera
        )
        self.assertFalse(covered[1])

    def test_station_range_is_nearest_vertex_z_and_bounded_by_company_range(
        self,
    ):
        mesh = trimesh.creation.box(extents=[0.17, 0.15, 0.15])
        for view in selector.candidate_views():
            transform = selector.view_transform(mesh, view)
            points = mesh.vertices @ transform[:3, :3].T + transform[:3, 3]
            self.assertAlmostEqual(float(points[:, 2].min()), 0.320)
            self.assertLess(float(points[:, 2].max()), 0.600)


class SavedFollowupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.cad = cls.root / "cads"
        cls.source = cls.root / "acquisition/matrix"
        cls.output_root = cls.root / "acquisition_followup"
        cls.output = cls.output_root / "followup"
        _cad_inputs(cls.cad)
        with (
            patch.object(matrix_runner, "ACQUISITION_ROOT", cls.source.parent),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            matrix_runner.run_experiment(
                cls.source,
                cad_root=cls.cad,
                width=97,
                height=73,
                reference_count=3000,
            )
        cls.source_summary_before = (cls.source / "summary.json").read_bytes()
        cls.env = patch.dict(
            os.environ,
            {
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            },
        )
        cls.env.start()
        with (
            patch.object(selector, "FOLLOWUP_ROOT", cls.output_root),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cls.summary = selector.run_experiment(
                cls.output, source=cls.source, budget=2
            )

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        cls.temporary.cleanup()

    def test_all_prior_views_are_shared_and_new_frame_budget_is_equal(self):
        self.assertEqual(self.summary["counts"]["source_nominal_frames"], 46)
        self.assertEqual(
            self.summary["counts"]["new_independent_measurement_frames"], 12
        )
        self.assertEqual(self.summary["counts"]["physical_samples_acquired"], 0)
        for row in self.summary["results"]:
            self.assertEqual(
                row["baseline_frames"], 22 if row["sample_id"] == "s03" else 12
            )
            self.assertEqual(row["supplement_frames"], 2)
            self.assertEqual(row["new_stations"], 2)
            self.assertEqual(row["extra_linear_slide_scan_frames"], 0)
            self.assertFalse(row["robot_reachability_evaluated"])

    def test_saved_returns_and_greedy_trace_replay_and_fusions_are_exact_raw_unions(
        self,
    ):
        audited = selector.audit_experiment(self.output)
        self.assertTrue(audited["passed"])
        self.assertEqual(audited["baseline_frames_recomputed"], 46)
        self.assertEqual(audited["new_frames_exactly_replayed"], 12)
        self.assertEqual(
            audited["strategy_fusions_and_selection_traces_verified"], 6
        )

    def test_evaluation_samples_and_measurement_seed_do_not_enter_planner(self):
        for sample_id in ("s01", "s02", "s03"):
            path = (
                self.output / f"planning/{sample_id}/selection_definition.json"
            )
            definition = json.loads(path.read_text())
            self.assertFalse(
                definition["evaluation_reference_used_by_selector"]
            )
            self.assertFalse(definition["measurement_seed_used_by_selector"])
        captures = json.loads((self.output / "captures.json").read_text())
        baseline = json.loads((self.source / "captures.json").read_text())
        seeds = [r["rng_seed"] for r in captures]
        self.assertEqual(len(set(seeds)), len(seeds))
        self.assertFalse(set(seeds) & {r["rng_seed"] for r in baseline})

    def test_history_and_invalid_output_are_protected_before_mutation(self):
        with patch.object(selector, "FOLLOWUP_ROOT", self.output_root):
            with self.assertRaises(FileExistsError):
                selector.run_experiment(
                    self.output, source=self.root / "missing"
                )
            for budget in (-1, 0, 13, True):
                with self.assertRaises(ValueError):
                    selector.run_experiment(
                        self.output_root / "invalid",
                        source=self.source,
                        budget=budget,
                    )
        self.assertEqual(
            self.source_summary_before,
            (self.source / "summary.json").read_bytes(),
        )
        self.assertFalse((self.output_root / "invalid").exists())

    def test_modified_source_hash_rejected_before_new_directory(self):
        rows = copy.deepcopy(selector._source_rows(self.source))
        rows[0]["raw_depth_cloud_sha256"] = "0" * 64
        output = self.output_root / "bad_source"
        with (
            patch.object(selector, "FOLLOWUP_ROOT", self.output_root),
            patch.object(selector, "_source_rows", return_value=rows),
            self.assertRaisesRegex(ValueError, "hash mismatch"),
        ):
            selector.run_experiment(output, source=self.source)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
