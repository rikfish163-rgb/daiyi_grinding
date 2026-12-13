"""Persisted raw frames, separate denominators and input/output provenance."""

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import trimesh

from daiyi_grinding import sample_acquisition_run as runner
from daiyi_grinding.sample_acquisition import (
    CameraCalibration,
    NoiseModel,
    RenderedSurface,
    observe_surface,
)


def _inputs(directory):
    directory.mkdir()
    for sample_id in ("s01", "s02", "s03"):
        mesh = trimesh.creation.box(extents=[0.17, 0.15, 0.15])
        mesh.apply_translation([0, 0, 0.075])
        path = directory / f"wp_{sample_id}_c0.stl"
        path.write_bytes(mesh.export(file_type="stl"))
        theta = np.linspace(0, 2 * np.pi, 49)
        points = np.column_stack(
            [
                0.025 * np.cos(theta),
                0.025 * np.sin(theta),
                np.full(len(theta), 0.15),
            ]
        )
        geometry = {
            "units": "m",
            "workpiece_id": sample_id,
            "outer_extents_mm": [170, 150, 150],
            "candidate_roots": [
                {
                    "name": "upper_interface",
                    "points_m": points.tolist(),
                    "removal_authorized": False,
                }
            ],
        }
        (directory / f"wp_{sample_id}_geometry.json").write_text(
            json.dumps(geometry), encoding="utf-8"
        )
        package = {"cad_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        (directory / f"wp_{sample_id}.json").write_text(
            json.dumps(package), encoding="utf-8"
        )


class SampleAcquisitionRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.cad = cls.root / "cads"
        cls.output_root = cls.root / "acquisition"
        cls.output = cls.output_root / "matrix"
        _inputs(cls.cad)
        with (
            patch.object(runner, "ACQUISITION_ROOT", cls.output_root),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cls.summary = runner.run_experiment(
                cls.output,
                cad_root=cls.cad,
                width=97,
                height=73,
                reference_count=3000,
            )
        cls.captures = json.loads(
            (cls.output / "captures.json").read_text(encoding="utf-8")
        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_dataset_denominators_and_fixed_calibration_are_persisted(self):
        counts = self.summary["counts"]
        self.assertEqual(counts["primary_total_frames"], 28)
        self.assertEqual(counts["unique_primary_conditions"], 18)
        self.assertEqual(counts["opposite_side_supplement_frames"], 18)
        self.assertEqual(counts["synthetic_thin_sheet_control_outputs"], 4)
        self.assertEqual(counts["all_saved_capture_outputs"], 50)
        self.assertEqual(counts["physical_samples_acquired"], 0)
        main = [
            row
            for row in self.captures
            if row["dataset"] in {"matrix", "extra_repeat"}
        ]
        self.assertEqual(len(main), 28)
        fixed = [
            row for row in main if row["condition_id"] == "s03_d450_oblique"
        ]
        self.assertEqual(len(fixed), 11)
        self.assertEqual(len({row["calibration"]["path"] for row in fixed}), 1)
        self.assertEqual(len({row["rng_seed"] for row in fixed}), 11)
        intrinsics = [
            json.loads((self.output / row["calibration"]["path"]).read_text())[
                "K"
            ]
            for row in main
        ]
        np.testing.assert_array_equal(
            intrinsics, np.repeat([intrinsics[0]], 28, axis=0)
        )

    def test_saved_point_clouds_have_only_finite_raw_depth_returns(self):
        for row in self.captures:
            with self.subTest(capture=row["capture_id"]):
                raw_path = self.output / row["raw_depth_cloud"]
                self.assertEqual(
                    hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                    row["raw_depth_cloud_sha256"],
                )
                with np.load(raw_path) as raw:
                    finite = np.isfinite(raw["depth_m"])
                    self.assertEqual(int(finite.sum()), row["valid_points"])
                    self.assertEqual(
                        len(raw["points_camera_m"]), row["valid_points"]
                    )
                    self.assertTrue(np.isfinite(raw["points_camera_m"]).all())
                    np.testing.assert_array_equal(
                        finite, raw["missing_reason"] == 0
                    )
                    self.assertTrue(np.isnan(raw["depth_m"][~finite]).all())

    def test_fusion_is_exactly_two_observed_clouds_and_a_coverage_union(self):
        condition = "s01_d450_oblique"
        first, second = [
            next(row for row in self.captures if row["capture_id"] == identity)
            for identity in (f"{condition}_a00", f"{condition}_opposite")
        ]
        with (
            np.load(self.output / first["raw_depth_cloud"]) as primary,
            np.load(self.output / second["raw_depth_cloud"]) as supplement,
            np.load(self.output / "fusion" / f"{condition}.npz") as fused,
        ):
            expected = np.vstack(
                [
                    primary["points_workpiece_m"],
                    supplement["points_workpiece_m"],
                ]
            )
            np.testing.assert_array_equal(fused["points_workpiece_m"], expected)
            mask_paths = [
                (self.output / row["raw_depth_cloud"]).with_name(
                    "evaluation_masks.npz"
                )
                for row in (first, second)
            ]
            with (
                np.load(mask_paths[0]) as first_mask,
                np.load(mask_paths[1]) as second_mask,
            ):
                union = (
                    first_mask["covered_reference_samples"]
                    | second_mask["covered_reference_samples"]
                )
                np.testing.assert_array_equal(
                    fused["covered_reference_samples"], union
                )
                np.testing.assert_array_equal(
                    fused["still_missing_reference_samples"], ~union
                )

    def test_repeat_waveforms_replay_from_saved_geometry_seed_and_calibration(
        self,
    ):
        row = next(
            row
            for row in self.captures
            if row["capture_id"] == "s03_d450_oblique_a04"
        )
        record = json.loads(
            (self.output / row["calibration"]["path"]).read_text()
        )
        transform = np.array(record["T_camera_workpiece_m"])
        with np.load(
            self.output / "evaluation/s03/s03_d450_oblique_render.npz"
        ) as truth:
            rendered = RenderedSurface(
                truth["ideal_depth_m"],
                truth["face_index"],
                truth["incidence_cosine"],
            )
            replay = observe_surface(
                rendered,
                transform,
                CameraCalibration(97, 73),
                NoiseModel(**row["noise_model"]),
                row["rng_seed"],
            )
        with np.load(self.output / row["raw_depth_cloud"]) as raw:
            np.testing.assert_array_equal(replay.depth_m, raw["depth_m"])
            np.testing.assert_array_equal(
                replay.points_camera_m, raw["points_camera_m"]
            )

    def test_thin_sheet_ablation_retains_identical_other_pixels_and_manifest(
        self,
    ):
        for view in ("primary", "opposite"):
            rows = [
                row
                for row in self.captures
                if row["dataset"] == "thin_sheet_control"
                and row["view"] == view
            ]
            complete, fragment = rows
            self.assertEqual(complete["rng_seed"], fragment["rng_seed"])
            self.assertEqual(complete["injected_mask_pixels"], 0)
            self.assertEqual(
                fragment["injected_mask_pixels"],
                fragment["missing_reason_counts"][
                    "injected_missing_segment_control"
                ],
            )
            self.assertGreater(
                complete["visible_sheet_pixels_before_dropout"], 0
            )
            self.assertGreater(
                fragment["missing_reason_counts"][
                    "injected_missing_segment_control"
                ],
                0,
            )
            with (
                np.load(self.output / complete["raw_depth_cloud"]) as full,
                np.load(self.output / fragment["raw_depth_cloud"]) as partial,
            ):
                removed = partial["missing_reason"] == 5
                self.assertTrue(np.isnan(partial["depth_m"][removed]).all())
                np.testing.assert_array_equal(
                    full["depth_m"][~removed], partial["depth_m"][~removed]
                )
            metadata = json.loads(
                (self.output / fragment["raw_depth_cloud"])
                .with_name("capture.json")
                .read_text()
            )
            self.assertEqual(metadata["coupling"], fragment["coupling"])
            self.assertFalse(
                metadata["synthetic_sheet_construction"]["real_defect_geometry"]
            )

    def test_existing_output_and_invalid_parameters_cannot_mutate_history(self):
        sentinel = self.output / "summary.json"
        before = sentinel.read_bytes()
        with patch.object(runner, "ACQUISITION_ROOT", self.output_root):
            with self.assertRaises(FileExistsError):
                runner.run_experiment(
                    self.output, cad_root=self.root / "missing"
                )
            for invalid in (-1, True, 1.2):
                with self.assertRaises(ValueError):
                    runner.run_experiment(
                        self.output_root / "invalid", seed=invalid
                    )
        self.assertEqual(sentinel.read_bytes(), before)
        self.assertFalse((self.output_root / "invalid").exists())

    def test_modified_nominal_mesh_hash_is_rejected_before_new_output(self):
        broken = self.root / "bad_cads"
        _inputs(broken)
        with (broken / "wp_s03_c0.stl").open("ab") as stream:
            stream.write(b"changed")
        output = self.output_root / "must_not_exist"
        with (
            patch.object(runner, "ACQUISITION_ROOT", self.output_root),
            self.assertRaisesRegex(ValueError, "hash mismatch"),
        ):
            runner.run_experiment(output, cad_root=broken)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
