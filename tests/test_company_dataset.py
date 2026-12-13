"""Behavior checks for paired geometry expansion and cross-draft extraction."""

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import trimesh

from daiyi_grinding import company_dataset as cd
from daiyi_grinding import company_raster
from daiyi_grinding import dataset_pipeline as dp
from daiyi_grinding.procedural_castings import materialize_procedural_castings
from daiyi_grinding.sample_castings import materialize_sample_castings
from daiyi_grinding.scaled_dataset import _worker_load_cad


class CrossDraftRegressionTests(unittest.TestCase):
    def test_feature_access_uses_normals_in_same_coordinate_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "box.stl"
            mesh = trimesh.creation.box(extents=[0.12, 0.15, 0.18])
            mesh.export(path)
            draft = (1.0, 0.0, 0.0)
            features = dp.extract_features(
                mesh, "box", path, dp.FeatureConfig(draft_direction=draft)
            )
            silhouette = [
                line
                for line in features.lines
                if line.source == "draft_silhouette"
                and line.kind == "parting_candidate"
            ]
            self.assertTrue(silhouette)
            for line in silhouette:
                expected = np.mean(np.abs(line.normals_m @ np.asarray(draft)))
                self.assertAlmostEqual(
                    line.metadata["mean_top_access"], expected
                )

    def test_worker_cache_does_not_reuse_other_draft_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = materialize_procedural_castings(tmp, ids=["p01"])[0]
            z = _worker_load_cad(
                record["package_path"], {"draft_direction": (0.0, 0.0, 1.0)}
            )
            x = _worker_load_cad(
                record["package_path"], {"draft_direction": (1.0, 0.0, 0.0)}
            )
            self.assertEqual(x[2].draft_direction, (1.0, 0.0, 0.0))
            self.assertEqual(z[2].draft_direction, (0.0, 0.0, 1.0))
            self.assertNotEqual(z[2].summary(), x[2].summary())


class CompanyRasterTests(unittest.TestCase):
    def test_obstructed_view_moves_outside_saved_geometry_with_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            library = company_raster.build_renderer(tmp)
            mesh = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
            scene = dp.assemble_scene(mesh, [])
            center = np.array([0.0, 0.0, 0.05])
            original = dp.look_at([0, 0, 0], center, 64, 48, 30)
            camera, evidence = cd.observable_camera(
                original, scene, mesh, center, library
            )
            self.assertTrue(evidence["changed"])
            self.assertEqual(evidence["original_surface_pixels"], [0, 0])
            self.assertGreaterEqual(min(evidence["surface_pixels_after"]), 2048)
            self.assertGreater(
                float(np.linalg.norm(camera.position_m - center)),
                evidence["cad_radius_m"],
            )

    def test_side_root_camera_orbits_stay_on_the_outward_hemisphere(self):
        normal = dp.unit(np.array([1.0, 0.0, 1.0]))
        roots = np.array([[0, -0.01, 0], [0, 0.01, 0]])
        defect = SimpleNamespace(
            roots_m=[roots],
            root_normals=[np.tile(normal, (2, 1))],
            root_tangents=[np.tile([0.0, -1.0, 0.0], (2, 1))],
            chart=SimpleNamespace(valid=np.ones(2, bool), base_m=roots),
        )
        for angle in range(0, 360, 30):
            cameras = cd.sample_case_cameras(
                defect, angle, np.random.default_rng(7), (64, 48)
            )
            for camera, _, _ in cameras.values():
                offset = dp.unit(camera.position_m - roots.mean(axis=0))
                self.assertGreater(float(offset @ normal), 0.3)

    def test_sloped_triangle_matches_ray_plane_depth_and_occludes_back_plane(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            library = company_raster.build_renderer(tmp)
            vertices = np.array(
                [[-0.12, -0.10, 0.5], [0.12, -0.10, 0.8], [0.0, 0.12, 0.5]]
            )
            mesh = trimesh.Trimesh(vertices, [[0, 2, 1]], process=False)
            camera = dp.CameraModel(
                64, 48, 100, 100, 31.5, 23.5, np.zeros(3), np.eye(3)
            )
            raster = company_raster.rasterize(mesh, camera, library)
            rows, columns = np.nonzero(raster["surface"])
            self.assertGreater(len(rows), 100)
            ray = np.column_stack(
                [
                    (columns - camera.cx) / camera.fx,
                    (rows - camera.cy) / camera.fy,
                    np.ones(len(rows)),
                ]
            )
            normal = mesh.face_normals[0]
            expected = (vertices[0] @ normal) / (ray @ normal)
            np.testing.assert_allclose(
                raster["depth_m"][rows, columns],
                expected,
                rtol=1e-12,
                atol=1e-12,
            )
            combined = trimesh.util.concatenate([mesh, mesh.copy()])
            combined.vertices[len(vertices) :] *= 2
            occluded = company_raster.rasterize(combined, camera, library)
            np.testing.assert_allclose(occluded["depth_m"], raster["depth_m"])
            self.assertTrue(
                (occluded["face_index"][raster["surface"]] == 0).all()
            )

    def test_camera_transform_names_agree_with_projection_and_inverse(self):
        camera = dp.look_at([0.2, 0.1, 0.5], [0, 0, 0], 64, 48, 40)
        record = cd.camera_record(camera)
        world_from_camera = np.asarray(record["T_workpiece_from_camera"])
        camera_from_world = np.asarray(record["T_camera_from_workpiece"])
        np.testing.assert_allclose(
            world_from_camera @ camera_from_world, np.eye(4), atol=1e-14
        )
        point = np.array([[0.03, 0.01, 0.02]])
        _, projected = camera.project(point)
        transformed = camera_from_world @ np.r_[point[0], 1]
        np.testing.assert_allclose(transformed[:3], projected[0])


class CompanyGeometryTests(unittest.TestCase):
    def test_curved_compact_shell_keeps_same_support_for_upper_and_lower(self):
        with tempfile.TemporaryDirectory() as tmp:
            records = materialize_sample_castings(tmp, variants_per_family=4)
            record = next(
                row for row in records if row["workpiece_id"] == "s01v004"
            )
            _, mesh, features, neighbours, index = _worker_load_cad(
                record["package_path"], {}
            )
            seed = 2027100004
            defects = dp.generate_defects(
                mesh,
                features,
                seed,
                kinds=cd.KINDS,
                neighbourhood=neighbours,
                surface_index=index,
            )
            defect = defects[2]
            chart = dp.build_local_chart(
                mesh,
                np.vstack(defect.roots_m),
                neighbourhood=neighbours,
                surface_index=index,
            )
            matrix, shift = cd.geometry_transform(mesh, seed)
            states = [
                cd.state_defect(defect, chart, matrix, shift, state)
                for state in cd.STATES[:3]
            ]
            volumes = [value.mesh.volume for value in states]
            self.assertGreater(volumes[0], volumes[1])
            self.assertGreater(volumes[1], volumes[2])
            self.assertGreater(volumes[2], 0)
            for value in states:
                self.assertTrue(value.mesh.is_watertight)
                self.assertEqual(
                    value.parameters["stock_support_policy"],
                    "shared_synthesis_chart",
                )

            dish = next(row for row in records if row["workpiece_id"] == "s02")
            _, dish_mesh, old_features, neighbours, index = _worker_load_cad(
                dish["package_path"], {}
            )
            old = dp.generate_defects(
                dish_mesh,
                old_features,
                2027110010,
                kinds=cd.KINDS,
                neighbourhood=neighbours,
                surface_index=index,
            )
            with self.assertRaisesRegex(ValueError, "lacks CAD support"):
                cd.validate_compact_support(old[2])
            _, _, all_surfaces, neighbours, index = _worker_load_cad(
                dish["package_path"], {"flat_surface_top_band_mm": None}
            )
            supported = dp.generate_defects(
                dish_mesh,
                all_surfaces,
                2027110010,
                kinds=cd.KINDS,
                neighbourhood=neighbours,
                surface_index=index,
                geometry_validator=cd.validate_compact_support,
            )
            matrix, shift = cd.geometry_transform(dish_mesh, 2027110010)
            for defect in supported[1:]:
                measurement = defect.geometry_validation[
                    "company_compact_support"
                ]
                self.assertEqual(measurement["folded_positive_cells"], 0)
                self.assertEqual(measurement["collapsed_positive_cells"], 0)
                volumes = [
                    cd.state_defect(
                        defect, None, matrix, shift, state
                    ).mesh.volume
                    for state in cd.STATES[:3]
                ]
                self.assertGreater(volumes[0], volumes[1])
                self.assertGreater(volumes[1], volumes[2])
                self.assertGreater(volumes[2], 0)

    def test_resume_rejects_empty_committed_manifest_without_starting_workers(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "dataset"
            cd.create_plan(output, case_scale=0.001)
            shard = output / "cases" / "interrupted"
            shard.mkdir(parents=True)
            (shard / "manifest.json").write_text("")
            with self.assertRaisesRegex(ValueError, "Invalid completed shard"):
                cd.generate(output, case_scale=0.001, workers=1, limit_cases=0)
            self.assertFalse((output / "partial").exists())
            self.assertEqual((shard / "manifest.json").read_bytes(), b"")

    def test_plan_includes_variant_packages_without_geometry_sidecars(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples = root / "sample_cads"
            samples.mkdir()
            mesh_path = samples / "box.stl"
            trimesh.creation.box(extents=[0.2, 0.2, 0.2]).export(mesh_path)
            (samples / "wp_s03v001.json").write_text(
                json.dumps(
                    {
                        "workpiece_id": "s03v001",
                        "mesh_path": str(mesh_path),
                        "units": "m",
                    }
                )
            )
            (samples / "wp_s03v001_geometry.json").write_text("{}")
            plan = cd.create_plan(
                root / "dataset", sample_cads=samples, case_scale=0.001
            )
            self.assertIn("s03v001", plan["sources"])
            self.assertNotIn("s03v001_geometry", plan["sources"])
            for case in plan["cases"]:
                if case["workpiece_id"].startswith("s03"):
                    self.assertEqual(case["split"], "test")
                    self.assertEqual(
                        plan["sources"][case["workpiece_id"]]["family_id"],
                        "s03",
                    )

    def test_same_mesh_states_preserve_roots_and_remove_stock_monotonically(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            record = materialize_procedural_castings(tmp, ids=["p01"])[0]
            _, mesh, features, neighbours, index = _worker_load_cad(
                record["package_path"], {}
            )
            defect = dp.generate_defects(
                mesh,
                features,
                2026120200,
                kinds=("burr",),
                neighbourhood=neighbours,
                surface_index=index,
            )[0]
            chart = dp.build_local_chart(
                mesh,
                np.vstack(defect.roots_m),
                neighbourhood=neighbours,
                surface_index=index,
            )
            matrix, shift = cd.geometry_transform(mesh, 2026120200)
            states = [
                cd.state_defect(defect, chart, matrix, shift, s)
                for s in cd.STATES[:3]
            ]
            for before, after in zip(states, states[1:]):
                np.testing.assert_array_equal(
                    before.mesh.faces, after.mesh.faces
                )
                for root_a, root_b in zip(before.roots_m, after.roots_m):
                    np.testing.assert_array_equal(root_a, root_b)
                self.assertGreater(before.mesh.volume, after.mesh.volume)
                self.assertTrue(
                    (
                        before.vertex_residual_mm
                        >= after.vertex_residual_mm - 1e-10
                    ).all()
                )

    def test_persisted_plan_pins_seed_split_parameters_and_unseen_families(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "dataset"
            plan = cd.create_plan(output, case_scale=0.001)
            again = cd.create_plan(output, case_scale=0.001)
            self.assertEqual(plan, again)
            seeds = [r["seed"] for r in plan["cases"]]
            self.assertEqual(len(seeds), len(set(seeds)))
            self.assertTrue(all(seed >= 2_000_000_000 for seed in seeds))
            for case in plan["cases"]:
                if case["workpiece_id"] in {"021", "s03"}:
                    self.assertEqual(case["split"], "test")
            with self.assertRaisesRegex(ValueError, "persisted plan"):
                cd.create_plan(output, case_scale=0.002)

    def test_rendered_masks_cloud_and_supervision_remain_paired(self):
        with tempfile.TemporaryDirectory() as tmp:
            library = company_raster.build_renderer(tmp)
            mesh = trimesh.creation.box(extents=[0.1, 0.1, 0.02])
            scene = dp.assemble_scene(mesh, [])
            camera = dp.look_at([0, 0, 0.15], [0, 0, 0], 64, 48, 40)
            profile = dp.SCALED_REGIME_PROFILES["nominal_clean"]
            sample = dataclasses.replace(
                profile.draw(np.random.default_rng(4)),
                registration_translation_mm=(0.3, 0.0, 0.0),
                base_dropout=0.25,
            )
            normal = company_raster.rasterize(mesh, camera, library)["depth_m"]
            arrays, _, cloud, metadata = cd._render(
                scene,
                camera,
                profile,
                sample,
                np.random.default_rng(4),
                library,
                normal,
                normal,
            )
            self.assertEqual(cloud["count"], int(arrays["surface"].sum()))
            self.assertEqual(metadata["positive_pixels"], 0)
            self.assertFalse(cloud["defect_mask"].any())
            self.assertGreater(int(arrays["dropout"].sum()), 100)
            self.assertEqual(
                metadata["dropout_mask_frame"],
                "ideal_camera_pixels_before_registration",
            )
            rc = cloud["source_pixels_rc"]
            np.testing.assert_array_equal(
                cloud["semantic"], arrays["semantic"][rc[:, 0], rc[:, 1]]
            )
            package = dp.WorkpiecePackageView(
                "box", "box", Path(tmp), "m", None, (), {}
            )
            trajectory = cd._trajectory([], 0, "normal", package)
            self.assertEqual(json.loads(json.dumps(trajectory))["paths"], [])


if __name__ == "__main__":
    unittest.main()
