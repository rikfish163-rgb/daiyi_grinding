"""Photo CAD research mappings, plant isolation and cell compatibility."""

import copy
import hashlib
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from daiyi_grinding.company_station_packages import prepare_package
from daiyi_grinding.company_station_process import (
    cad_surface_distance,
    generate_process_stock,
    nominal_chart,
    process_input,
    registered_targets,
    top_heights,
)
from daiyi_grinding.project import ROOT
from daiyi_grinding.sample_castings import materialize_sample_castings
from daiyi_grinding.workpiece_packages import (
    load_cell_package,
    load_workpiece_package,
)
from daiyi_grinding.workstation_defects import generate_cell_defects


class CompanyStationPackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.directory = Path(cls.temporary.name)
        cls.samples = cls.directory / "samples"
        materialize_sample_castings(cls.samples)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def package(self, name, sample_id="s01"):
        return prepare_package(
            sample_id, self.directory / name, sample_directory=self.samples
        )

    def test_numeric_research_mapping_preserves_source_and_production_defaults(
        self,
    ):
        originals = [
            ROOT / "config/workpieces/wp_097.json",
            ROOT / "config/workpieces/wp_021.json",
            ROOT / "config/workstation.json",
        ]
        hashes = [
            hashlib.sha256(path.read_bytes()).hexdigest() for path in originals
        ]
        package = self.package("numeric")
        self.assertEqual(package.workpiece_id, "901")
        self.assertEqual(package.coordinate_frame, "workpiece_901")
        self.assertEqual(package.mesh_path, self.samples / "wp_s01_c0.stl")
        np.testing.assert_allclose(
            package.bounds_m,
            [[-0.06, -0.06, 0], [0.06, 0.06, 0.069]],
            atol=1e-8,
            rtol=0,
        )
        mapping = package.declaration["research_mapping"]
        self.assertEqual(mapping["sample_id"], "s01")
        self.assertFalse(mapping["is_enterprise_part_number"])
        self.assertFalse(package.declaration["payload_assumption"]["measured"])
        with self.assertRaisesRegex(ValueError, "未登记"):
            load_workpiece_package(
                "s01", package_path=self.samples / "wp_s01.json"
            )
        self.assertEqual(
            hashes,
            [
                hashlib.sha256(path.read_bytes()).hexdigest()
                for path in originals
            ],
        )
        self.assertEqual(load_workpiece_package().workpiece_id, "097")

    def test_research_scene_and_collision_meshes_use_the_same_side_gripper(
        self,
    ):
        import trimesh

        package = self.package("gripper")
        root = ET.parse(package.source_scene).getroot()
        visible = root.findall(".//body[@name='grinding_gripper']/geom")
        files = package.declaration["research_gripper_collision_meshes"]
        self.assertEqual(len(files), 7)
        for index, path in enumerate(files):
            self.assertTrue(Path(path).is_file())
            asset = root.find(f"./asset/mesh[@name='research_grip_{index}']")
            self.assertEqual(Path(asset.get("file")), Path(path))
            self.assertTrue(
                any(geom.get("mesh") == asset.get("name") for geom in visible)
            )
        self.assertFalse(
            any(geom.get("mesh", "").startswith("grip_m") for geom in visible)
        )
        fixture = root.find(".//body[@name='base_fixture']")
        self.assertEqual(len(fixture.findall("geom")), 4)
        contact = package.declaration["research_tooling"][
            "contact_points_workpiece_m"
        ]
        mesh = trimesh.load_mesh(package.mesh_path, process=True)
        _, distances, _ = trimesh.proximity.closest_point_naive(mesh, contact)
        np.testing.assert_allclose(distances, [0, 0], atol=1e-8, rtol=0)
        self.assertLess(abs(contact[0][1]), 0.055)

    def test_tampered_source_cannot_be_silently_mapped_to_a_research_number(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            mesh = self.samples / "wp_s01_c0.stl"
            (path / mesh.name).write_bytes(mesh.read_bytes())
            row = json.loads((self.samples / "wp_s01.json").read_text())
            row["coordinate_frame"] = "workpiece_s03"
            (path / "wp_s01.json").write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "身份、米制坐标或内容摘要"):
                prepare_package("s01", path / "bad", sample_directory=path)
            self.assertFalse((path / "bad").exists())

    def test_research_staging_preserves_reachable_wrist_and_validates_input(
        self,
    ):
        package = self.package("staging")
        stage = np.eye(4)
        stage[:3, :3] = package.grasp_frames()[1]
        stage[:3, 3] = package.cell.config["planning"][
            "staging_position_world_m"
        ]
        wrist = stage @ np.linalg.inv(package.grasp_frames()[0])
        np.testing.assert_allclose(
            wrist[:3, 3], [-0.69, -0.34, 1.521], atol=1e-8, rtol=0
        )
        production = load_cell_package()
        self.assertNotIn(
            "staging_position_world_m", production.config["planning"]
        )
        with tempfile.TemporaryDirectory() as directory:
            for index, value in enumerate(([0, 0], [0, 0, float("nan")])):
                row = copy.deepcopy(production.config)
                row["planning"]["staging_position_world_m"] = value
                path = Path(directory) / f"cell_{index}.json"
                path.write_text(json.dumps(row))
                with self.assertRaisesRegex(
                    ValueError, "staging_position_world_m"
                ):
                    load_cell_package(path)

    def test_nominal_chart_is_independent_of_added_stock_and_preserves_holes(
        self,
    ):
        import trimesh

        package = self.package("stock")
        digest = hashlib.sha256(package.mesh_path.read_bytes()).hexdigest()
        chart = nominal_chart(package)
        original = copy.deepcopy(chart)
        plant = process_input(package, chart)
        generated = generate_process_stock(package.mesh_path, 20261202, plant)
        altered = {**plant, "peak_height_mm": 0.9}
        second = generate_process_stock(package.mesh_path, 20261202, altered)
        self.assertEqual(chart, original)
        self.assertEqual(nominal_chart(package), original)
        self.assertEqual(
            digest, hashlib.sha256(package.mesh_path.read_bytes()).hexdigest()
        )
        base = np.asarray(generated[0][1]["base_vertices"])
        np.testing.assert_allclose(base[:, 2], 0.069, atol=1e-8, rtol=0)
        self.assertGreater(
            second[0][0].vertices[:, 2].max(),
            generated[0][0].vertices[:, 2].max(),
        )
        mesh = trimesh.load_mesh(package.mesh_path, process=True)
        # The offset floor aperture stays an aperture; no interpolated infill.
        self.assertTrue(np.isnan(top_heights(mesh, [[0, -0.033]])[0]))
        self.assertEqual(
            [len(row["points"]) for row in registered_targets(chart)], [3, 2]
        )
        wrong = self.samples / "wp_s02_c0.stl"
        with self.assertRaisesRegex(ValueError, "CAD 身份"):
            generate_process_stock(wrong, 20261202, plant)

    def test_normal_needs_no_legacy_361mm_plane_and_dispatch_is_explicit(self):
        package = self.package("normal")
        for identity in ("097", "021"):
            original = load_workpiece_package(identity)
            self.assertEqual(
                generate_cell_defects(original.mesh_path, 3, "normal"), []
            )
        self.assertEqual(
            generate_cell_defects(package.mesh_path, 3, "normal"), []
        )
        chart = nominal_chart(package)
        generated = generate_cell_defects(
            package.mesh_path,
            3,
            "company_station_process",
            process_input(package, chart),
        )
        self.assertEqual(len(generated), 1)
        self.assertEqual(generated[0][1]["workpiece_id"], "901")

    def test_side_housing_uses_actual_x_face_and_lower_base_contacts(self):
        import trimesh

        package = self.package("side_housing", sample_id="s03")
        chart = nominal_chart(package)
        self.assertEqual(chart["paths"][0]["normal"], [1, 0, 0])
        points = np.asarray(chart["paths"][0]["nominal_xyz"])
        np.testing.assert_allclose(points[:, 0], 0.085, atol=1e-8, rtol=0)
        mesh = trimesh.load_mesh(package.mesh_path, process=True)
        _, distances, faces = trimesh.proximity.closest_point_naive(
            mesh, points
        )
        np.testing.assert_allclose(distances, 0, atol=1e-8, rtol=0)
        self.assertTrue(np.all(mesh.face_normals[faces, 0] > 0.999))
        stock = generate_process_stock(
            package.mesh_path, 20261202, process_input(package, chart)
        )[0]
        np.testing.assert_allclose(
            np.asarray(stock[1]["base_vertices"])[:, 0],
            0.085,
            atol=1e-8,
            rtol=0,
        )
        self.assertGreater(stock[0].vertices[:, 0].max(), 0.0853)
        self.assertNotIn("nominal_plane_z_m", stock[1])
        self.assertEqual(stock[1]["nominal_plane_normal_workpiece"], [1, 0, 0])
        np.testing.assert_allclose(
            package.grasp_frames()[1] @ [1, 0, 0], [0, 0, 1], atol=1e-10
        )
        self.assertTrue(package.declaration["research_fixture_on_turntable"])
        self.assertAlmostEqual(
            package.loading_position[2]
            + package.cell.config["turntable"]["disk_offset_m"],
            0.615,
        )
        tooling = package.declaration["research_tooling"]
        for path in package.declaration["research_gripper_collision_meshes"]:
            # The fork must extend distally, instead of through robot links.
            grip_mesh = trimesh.load_mesh(path, process=True)
            self.assertGreaterEqual(grip_mesh.bounds[0, 2], -0.011)
        contacts = np.asarray(tooling["contact_points_workpiece_m"])
        np.testing.assert_allclose(contacts[:, 1], [-0.075, 0.075], atol=1e-8)
        np.testing.assert_allclose(contacts[:, 2], 0.0105, atol=1e-10)
        distances, normals = cad_surface_distance(mesh, contacts)
        np.testing.assert_allclose(distances, 0, atol=1e-8, rtol=0)
        np.testing.assert_allclose(normals, [[0, -1, 0], [0, 1, 0]], atol=1e-8)
        _, distances, _ = trimesh.proximity.closest_point_naive(
            mesh, tooling["fixture_support_points_workpiece_m"]
        )
        np.testing.assert_allclose(distances, 0, atol=1e-8, rtol=0)

    def test_external_cad_manifest_and_scene_retain_matching_collision_sources(
        self,
    ):
        from daiyi_grinding.cad021_validation import mujoco_lock
        from daiyi_grinding.company_station import audit_grasp_pairing
        from daiyi_grinding.workstation_model import Workstation
        from tests.test_workstation_session import inherited_mujoco_lock

        package = self.package("model")
        with nullcontext() if inherited_mujoco_lock() else mujoco_lock():
            sim = Workstation(
                self.directory / "compiled",
                case="normal",
                workpiece_package=package,
            )
            try:
                manifest = json.loads(
                    (
                        sim.output / "collision_workpiece_901_v3/manifest.json"
                    ).read_text()
                )
                self.assertEqual(Path(manifest["source"]), package.mesh_path)
                self.assertEqual(
                    manifest["source_sha256"],
                    hashlib.sha256(package.mesh_path.read_bytes()).hexdigest(),
                )
                self.assertGreater(len(manifest["pieces"]), 0)
                source = ET.parse(sim.scene_file).getroot()
                for index, path in enumerate(
                    package.declaration["research_gripper_collision_meshes"]
                ):
                    self.assertEqual(
                        source.find(
                            f"./asset/mesh[@name='gripper_proxy_{index}']"
                        ).get("file"),
                        path,
                    )
                    self.assertEqual(
                        sim.model.geom(f"gripper_proxy_{index}").bodyid,
                        sim.gripper,
                    )
                self.assertEqual(sim.workpiece_id, "901")
                pairing = audit_grasp_pairing(sim)
                self.assertTrue(pairing["paired_jaws"])
                self.assertTrue(pairing["nonjaw_clear"])
                self.assertTrue(pairing["integrated_state_unchanged"])
            finally:
                sim.close()

    def test_production_scene_keeps_supplied_gripper_collision_geometry(self):
        from daiyi_grinding.workstation_model import (
            ASSETS,
            build_scene,
            prepare_collision_assets,
        )

        source = prepare_collision_assets()["gripper"]
        scene, stock = build_scene(
            self.directory / "legacy_scene", case="normal"
        )
        root = ET.parse(scene).getroot()
        self.assertEqual(stock, [])
        self.assertIsNotNone(root.find(".//body[@name='workpiece_097']"))
        for index, path in enumerate(source):
            asset = root.find(f"./asset/mesh[@name='gripper_proxy_{index}']")
            self.assertEqual(Path(asset.get("file")), ASSETS / path)
        self.assertEqual(
            len(root.findall("./asset/mesh[@name='research_grip_0']")), 0
        )


if __name__ == "__main__":
    unittest.main()
