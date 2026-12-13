"""Observable geometry and dataset contracts for photo-informed sample CADs."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from daiyi_grinding import dataset_pipeline as dp
from daiyi_grinding.sample_castings import (
    SAMPLE_SPECS,
    materialize_sample_castings,
)
from daiyi_grinding.scaled_dataset import _worker_load_cad


def _ray_hits(mesh, origin, direction):
    """Intersect a test ray directly, without an optional spatial dependency."""
    triangles = mesh.triangles
    origin = np.asarray(origin)
    direction = np.asarray(direction)
    e1, e2 = (
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    cross = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, cross)
    valid = np.abs(det) > 1e-14
    inverse = np.zeros_like(det)
    inverse[valid] = 1 / det[valid]
    offset = origin - triangles[:, 0]
    u = np.einsum("ij,ij->i", offset, cross) * inverse
    q = np.cross(offset, e1)
    v = (q @ direction) * inverse
    t = np.einsum("ij,ij->i", e2, q) * inverse
    hits = t[
        valid & (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8) & (t > 0)
    ]
    return np.unique(np.round(hits, 7))


class SampleCastingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.records = materialize_sample_castings(cls.temporary.name)
        cls.meshes = {
            row["workpiece_id"]: dp.load_mesh(row["mesh_path"])
            for row in cls.records
        }

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_exported_stls_are_single_closed_metric_solids(self):
        for key, mesh in self.meshes.items():
            with self.subTest(workpiece=key):
                self.assertTrue(mesh.is_watertight)
                self.assertTrue(mesh.is_winding_consistent)
                self.assertGreater(mesh.volume, 0)
                self.assertEqual(len(mesh.split(only_watertight=False)), 1)
                np.testing.assert_allclose(
                    mesh.extents * 1000,
                    SAMPLE_SPECS[key]["extents_mm"],
                    atol=1e-4,
                )
                np.testing.assert_allclose(
                    mesh.bounds.mean(axis=0)[:2], 0, atol=1e-8
                )
                self.assertAlmostEqual(mesh.bounds[0, 2], 0, places=8)

    def test_cup_has_recessed_floor_and_offset_aperture(self):
        mesh = self.meshes["s01"]
        hits = _ray_hits(mesh, [0.0003, 0.0007, 0.2], [0, 0, -1])
        self.assertEqual(len(hits), 2)
        self.assertAlmostEqual(0.2 - hits[0], 0.006, places=6)
        self.assertEqual(
            len(_ray_hits(mesh, [0.0003, -0.033, 0.2], [0, 0, -1])), 0
        )

    def test_square_dish_preserves_center_through_bore_and_rim(self):
        mesh = self.meshes["s02"]
        self.assertEqual(
            len(_ray_hits(mesh, [0.0003, 0.0007, 0.2], [0, 0, -1])), 0
        )
        self.assertEqual(
            len(_ray_hits(mesh, [0.069, 0.0007, 0.2], [0, 0, -1])), 2
        )

    def test_side_housing_has_connected_side_ports_of_different_sizes(self):
        mesh = self.meshes["s03"]
        # The primitive centre is x=-18 mm; envelope fitting moves it slightly.
        self.assertEqual(
            len(_ray_hits(mesh, [-0.019, 0.3, 0.09], [0, -1, 0])), 0
        )
        hits = _ray_hits(mesh, [-0.019, 0.3, 0.12], [0, -1, 0])
        self.assertGreater(len(hits), 0)
        first_hit_y = 0.3 - hits[0]
        self.assertLess(
            first_hit_y, 0
        )  # Large +Y mouth passes this ray; small -Y mouth does not.

    def test_packages_load_in_scaled_dataset_and_mark_unmeasured_roots(self):
        for record in self.records:
            with self.subTest(workpiece=record["workpiece_id"]):
                package, _, features, _, _ = _worker_load_cad(
                    record["package_path"], {}
                )
                self.assertEqual(package.units, "m")
                self.assertGreater(len(features.lines), 0)
                row = json.loads(Path(record["package_path"]).read_text())
                self.assertFalse(row["real_grasp_calibrated"])
                self.assertFalse(row["physical_changeover_validated"])
                self.assertEqual(
                    dp.sha256_file(package.mesh_path), row["cad_sha256"]
                )
                for root in row["geometry_notes"]["candidate_roots"]:
                    self.assertFalse(root["removal_authorized"])
                    self.assertEqual(np.asarray(root["points_m"]).shape[1], 3)

    def test_packages_are_portable_and_existing_changes_are_preserved(self):
        with tempfile.TemporaryDirectory() as other:
            destination = Path(other) / "copy"
            shutil.copytree(self.temporary.name, destination)
            package = dp.load_workpiece_package(destination / "wp_s01.json")
            self.assertEqual(package.mesh_path.parent, destination)
        with tempfile.TemporaryDirectory() as other:
            path = Path(other) / "wp_s01_c0.stl"
            path.write_bytes(b"existing artifact")
            with self.assertRaises(FileExistsError):
                materialize_sample_castings(other)
            self.assertEqual(path.read_bytes(), b"existing artifact")

    def test_variants_keep_source_family_and_have_different_geometry(self):
        with tempfile.TemporaryDirectory() as other:
            records = materialize_sample_castings(other, variants_per_family=1)
            self.assertEqual(len(records), 6)
            for nominal, variant in zip(
                records[::2], records[1::2], strict=True
            ):
                self.assertEqual(
                    nominal["source_family_id"], variant["source_family_id"]
                )
                self.assertNotEqual(
                    nominal["workpiece_id"], variant["workpiece_id"]
                )
                self.assertNotEqual(
                    dp.sha256_file(nominal["mesh_path"]),
                    dp.sha256_file(variant["mesh_path"]),
                )
                self.assertEqual(
                    dp.workpiece_id_from_path(variant["mesh_path"]),
                    variant["workpiece_id"],
                )


if __name__ == "__main__":
    unittest.main()
