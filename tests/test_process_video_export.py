"""Temporal and stock identity invariants of the standalone replay exporter."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).parents[1] / "scripts/export_process_video.py"
SPEC = importlib.util.spec_from_file_location("process_video_export", SCRIPT)
exporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(exporter)


def recorded_scene(tmp_path):
    """Use one mutable local mesh with explicit body and geom transforms."""
    vertices = np.array([[0, 0, 0.003], [1, 0, 0.003], [0, 1, 0.003]], "<f4")
    faces = np.array([[0, 1, 2]], "<u4")
    binary = tmp_path / "model.bin"
    binary.write_bytes(vertices.tobytes() + faces.tobytes())
    manifest = {
        "binary": binary.name,
        "binary_sha256": exporter.sha256(binary),
        "workpiece_body": 1,
        "gripper_body": 2,
        "geometries": [
            {
                "id": 7,
                "vertex_offset": 0,
                "vertex_count": 3,
                "index_offset": vertices.nbytes,
                "index_count": 3,
            }
        ],
        "meshes": [
            {
                "geometry": 7,
                "body": 1,
                "position": [0.1, 0.2, 0.3],
                "quaternion": [1, 0, 0, 0],
                "component": "defects",
                "color": [0.4, 0.5, 0.6, 1],
            }
        ],
    }
    path = tmp_path / "model.json"
    path.write_text(json.dumps(manifest))
    cut = vertices.astype(float)
    cut[:, 2] = 0.000123456
    replay = {
        "schema_version": 2,
        "frames": [],
        "mesh_states": [[], [{"id": 7, "positions": cut.tolist()}]],
    }
    return exporter.RecordedScene(path, replay), vertices, cut


class ProcessVideoTests(unittest.TestCase):
    def test_sampling_never_uses_future_pose_or_stock(self):
        frames = [
            {"simulation_time_s": stamp} for stamp in [0.002, 0.102, 2.002]
        ]
        targets, indices = exporter.sample_records(frames, 0.4)
        self.assertEqual(indices.tolist(), [0, 1, 1, 1, 1, 2])
        self.assertEqual(targets[-1], 2.002)
        self.assertTrue(
            all(
                frames[i]["simulation_time_s"] <= t
                for t, i in zip(targets, indices)
            )
        )

    def test_sampling_rejects_invalid_recorded_times(self):
        for times in [[0.1, 0.0], [0.0, float("nan")], []]:
            with (
                self.subTest(times=times),
                self.assertRaisesRegex(ValueError, "finite and ordered"),
            ):
                exporter.sample_records(
                    [{"simulation_time_s": t} for t in times], 0.4
                )

    def test_backward_seek_restores_before_stock_without_future_material(self):
        with tempfile.TemporaryDirectory() as temporary:
            scene, initial, cut = recorded_scene(Path(temporary))
            scene.restore_stock(1)
            np.testing.assert_array_equal(scene.local[7], cut)
            scene.restore_stock(0)
            np.testing.assert_array_equal(scene.local[7], initial)

    def test_topology_mismatch_is_not_silently_skipped(self):
        with tempfile.TemporaryDirectory() as temporary:
            scene, _, _ = recorded_scene(Path(temporary))
            scene.replay["mesh_states"][1][0]["positions"] = [[0, 0, 0]]
            with self.assertRaisesRegex(ValueError, "Stock topology mismatch"):
                scene.restore_stock(1)

    def test_actual_workpiece_transform_wins_over_rounded_body_pose(self):
        with tempfile.TemporaryDirectory() as temporary:
            scene, initial, _ = recorded_scene(Path(temporary))
            transform = np.eye(4)
            transform[:3, 3] = [0.1234567890123, 2.0, 3.0]
            frame = {
                "mesh_revision": 0,
                "bodies": [[0, 0, 0, 1, 0, 0, 0], [9, 9, 9, 1, 0, 0, 0]],
                "workpiece_transform": transform.tolist(),
                "joint_angles_deg": [42] * 6,
            }
            scene.restore(frame)
            np.testing.assert_array_equal(
                scene.vertices, initial + [0.1, 0.2, 0.3] + transform[:3, 3]
            )
            np.testing.assert_array_equal(scene.colors, [[0.4, 0.5, 0.6]])

    def test_execution_round_comes_from_saved_interval(self):
        executions = [
            {"start_s": 13, "end_s": 120},
            {"start_s": 140, "end_s": 300},
        ]
        for stamp, expected in [
            (2, "初始扫描"),
            (120, "加工轮次 1"),
            (125, "第 1 轮后扫描"),
            (145, "加工轮次 2"),
        ]:
            with self.subTest(stamp=stamp):
                self.assertEqual(
                    exporter.stage_label(
                        {"simulation_time_s": stamp}, executions
                    ),
                    expected,
                )


if __name__ == "__main__":
    unittest.main()
