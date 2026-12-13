"""Measured camera fusion and root gaps are observable public scan contracts."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from daiyi_grinding.taught_scan import (
    CapturedView,
    FusedCloud,
    fuse_views,
    split_supported_root,
)


def fixed_view(*, offset=0.0, actual_q=0.0, requested_q=0.0):
    camera = np.eye(4)
    camera[0, 3] = offset
    return CapturedView(
        "measured",
        np.zeros((3, 5, 3), np.uint8),
        np.ones((3, 5)),
        np.ones((3, 5)),
        np.ones((3, 5), bool),
        np.array([[1000, 0, 2], [0, 1000, 1], [0, 0, 1]], float),
        camera,
        camera,
        np.full(6, actual_q),
        np.full(6, requested_q),
        1.0,
    )


def raw_cloud(points):
    points = np.asarray(points, float)
    return FusedCloud(
        points,
        np.zeros(len(points), np.int32),
        np.zeros((len(points), 2), np.int32),
        points.copy(),
        np.arange(len(points)),
        np.ones(len(points), int),
    )


class MeasuredFusionTests(unittest.TestCase):
    def test_measured_camera_pose_controls_fusion_despite_taught_joint_error(
        self,
    ):
        first = fixed_view(offset=0.01, actual_q=0.15, requested_q=0.2)
        cloud = fuse_views([first])
        np.testing.assert_allclose(cloud.points[7], [0.01, 0, 1])
        changed_request = replace(first, requested_q=np.full(6, 1.0))
        np.testing.assert_array_equal(
            fuse_views([changed_request]).points, cloud.points
        )

    def test_missing_return_is_not_filled_or_added_to_raw_support(self):
        view = fixed_view()
        depth = view.depth.copy()
        depth[1, 2] = np.nan
        cloud = fuse_views([replace(view, depth=depth)])
        self.assertEqual(len(cloud.points), 14)
        self.assertFalse(np.any(np.all(cloud.pixels == [1, 2], axis=1)))

    def test_voxel_grid_changes_display_but_retains_original_witnesses(self):
        view = fixed_view()
        first = fuse_views([view], voxel_size_m=0.002)
        shifted = fuse_views(
            [view], voxel_size_m=0.002, voxel_origin_m=[0.00025] * 3
        )
        np.testing.assert_array_equal(first.points, shifted.points)
        np.testing.assert_array_equal(first.pixels, shifted.pixels)
        self.assertEqual(int(first.voxel_counts.sum()), len(first.points))

    def test_nonrigid_pose_is_rejected_at_the_sensor_boundary(self):
        bad = np.eye(4)
        bad[0, 0] = 1000
        with self.assertRaisesRegex(ValueError, "刚体"):
            replace(fixed_view(), T_workpiece_camera=bad)


class RawRootSupportTests(unittest.TestCase):
    def test_local_missing_root_splits_even_when_same_section_is_visible(self):
        x = np.arange(0, 0.01001, 0.0001)
        root = np.column_stack([x, np.zeros(len(x)), np.zeros(len(x))])
        gap = np.abs(x - 0.005) < 0.0005
        flanks = root.copy()
        flanks[:, 1] = 0.002
        cloud = raw_cloud(np.r_[root[~gap], flanks])
        segments, report = split_supported_root(
            [[0, 0, 0], [0.01, 0, 0]], cloud
        )
        self.assertEqual(len(segments), 2)
        self.assertGreater(report["unsupported_samples"], 0)
        self.assertTrue(
            all(not (part[0, 0] < 0.005 < part[-1, 0]) for part in segments)
        )
        self.assertFalse(report["voxel_centroids_used_for_support"])

    def test_complete_input_keeps_one_continuous_root(self):
        x = np.arange(0, 0.01001, 0.0001)
        points = np.column_stack([x, np.zeros(len(x)), np.zeros(len(x))])
        segments, report = split_supported_root(
            [[0, 0, 0], [0.01, 0, 0]], raw_cloud(points)
        )
        self.assertEqual(len(segments), 1)
        self.assertEqual(report["unsupported_samples"], 0)
        np.testing.assert_allclose(
            segments[0][[0, -1]], [[0, 0, 0], [0.01, 0, 0]]
        )

    def test_coarse_path_endpoints_cannot_bridge_unobserved_interior(self):
        cloud = raw_cloud([[0, 0, 0], [0.01, 0, 0]])
        segments, report = split_supported_root(
            [[0, 0, 0], [0.01, 0, 0]], cloud
        )
        self.assertGreater(report["unsupported_samples"], 30)
        self.assertTrue(all(np.ptp(part[:, 0]) < 0.001 for part in segments))


def ridge_view():
    height, width = 96, 240
    reference = np.ones((height, width), np.float32)
    depth = reference.copy()
    depth[45:50, 20:210] -= 0.0006
    camera = np.eye(4)
    camera[2, 3] = -0.64
    return CapturedView(
        "local_ridge",
        np.zeros((height, width, 3), np.uint8),
        depth,
        reference,
        np.ones((height, width), bool),
        np.array([[5000, 0, 119.5], [0, 5000, 47.5], [0, 0, 1]], float),
        camera,
        camera,
        np.zeros(6),
        np.zeros(6),
        1,
    )


class GeometricHandoffTests(unittest.TestCase):
    def test_normal_cad_view_has_no_machining_candidate_or_path(self):
        from daiyi_grinding.taught_scan.inspection import analyze_views

        view = ridge_view()
        normal = replace(view, depth=view.reference_depth.copy())
        with TemporaryDirectory() as directory:
            result = analyze_views([normal], Path(directory) / "normal")
        self.assertEqual(result["detections"], [])
        self.assertEqual(result["paths"], [])
        self.assertFalse(result["perception"]["truth_used_for_inference"])

    def test_local_occlusion_cannot_bridge_the_measured_root_handoff(self):
        from daiyi_grinding.taught_scan.inspection import (
            analyze_views,
            make_input_variants,
        )

        with TemporaryDirectory() as directory:
            output = Path(directory)
            complete = analyze_views([ridge_view()], output / "complete")
            self.assertTrue(complete["paths"])
            candidate = max(
                complete["paths"],
                key=lambda path: len(path["nominal_xyz"]),
            )["nominal_xyz"]
            variants, removal = make_input_variants([ridge_view()], candidate)
            self.assertGreater(
                removal["views"][0]["removed_local_root_points"], 0
            )
            occluded = analyze_views(variants["occluded"], output / "occluded")
            self.assertTrue(occluded["paths"])
            center = np.asarray(removal["center_workpiece_m"])
            tangent = np.asarray(removal["tangent"])
            for path in occluded["paths"]:
                coordinate = (
                    np.asarray(path["nominal_xyz"]) - center
                ) @ tangent
                self.assertFalse(
                    coordinate.min() < 0 < coordinate.max(),
                    "root handoff crossed the missing raw support",
                )
            self.assertGreater(
                occluded["perception"]["unsupported_root_samples"], 0
            )

    def test_manual_roi_on_normal_surface_does_not_select_the_other_ridge(self):
        from daiyi_grinding.taught_scan.inspection import analyze_views

        with TemporaryDirectory() as directory:
            result = analyze_views(
                [ridge_view()],
                Path(directory) / "manual",
                roi=[[5, 5], [230, 5], [230, 20], [5, 20]],
            )
        self.assertEqual(result["paths"], [])


class OperatorDemoTests(unittest.TestCase):
    def test_empty_observation_stays_reviewable_without_forged_execution(self):
        from daiyi_grinding.taught_scan.__main__ import _session_demo
        from daiyi_grinding.workstation_session import WorkstationSession

        session = Mock(spec=WorkstationSession)
        status = {
            "stage": "DETECTED",
            "regions": [],
            "segments": [],
            "executed_segments": [],
            "motion_gate_passed": None,
        }
        session.status.return_value = status
        arguments = SimpleNamespace(mujoco_lock_held=False, wait_for_lock=False)
        with TemporaryDirectory() as directory:
            output = Path(directory)
            with patch(
                "daiyi_grinding.taught_scan.session.create_taught_session",
                return_value=session,
            ):
                result = _session_demo(output, output, arguments)
            report = json.loads(
                (output / "operator_demo.json").read_text(encoding="utf-8")
            )
        self.assertEqual(result, status)
        self.assertFalse(report["executed"])
        session.approve_regions.assert_not_called()


class EditedPlanningSupportTests(unittest.TestCase):
    def test_manual_edit_cannot_send_an_unobserved_interior_to_the_planner(
        self,
    ):
        from daiyi_grinding.taught_scan.session import TaughtScanBackend

        backend = TaughtScanBackend.__new__(TaughtScanBackend)
        backend._current_cloud = lambda: raw_cloud([[0, 0, 0], [0.01, 0, 0]])
        path = {"nominal_xyz": [[0, 0, 0], [0.01, 0, 0]]}
        with patch(
            "daiyi_grinding.workstation_session._MujocoBackend.plan"
        ) as planner:
            commands, admitted, report = backend.plan(path)
        self.assertFalse(report["passed"])
        self.assertEqual(commands, [])
        self.assertEqual(admitted, [])
        self.assertGreater(report["root_support"]["unsupported_samples"], 30)
        planner.assert_not_called()

    def test_supported_operator_path_retains_witnesses_in_planning_receipt(
        self,
    ):
        from daiyi_grinding.taught_scan.session import TaughtScanBackend

        x = np.arange(0, 0.01001, 0.0001)
        backend = TaughtScanBackend.__new__(TaughtScanBackend)
        backend._current_cloud = lambda: raw_cloud(
            np.column_stack([x, np.zeros(len(x)), np.zeros(len(x))])
        )
        path = {"nominal_xyz": [[0, 0, 0], [0.01, 0, 0]]}
        with patch(
            "daiyi_grinding.workstation_session._MujocoBackend.plan",
            return_value=([{"t": 1}], [path], {"passed": True}),
        ):
            commands, admitted, report = backend.plan(path)
        self.assertTrue(commands)
        self.assertEqual(admitted, [path])
        self.assertTrue(report["passed"])
        self.assertEqual(report["root_support"]["unsupported_samples"], 0)
        self.assertTrue(
            all(
                witness >= 0
                for witness in report["root_support"]["raw_witness_indices"]
            )
        )


class FullReinspectionStateTests(unittest.TestCase):
    def test_missing_machined_checkpoint_never_initializes_a_new_workpiece(
        self,
    ):
        from daiyi_grinding.taught_scan.full_reinspection import run

        with TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            source.mkdir()
            (source / "session_state.json").write_text(
                json.dumps(
                    {
                        "stage": "DONE",
                        "safe_retracted": True,
                        "motion_gate_passed": True,
                        "config": {"mode": "removal"},
                        "executed_segments": [1],
                        "material_checkpoint": "missing.npz",
                    }
                ),
                encoding="utf-8",
            )
            with patch(
                "daiyi_grinding.taught_scan.full_reinspection.TaughtScanBackend"
            ) as backend:
                with self.assertRaisesRegex(FileNotFoundError, "磨后"):
                    run(source, Path(directory) / "whole")
            backend.assert_not_called()

    def test_limited_done_with_checkpoint_is_valid_source_without_relabeling(
        self,
    ):
        from daiyi_grinding.taught_scan.full_reinspection import (
            completed_source,
        )

        with TemporaryDirectory() as directory:
            source = Path(directory)
            state_path = source / "session_state.json"
            state_path.write_text(
                json.dumps(
                    {
                        "stage": "DONE",
                        "safe_retracted": True,
                        "motion_gate_passed": True,
                        "config": {"mode": "removal"},
                        "executed_segments": [1, 2],
                        "material_checkpoint": "machined.npz",
                        "observational_release": False,
                        "stop_reason": "reinspection_requires_review",
                    }
                ),
                encoding="utf-8",
            )
            (source / "machined.npz").write_bytes(b"durable stock")
            (source / "taught_scan_input.json").write_text(
                json.dumps({"acquisition": "recorded_capture"}),
                encoding="utf-8",
            )
            original = state_path.read_bytes()
            _, state, checkpoint, _ = completed_source(source)
            self.assertEqual(checkpoint, source / "machined.npz")
            self.assertFalse(state["observational_release"])
            self.assertEqual(state_path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
