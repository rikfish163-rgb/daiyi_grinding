"""CAD correspondences must expose coordinate, scale and observation errors."""

import copy
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from daiyi_grinding.layout_alignment import (
    LANDMARK_SCHEMA,
    apply_transform,
    check_alignment,
    fit_landmarks,
    motion_excitation,
    rigid_matrix,
)


def landmark_case():
    """Use independent check locations and a nontrivial metric pose."""
    points = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [0.2, 0.3, 0.4],
            [0.8, 0.1, 0.5],
            [0.3, 0.7, 0.9],
        ]
    )
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler(
        "xyz", [15, -12, 37], degrees=True
    ).as_matrix()
    matrix[:3, 3] = [0.3, -0.7, 0.05]
    observed = apply_transform(points, matrix)
    return {
        "schema": LANDMARK_SCHEMA,
        "cad_sha256": "fixture-cad",
        "source_frame": "fixture",
        "target_frame": "synthetic_site",
        "source_units": "mm",
        "target_units": "m",
        "observation_kind": "synthetic_control",
        "landmarks": [
            {
                "id": f"point_{index}",
                "split": "fit" if index < 4 else "check",
                "cad_point": (point * 1000).tolist(),
                "observed_point": observed[index].tolist(),
            }
            for index, point in enumerate(points)
        ],
    }, matrix


class LayoutAlignmentTests(unittest.TestCase):
    def test_shared_cad_vertices_fit_without_hiding_unmatched_geometry(self):
        from daiyi_grinding.layout_alignment_experiment import (
            _cad_source_registration,
        )

        source = np.random.default_rng(3).uniform(
            [-100, -80, -50], [100, 80, 50], size=(80, 3)
        )
        pose = np.eye(4)
        pose[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        pose[:3, 3] = [0.59, 0.014, -0.76]
        target = apply_transform(source * 0.001, pose) * 1000
        source_with_extra = np.vstack([source, [0, 0, 0]])
        actual, report = _cad_source_registration(source_with_extra, target)
        np.testing.assert_allclose(actual, pose, atol=1e-8)
        self.assertLess(report["matched_check"]["max_mm"], 0.00001)
        self.assertEqual(report["source_vertex_count"], 81)
        self.assertEqual(report["source_matching_vertices"], 80)
        self.assertGreater(report["source_to_target_vertex_max_mm"], 1)
        self.assertFalse(report["enterprise_measured"])

    def test_symmetric_cad_dimensions_cannot_observe_axis_orientation(self):
        import itertools

        from daiyi_grinding.layout_alignment_experiment import (
            _cad_source_registration,
        )

        cube = np.array(list(itertools.product((-100, 100), repeat=3)))
        with self.assertRaisesRegex(ValueError, "axis_orientation_ambiguous"):
            _cad_source_registration(cube, cube)

    def test_step_units_allow_whitespace_but_reject_wrong_length_units(self):
        from daiyi_grinding.layout_alignment_experiment import (
            _step_unit_evidence,
        )

        for declaration in (
            "LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.)",
            "LENGTH_UNIT ( ) NAMED_UNIT ( * ) SI_UNIT ( .MILLI., .METRE. )",
        ):
            with self.subTest(declaration=declaration):
                with tempfile.TemporaryDirectory() as directory:
                    source = Path(directory) / "robot.step"
                    source.write_text(f"#30 =({declaration});")
                    self.assertEqual(
                        _step_unit_evidence(source)["length_si_units"],
                        [".MILLI.,.METRE."],
                    )
                    source.write_text(declaration.replace(".MILLI.", "$"))
                    with self.assertRaisesRegex(
                        ValueError, "step_length_unit_not_mm"
                    ):
                        _step_unit_evidence(source)

    def test_explicit_units_and_independent_points_recover_pose(self):
        case, expected = landmark_case()
        result = check_alignment(case, "fixture-cad")
        np.testing.assert_allclose(
            result["T_target_source_m"], expected, atol=1e-12
        )
        self.assertTrue(result["alignment_passed"])
        self.assertFalse(result["enterprise_measured"])
        self.assertEqual(result["independent_check"]["point_count"], 3)

    def test_inverse_direction_is_rigid_but_fails_independent_checks(self):
        case, expected = landmark_case()
        result = check_alignment(
            case, "fixture-cad", candidate_transform=np.linalg.inv(expected)
        )
        self.assertFalse(result["alignment_passed"])
        self.assertGreater(result["independent_check"]["max_mm"], 100)

    def test_good_fit_does_not_hide_moved_check_component(self):
        case, _ = landmark_case()
        for row in case["landmarks"][4:]:
            row["observed_point"][0] += 0.008
        result = check_alignment(case, "fixture-cad")
        self.assertLess(result["fit"]["max_mm"], 1e-8)
        self.assertAlmostEqual(result["independent_check"]["max_mm"], 8)
        self.assertFalse(result["alignment_passed"])

    def test_millimetres_misdeclared_as_metres_fail_before_fit(self):
        case, _ = landmark_case()
        case["source_units"] = "m"
        with self.assertRaisesRegex(ValueError, "distance_scale_mismatch"):
            check_alignment(case, "fixture-cad")

    def test_pending_measurements_never_use_cad_as_observation(self):
        case, _ = landmark_case()
        case["observation_kind"] = "pending_site_measurement"
        for row in case["landmarks"]:
            row["observed_point"] = None
        with self.assertRaisesRegex(ValueError, "site_measurements_pending"):
            check_alignment(case, "fixture-cad")

    def test_fit_check_coordinate_overlap_is_not_independent(self):
        case, _ = landmark_case()
        case["landmarks"][4]["cad_point"] = case["landmarks"][0]["cad_point"]
        with self.assertRaisesRegex(ValueError, "landmarks_overlap"):
            check_alignment(case, "fixture-cad")

    def test_missing_units_and_wrong_cad_identity_are_rejected(self):
        case, _ = landmark_case()
        for change, reason in (
            ({"source_units": None}, "length_units"),
            ({"cad_sha256": "other-cad"}, "cad_identity"),
            ({"target_frame": "fixture"}, "frames_must_differ"),
        ):
            with self.subTest(change=change):
                changed = {**copy.deepcopy(case), **change}
                with self.assertRaisesRegex(ValueError, reason):
                    check_alignment(changed, "fixture-cad")

    def test_collinear_rows_leave_rotation_unobserved(self):
        points = np.c_[np.arange(6), np.zeros((6, 2))]
        with self.assertRaisesRegex(ValueError, "unobserved_landmark"):
            fit_landmarks(points, points)

    def test_corresponded_planar_points_determine_rigid_pose(self):
        source = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_euler(
            "xyz", [12, -21, 48], degrees=True
        ).as_matrix()
        fitted, _ = fit_landmarks(source, apply_transform(source, matrix))
        np.testing.assert_allclose(fitted, matrix, atol=1e-12)

    def test_reflection_and_embedded_unit_scale_are_not_rigid(self):
        for diagonal in ([1, 1, -1], [0.001, 0.001, 0.001]):
            with self.subTest(diagonal=diagonal):
                matrix = np.eye(4)
                matrix[:3, :3] = np.diag(diagonal)
                with self.assertRaisesRegex(ValueError, "not_rigid_metres"):
                    rigid_matrix(matrix)

    def test_translation_and_single_axis_motion_are_unobservable(self):
        for axis in (None, "z"):
            with self.subTest(axis=axis):
                poses = []
                for index in range(8):
                    matrix = np.eye(4)
                    matrix[:3, 3] = [index * 0.01, 0, 0]
                    if axis:
                        matrix[:3, :3] = Rotation.from_euler(
                            axis, index * 8, degrees=True
                        ).as_matrix()
                    poses.append(matrix)
                with self.assertRaisesRegex(ValueError, "unobserved_hand_eye"):
                    motion_excitation(poses)

    def test_multiaxis_motion_is_accepted(self):
        poses = []
        for index in range(8):
            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_euler(
                "xyz", [index * 3, index**2, -index * 4], degrees=True
            ).as_matrix()
            poses.append(matrix)
        self.assertEqual(motion_excitation(poses)["pose_count"], 8)

    @unittest.skipUnless(importlib.util.find_spec("OCP"), "OCP not installed")
    def test_source_brep_bounds_match_an_independent_box(self):
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

        from daiyi_grinding.layout_alignment_experiment import _shape_geometry

        bounds, vertices = _shape_geometry(BRepPrimAPI_MakeBox(2, 3, 5).Shape())
        np.testing.assert_allclose(bounds, [[0, 0, 0], [2, 3, 5]], atol=1e-6)
        self.assertEqual(len(vertices), 8)

    @unittest.skipUnless(importlib.util.find_spec("OCP"), "OCP not installed")
    def test_empty_brep_remains_rejected_by_geometry_reader(self):
        from OCP.BRep import BRep_Builder
        from OCP.TopoDS import TopoDS_Compound

        from daiyi_grinding.layout_alignment_experiment import _shape_geometry

        empty = TopoDS_Compound()
        BRep_Builder().MakeCompound(empty)
        with self.assertRaisesRegex(ValueError, "step_leaf_has_no_geometry"):
            _shape_geometry(empty)

    @unittest.skipUnless(importlib.util.find_spec("OCP"), "OCP not installed")
    def test_cad_surface_difference_exposes_a_changed_component(self):
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

        from daiyi_grinding.layout_alignment_experiment import (
            _cad_surface_difference,
            _shape_geometry,
        )

        source = BRepPrimAPI_MakeBox(2, 3, 5).Shape()
        target = BRepPrimAPI_MakeBox(2, 3, 4).Shape()
        _, source_points = _shape_geometry(source)
        _, target_points = _shape_geometry(target)
        report = _cad_surface_difference(
            source_points, target_points, np.eye(4), source, target
        )
        self.assertAlmostEqual(
            report["standalone_to_assembly"]["point_to_brep_max_mm"], 1
        )
        self.assertTrue(report["source_revision_review_required"])


if __name__ == "__main__":
    unittest.main()
