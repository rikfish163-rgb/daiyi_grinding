"""Metric sensitivity, dimensional units and missing-observation regressions."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from daiyi_grinding.shape_similarity import (
    PartingLine,
    compare_sections,
    contour_dtw,
    detection_counts,
    point_cloud_fscore,
    section_profiles,
    voxel_sample,
)


def root_and_cloud():
    """A 1 mm-high, 0.8 mm-wide ridge along an 8 mm straight root."""
    root_points = np.column_stack(
        [np.linspace(0, 0.008, 9), np.zeros(9), np.zeros(9)]
    )
    root = PartingLine(root_points, np.tile([0.0, 0.0, 1.0], (9, 1)))
    lateral = np.linspace(-0.0004, 0.0004, 9)
    cloud = np.array(
        [
            [x, y, 0.001 * np.cos(y / 0.0004 * np.pi / 2) ** 2]
            for x in root_points[:, 0]
            for y in lateral
        ]
    )
    return root, cloud


class PointCoverageTests(unittest.TestCase):
    def test_identical_perturbed_and_unmatched_have_distinct_metric_values(
        self,
    ):
        points = np.array([[0, 0, 0], [0.01, 0, 0]], dtype=float)
        same = point_cloud_fscore(points, points, (0.1, 0.5, 2.0))
        shifted = point_cloud_fscore(
            points + [0, 0, 0.001], points, (0.1, 0.5, 2.0)
        )
        unmatched = point_cloud_fscore(
            points + [0, 0, 0.01], points, (0.1, 0.5, 2.0)
        )
        self.assertEqual([row["fscore"] for row in same], [1, 1, 1])
        self.assertEqual([row["fscore"] for row in shifted], [0, 0, 1])
        self.assertEqual([row["fscore"] for row in unmatched], [0, 0, 0])

    def test_subset_has_perfect_precision_and_incomplete_recall(self):
        points = np.array([[0, 0, 0], [0.01, 0, 0]], dtype=float)
        row = point_cloud_fscore(points[:1], points, (0.1,))[0]
        self.assertEqual(row["precision"], 1)
        self.assertEqual(row["recall"], 0.5)
        self.assertAlmostEqual(row["fscore"], 2 / 3)

    def test_empty_similarity_never_becomes_a_perfect_normal_score(self):
        empty = np.empty((0, 3))
        point = np.zeros((1, 3))
        self.assertIsNone(point_cloud_fscore(empty, empty)[0]["fscore"])
        self.assertIsNone(point_cloud_fscore(point, empty)[0]["fscore"])
        self.assertEqual(point_cloud_fscore(empty, point)[0]["fscore"], 0)

    def test_invalid_clouds_and_metric_thresholds_are_rejected(self):
        for cloud in (np.zeros(3), np.array([[0, 0, np.nan]])):
            with self.subTest(cloud=cloud):
                with self.assertRaises(ValueError):
                    point_cloud_fscore(cloud, np.zeros((1, 3)))
        for thresholds in ((0,), (-1,), (np.nan,), ()):
            with self.subTest(thresholds=thresholds):
                with self.assertRaises(ValueError):
                    point_cloud_fscore(
                        np.zeros((1, 3)), np.zeros((1, 3)), thresholds
                    )

    def test_shared_body_can_hide_a_completely_wrong_defect(self):
        body = np.column_stack(
            [np.arange(100) / 1000, np.zeros(100), np.zeros(100)]
        )
        reference = np.array([[0, 0.1, 0]], dtype=float)
        wrong = np.array([[0, 0.2, 0]], dtype=float)
        isolated = point_cloud_fscore(wrong, reference, (0.5,))[0]
        whole = point_cloud_fscore(
            np.vstack([body, wrong]), np.vstack([body, reference]), (0.5,)
        )[0]
        self.assertEqual(isolated["fscore"], 0)
        self.assertGreater(whole["fscore"], 0.99 - 1e-8)


class SectionMetricTests(unittest.TestCase):
    def test_known_height_shift_is_recovered_in_millimetres(self):
        root, cloud = root_and_cloud()
        reference = section_profiles(cloud, root)
        generated = section_profiles(cloud + [0, 0, 0.0005], root)
        row = compare_sections(generated, reference)
        self.assertEqual(row["joint_supported_fraction"], 1)
        self.assertAlmostEqual(row["height_mm"]["rmse"], 0.5, places=12)
        self.assertAlmostEqual(row["height_mm"]["mae"], 0.5, places=12)
        self.assertAlmostEqual(row["observed_thickness_mm"]["rmse"], 0)
        self.assertGreater(row["raw_contour_dtw_mm"]["mean"], 0)

    def test_height_scaling_preserves_normalized_shape_but_not_dimensions(self):
        root, cloud = root_and_cloud()
        scaled = cloud.copy()
        scaled[:, 2] *= 2
        comparison = compare_sections(
            section_profiles(scaled, root), section_profiles(cloud, root)
        )
        self.assertAlmostEqual(comparison["height_mm"]["rmse"], 1)
        self.assertAlmostEqual(
            comparison["normalized_contour_dtw"]["mean"], 0, places=12
        )
        self.assertGreater(comparison["raw_contour_dtw_mm"]["mean"], 0.1)

    def test_numerical_bin_boundary_jitter_preserves_height_scaled_contours(
        self,
    ):
        root, cloud = root_and_cloud()
        cloud[:, 2] *= 0.5 + cloud[:, 0] / 0.008
        center = np.flatnonzero(cloud[:, 1] == 0)
        cloud[center, 1] = np.where(
            np.arange(len(center)) % 2 == 0, 5e-18, -5e-18
        )
        scaled = cloud.copy()
        scaled[:, 2] *= 1.4
        scaled[center, 1] *= -1
        comparison = compare_sections(
            section_profiles(scaled, root), section_profiles(cloud, root)
        )
        self.assertLess(comparison["normalized_contour_dtw"]["mean"], 1e-10)
        self.assertGreater(comparison["height_mm"]["rmse"], 0.3)
        self.assertGreater(comparison["raw_contour_dtw_mm"]["mean"], 0.1)

    def test_numerical_zero_height_does_not_define_a_normalized_flash_contour(
        self,
    ):
        root, cloud = root_and_cloud()
        cloud[:, 2] = 0
        rotation = Rotation.from_euler(
            "xyz", [20, -17, 32], degrees=True
        ).as_matrix()
        translation = np.array([0.4, -0.1, 0.6])
        changed = PartingLine(
            root.points_m @ rotation.T + translation, root.normals @ rotation.T
        )
        profiles = section_profiles(cloud @ rotation.T + translation, changed)
        self.assertTrue(all(row["supported"] for row in profiles["sections"]))
        self.assertTrue(
            all(row["height_mm"] == 0 for row in profiles["sections"])
        )
        self.assertTrue(
            all(
                row["normalized_contour"] is None and row["contour_mm"] is None
                for row in profiles["sections"]
            )
        )

    def test_numerical_frame_roundoff_keeps_section_stations_and_dimensions(
        self,
    ):
        root, cloud = root_and_cloud()
        rotation = Rotation.from_euler(
            "xyz", [20, -17, 32], degrees=True
        ).as_matrix()
        translation = np.array([0.4, -0.1, 0.6])
        changed = PartingLine(
            root.points_m @ rotation.T + translation, root.normals @ rotation.T
        )
        original = section_profiles(cloud, root)
        transformed = section_profiles(
            cloud @ rotation.T + translation, changed
        )
        self.assertEqual(
            len(original["sections"]), len(transformed["sections"])
        )
        comparison = compare_sections(transformed, original)
        self.assertLess(comparison["height_mm"]["rmse"], 1e-9)
        self.assertLess(comparison["observed_thickness_mm"]["rmse"], 1e-9)
        self.assertEqual(comparison["joint_supported_fraction"], 1)

    def test_missing_sections_are_null_and_reduce_reported_coverage(self):
        root, cloud = root_and_cloud()
        missing = cloud[(cloud[:, 0] < 0.003) | (cloud[:, 0] > 0.005)]
        profiles = section_profiles(missing, root)
        row = compare_sections(profiles, section_profiles(cloud, root))
        self.assertGreater(row["reference_sections_missing_in_generated"], 0)
        self.assertLess(row["joint_supported_fraction"], 1)
        absent = [
            item for item in profiles["sections"] if not item["supported"]
        ]
        self.assertTrue(absent)
        self.assertTrue(all(item["height_mm"] is None for item in absent))
        self.assertTrue(all(item["contour_mm"] is None for item in absent))
        self.assertEqual(
            row["height_mm"]["count"], row["joint_supported_sections"]
        )

    def test_single_flank_does_not_establish_full_thickness(self):
        root, cloud = root_and_cloud()
        first = cloud[cloud[:, 1] <= 0]
        second = cloud[cloud[:, 1] >= 0]
        reference = section_profiles(cloud, root)
        one = compare_sections(section_profiles(first, root), reference)
        fused = compare_sections(
            section_profiles(np.vstack([first, second]), root), reference
        )
        self.assertEqual(one["joint_two_flank_sections"], 0)
        self.assertIsNone(one["two_flank_thickness_mm"]["rmse"])
        self.assertGreater(one["observed_thickness_mm"]["rmse"], 0)
        self.assertEqual(fused["joint_two_flank_sections"], 5)
        self.assertAlmostEqual(fused["two_flank_thickness_mm"]["rmse"], 0)

    def test_wrong_opposite_transform_inflates_width_even_after_fusion(self):
        root, cloud = root_and_cloud()
        first = cloud[cloud[:, 1] <= 0]
        second = cloud[cloud[:, 1] > 0] + [0, 0.0005, 0.0004]
        comparison = compare_sections(
            section_profiles(np.vstack([first, second]), root),
            section_profiles(cloud, root),
        )
        self.assertGreater(comparison["two_flank_thickness_mm"]["rmse"], 0.4)
        self.assertGreater(comparison["height_mm"]["rmse"], 0)

    def test_two_mm_voxels_keep_original_rows_but_lose_section_observability(
        self,
    ):
        root, cloud = root_and_cloud()
        sparse = voxel_sample(cloud, 2)
        self.assertTrue(
            all(
                any(np.array_equal(row, original) for original in cloud)
                for row in sparse
            )
        )
        comparison = compare_sections(
            section_profiles(sparse, root), section_profiles(cloud, root)
        )
        self.assertEqual(comparison["joint_supported_sections"], 0)
        self.assertIsNone(comparison["height_mm"]["rmse"])
        self.assertIsNone(comparison["normalized_contour_dtw"]["mean"])

    def test_metric_coordinates_are_invariant_under_known_rigid_frame_change(
        self,
    ):
        root, cloud = root_and_cloud()
        rotation = Rotation.from_euler(
            "xyz", [20, -17, 32], degrees=True
        ).as_matrix()
        translation = np.array([0.4, -0.1, 0.6])
        changed = PartingLine(
            root.points_m @ rotation.T + translation, root.normals @ rotation.T
        )
        np.testing.assert_allclose(
            changed.coordinates(cloud @ rotation.T + translation),
            root.coordinates(cloud),
            atol=2e-15,
        )

    def test_parting_line_and_station_mismatches_fail_explicitly(self):
        root, cloud = root_and_cloud()
        with self.assertRaises(ValueError):
            PartingLine(np.zeros((2, 3)), np.tile([0, 0, 1], (2, 1)))
        with self.assertRaises(ValueError):
            PartingLine(root.points_m, np.tile([1, 0, 0], (9, 1)))
        with self.assertRaises(ValueError):
            compare_sections(
                section_profiles(cloud, root, spacing_mm=1),
                section_profiles(cloud, root, spacing_mm=2),
            )


class DtwAndNormalControlTests(unittest.TestCase):
    def test_dtw_preserves_endpoints_and_reports_raw_cost_units(self):
        curve = np.column_stack([np.linspace(-0.5, 0.5, 32), np.ones(32)])
        same = contour_dtw(curve, curve)
        shifted = contour_dtw(curve + [0, 0.4], curve)
        self.assertEqual(same["mean_cost"], 0)
        self.assertAlmostEqual(shifted["mean_cost"], 0.4, places=12)
        self.assertEqual(same["path_length"], 32)
        with self.assertRaises(ValueError):
            contour_dtw(curve, curve[:2], band=8)

    def test_normal_only_recall_and_f1_are_undefined(self):
        row = detection_counts(
            np.array([True, False, False]), np.zeros(3, bool)
        )
        self.assertEqual(row["fp"], 1)
        self.assertEqual(row["normal_false_positive_rate"], 1 / 3)
        self.assertIsNone(row["recall"])
        self.assertIsNone(row["f1"])

    def test_densifying_positives_improves_precision_without_fixing_false_alarms(
        self,
    ):
        normal_prediction = np.r_[np.ones(3, bool), np.zeros(97, bool)]
        rows = []
        for positive_count in (1, 100):
            rows.append(
                detection_counts(
                    np.r_[normal_prediction, np.ones(positive_count, bool)],
                    np.r_[np.zeros(100, bool), np.ones(positive_count, bool)],
                )
            )
        self.assertEqual(rows[0]["fp"], rows[1]["fp"])
        self.assertEqual(
            rows[0]["normal_false_positive_rate"],
            rows[1]["normal_false_positive_rate"],
        )
        self.assertGreater(rows[1]["precision"], rows[0]["precision"])


if __name__ == "__main__":
    unittest.main()
