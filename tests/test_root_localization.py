"""Mother-part isolation and observable-only root localization regressions."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

from daiyi_grinding.registration_stress import SurfaceProjector
from daiyi_grinding.root_localization import (
    FEATURE_NAMES,
    RootCandidates,
    RootConfig,
    RootOffsetRegressor,
    RootPrediction,
    extract_root_candidates,
    load_observation,
    score_root_predictions,
    validate_mother_split,
    voxel_centroids,
)
from daiyi_grinding.shape_similarity import PartingLine


class RootInputTests(unittest.TestCase):
    def test_two_mm_voxel_uses_the_measured_centroid(self):
        points = np.array(
            [[0.0002, 0, 0], [0.0018, 0, 0], [0.0022, 0, 0]],
            dtype=float,
        )
        sampled = voxel_centroids(points, spacing_mm=2.0)
        np.testing.assert_allclose(sampled[:, 0], [0.001, 0.0022])
        np.testing.assert_allclose(sampled[:, 1:], 0)

    def test_distinct_seeds_on_the_same_mother_cannot_cross_the_split(self):
        training = [{"workpiece_id": "097", "cad_sha256": "cad097", "seed": 1}]
        held_out = [{"workpiece_id": "097", "cad_sha256": "cad097", "seed": 2}]
        with self.assertRaisesRegex(ValueError, "mother"):
            validate_mother_split(training, held_out)
        held_out[0]["workpiece_id"] = "renamed097"
        with self.assertRaisesRegex(ValueError, "CAD"):
            validate_mother_split(training, held_out)
        held_out[0]["cad_sha256"] = "cad021"
        self.assertTrue(validate_mother_split(training, held_out)["disjoint"])

    def test_observation_reader_ignores_supervision_fields(self):
        points = np.array([[0.0, 0.0, 0.001], [0.002, 0.0, 0.001]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "observation.npz"
            np.savez(
                path,
                points_m=points,
                semantic=np.array(["poison"], dtype=object),
                residual_mm=np.array([np.nan]),
                root_distance_mm=np.array([np.inf]),
                root_tangent=np.array(["forbidden"], dtype=object),
            )
            np.testing.assert_array_equal(load_observation(path), points)


class RootGeometryTests(unittest.TestCase):
    def test_named_half_mm_metric_rejects_a_different_acceptance_gate(self):
        points = np.array([[0, 0, 0], [0.008, 0, 0]], dtype=float)
        root = PartingLine(points, np.tile([0, 0, 1], (2, 1)))
        with self.assertRaisesRegex(ValueError, "0.5"):
            score_root_predictions(
                RootPrediction(points, [0, 0]), [root], within_mm=1.0
            )

    def test_local_centres_keep_an_unobserved_middle_gap(self):
        mesh = trimesh.Trimesh(
            vertices=[
                [-0.01, -0.02, 0.0],
                [0.05, -0.02, 0.0],
                [0.05, 0.02, 0.0],
                [-0.01, 0.02, 0.0],
            ],
            faces=[[0, 1, 2], [0, 2, 3]],
            process=False,
        )
        points = np.array(
            [
                [x, y, 0.0015]
                for x in np.arange(0.0, 0.03201, 0.00025)
                if x < 0.012 or x > 0.020
                for y in (-0.0003, 0.0, 0.0003)
            ]
        )
        candidates = extract_root_candidates(points, SurfaceProjector(mesh))
        prediction = candidates.geometric_prediction()
        self.assertEqual(len(np.unique(prediction.track_ids)), 2)
        self.assertLess(np.max(np.abs(prediction.points_m[:, 1])), 1e-10)
        for track in np.unique(prediction.track_ids):
            track_points = prediction.points_m[prediction.track_ids == track]
            self.assertFalse(
                track_points[:, 0].min() < 0.012
                and track_points[:, 0].max() > 0.020
            )
        root = PartingLine(
            np.array([[0, 0, 0], [0.032, 0, 0]], dtype=float),
            np.tile([0, 0, 1], (2, 1)),
        )
        score = score_root_predictions(prediction, [root])
        self.assertGreater(score["missing_stations"], 0)
        self.assertLess(score["within_0_5mm"], score["reference_stations"])

    def test_fixed_reference_distinguishes_shift_nonmatch_and_missing(self):
        points = np.array([[0, 0, 0], [0.008, 0, 0]], dtype=float)
        root = PartingLine(points, np.tile([0, 0, 1], (2, 1)))
        same = score_root_predictions(RootPrediction(points, [0, 0]), [root])
        shifted = score_root_predictions(
            RootPrediction(points + [0, 0.001, 0], [0, 0]), [root]
        )
        wrong = score_root_predictions(
            RootPrediction(points + [0, 0.02, 0], [0, 0]), [root]
        )
        missing = score_root_predictions(
            RootPrediction(points[:1], [0]), [root]
        )
        self.assertEqual(same["within_0_5mm"], 5)
        self.assertEqual(same["reference_stations"], 5)
        self.assertEqual(shifted["matched_stations"], 5)
        self.assertEqual(shifted["within_0_5mm"], 0)
        self.assertAlmostEqual(shifted["lateral_error"]["rmse_mm"], 1.0)
        self.assertEqual(wrong["matched_stations"], 0)
        self.assertIsNone(wrong["lateral_error"])
        self.assertEqual(missing["within_0_5mm"], 1)
        self.assertEqual(missing["missing_stations"], 4)
        normal = score_root_predictions(RootPrediction(points, [0, 0]), [])
        self.assertEqual(normal["false_positive_points_3d_0_5mm"], 2)
        self.assertIsNone(normal["within_0_5mm_fraction"])


class RootLearningTests(unittest.TestCase):
    def test_learned_offset_corrects_an_independent_observable_feature(self):
        features = np.zeros((32, len(FEATURE_NAMES)))
        features[:, 7] = np.linspace(-3, 3, 32)
        target_offsets = -0.5 * features[:, 7]
        model = RootOffsetRegressor.fit(features, target_offsets, ridge=0)
        independent = np.zeros((2, len(FEATURE_NAMES)))
        independent[:, 7] = 2.0
        points = np.array([[0, 0.001, 0], [0.008, 0.001, 0]], dtype=float)
        candidates = RootCandidates(
            points,
            np.tile([0, 0, 1], (2, 1)),
            np.tile([1, 0, 0], (2, 1)),
            np.tile([0, 1, 0], (2, 1)),
            independent,
            np.array([0, 1]),
            {},
            RootConfig(),
        )
        mesh = trimesh.Trimesh(
            vertices=[[-1, -1, 0], [1, -1, 0], [0, 1, 0]],
            faces=[[0, 1, 2]],
            process=False,
        )
        prediction = model.predict(candidates, SurfaceProjector(mesh))
        np.testing.assert_allclose(prediction.points_m[:, 1], 0, atol=1e-10)
        np.testing.assert_array_equal(prediction.track_ids, [0, 1])
        mean_before = model.mean.copy()
        model.predict_offsets(np.ones((4, len(FEATURE_NAMES))) * 1e6)
        np.testing.assert_array_equal(model.mean, mean_before)
        np.testing.assert_array_equal(model.mean, features.mean(axis=0))

    def test_normal_observation_has_no_root_or_defined_recall(self):
        mesh = trimesh.Trimesh(
            vertices=[[-1, -1, 0], [1, -1, 0], [0, 1, 0]],
            faces=[[0, 1, 2]],
            process=False,
        )
        points = np.array([[0, 0, 0], [0.008, 0, 0]], dtype=float)
        candidates = extract_root_candidates(points, SurfaceProjector(mesh))
        prediction = candidates.geometric_prediction()
        score = score_root_predictions(prediction, [])
        self.assertEqual(score["predicted_points"], 0)
        self.assertIsNone(score["within_0_5mm_fraction"])
        root = PartingLine(points, np.tile([0, 0, 1], (2, 1)))
        score = score_root_predictions(prediction, [root])
        self.assertEqual(score["within_0_5mm"], 0)
        self.assertEqual(score["missing_stations"], 5)
        self.assertIsNone(score["lateral_error"])


if __name__ == "__main__":
    unittest.main()
