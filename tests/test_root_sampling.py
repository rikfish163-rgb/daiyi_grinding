"""Prediction-before-reference ordering and independent run preservation."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import trimesh

from daiyi_grinding import root_sampling
from daiyi_grinding.registration_stress import SurfaceProjector
from daiyi_grinding.root_localization import FEATURE_NAMES, RootOffsetRegressor
from daiyi_grinding.shape_similarity import PartingLine


class RootSamplingTests(unittest.TestCase):
    def test_reference_is_read_only_after_both_predictions_are_saved(self):
        mesh = trimesh.Trimesh(
            vertices=[[-0.02, -0.02, 0], [0.08, -0.02, 0], [0.02, 0.06, 0]],
            faces=[[0, 1, 2]],
            process=False,
        )
        points = np.array(
            [
                [x, y, 0.0015]
                for x in np.arange(0, 0.02001, 0.00025)
                for y in (-0.0003, 0, 0.0003)
            ]
        )
        model = RootOffsetRegressor.fit(
            np.zeros((3, len(FEATURE_NAMES))), np.zeros(3)
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "prediction"
            root_sampling.predict_observation(
                output, points, SurfaceProjector(mesh), model
            )

            def references():
                for name in ("input.npz", "geometry.npz", "learning.npz"):
                    self.assertTrue((output / name).is_file())
                return [
                    PartingLine(
                        np.array([[0, 0, 0], [0.02, 0, 0]], dtype=float),
                        np.tile([0, 0, 1], (2, 1)),
                    )
                ]

            scores = root_sampling.score_prediction_directory(
                output, references
            )
            self.assertEqual(set(scores), {"geometry", "learning"})
            self.assertGreater(scores["geometry"]["matched_stations"], 0)
            np.testing.assert_allclose(
                scores["geometry"]["lateral_error"]["rmse_mm"], 0, atol=1e-9
            )

    def test_missing_prediction_cannot_trigger_reference_loading(self):
        called = []
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                root_sampling.score_prediction_directory(
                    Path(directory), lambda: called.append(True)
                )
        self.assertEqual(called, [])

    def test_existing_run_is_untouched_before_any_dataset_read(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "existing"
            output.mkdir()
            sentinel = output / "keep.txt"
            sentinel.write_text("historical")
            with patch.object(root_sampling, "EXPERIMENT_ROOT", root):
                with self.assertRaises(FileExistsError):
                    root_sampling.run_experiment(
                        output, dataset=root / "missing", sample_count=1
                    )
            self.assertEqual(list(output.iterdir()), [sentinel])
            self.assertEqual(sentinel.read_text(), "historical")

    def test_invalid_scope_or_count_creates_no_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "experiment"
            root.mkdir()
            with patch.object(root_sampling, "EXPERIMENT_ROOT", root):
                for output in (root, root.parent / "unrelated"):
                    with self.assertRaisesRegex(ValueError, "new child"):
                        root_sampling.run_experiment(output, sample_count=1)
                for count in (0, 7, True, 2.0):
                    with self.assertRaises(ValueError):
                        root_sampling.run_experiment(
                            root / "invalid", sample_count=count
                        )
            self.assertFalse((root / "invalid").exists())


if __name__ == "__main__":
    unittest.main()
