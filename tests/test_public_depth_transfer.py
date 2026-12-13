"""Check missing-depth recall, source binding and public held-out selection."""

import csv
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np

from scripts import evaluate_public_depth_transfer as transfer


class PublicDepthTransferTests(unittest.TestCase):
    def test_linear_depth_units_preserve_features_and_invalid_pixels(self):
        rng = np.random.default_rng(23)
        depth = rng.uniform(0.2, 1.4, (24, 32)).astype(np.float32)
        depth[2:4, 3:6] = np.nan
        depth[10, 12] = 0
        code, valid = transfer.features(depth)
        other, metric_valid = transfer.features(depth * 1000)
        np.testing.assert_array_equal(valid, metric_valid)
        np.testing.assert_array_equal(code[valid], other[valid])
        self.assertFalse(valid[10, 12])

    def test_full_resolution_missing_positive_remains_a_false_negative(self):
        depth = np.ones((8, 8), np.float32)
        depth[1, 1] = np.nan
        labels = np.zeros_like(depth, dtype=bool)
        labels[1, 1] = True
        code, valid = transfer.features(depth, maximum=4)
        lookup = np.full(16**3, 220, np.uint8)
        scores = transfer.score_raster(code, valid, lookup, depth)
        self.assertEqual(scores[1, 1], 0)
        self.assertEqual(scores[0, 0], 220)
        result = transfer.scored_counts(transfer.histogram(scores, labels), 100)
        self.assertEqual((result["tp"], result["fn"], result["fp"]), (0, 1, 63))

    def test_fit_rejects_unbound_passing_audit(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            (path / "manifest.json").write_text(
                '{"complete":true,"total_samples":36}'
            )
            (path / "audit.json").write_text(
                json.dumps(
                    dict(
                        passed=True,
                        record_files_checked=36,
                        manifest_sha256=hashlib.sha256(b"other").hexdigest(),
                    )
                )
            )
            with self.assertRaisesRegex(ValueError, "matching audit"):
                transfer.fit(path, path, 1)

    def test_frozen_evaluation_omits_public_training_and_counts_duplicates_once(
        self,
    ):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            depth = np.ones((4, 6), np.float32)
            mask = np.zeros((4, 6), np.uint8)
            mask[0, 0] = 255
            dep = cv2.imencode(".tiff", depth)[1].tobytes()
            encoded = cv2.imencode(".png", mask)[1].tobytes()
            with zipfile.ZipFile(root / "data.zip", "w") as archive:
                for split, kind, index in (
                    ("train", "good", "0"),
                    ("validation", "good", "0"),
                    ("test", "bulge", "0"),
                    ("test", "bulge", "1"),
                ):
                    prefix = f"shape/{split}/{kind}"
                    archive.writestr(
                        f"{prefix}/xyz/{index}.tiff",
                        b"unread training observation"
                        if split == "train"
                        else dep,
                    )
                    archive.writestr(f"{prefix}/rgb/{index}.png", encoded)
                    if kind != "good":
                        archive.writestr(
                            f"{prefix}/ground_truth/{index}.png", encoded
                        )
            np.savez(
                root / "weights.npz",
                lookup=np.zeros(16**3, np.uint8),
                threshold=1,
            )
            transfer.evaluate(root / "data.zip", root / "weights.npz", root)
            result = json.loads((root / "public_result.json").read_text())
            with (root / "public_scores.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(result["public_train_observations_used"], 0)
            self.assertEqual(
                (len(rows), result["unique_scored_raster_mask_pairs"]), (3, 2)
            )
            self.assertEqual(result["metrics"]["all"]["fn"], 1)
            self.assertEqual(result["metrics"]["all"]["tn"], 47)
