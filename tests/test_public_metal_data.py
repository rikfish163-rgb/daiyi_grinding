"""Check raw asset integrity and evaluation leakage at observable boundaries."""

import hashlib
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from daiyi_grinding import public_metal_baseline as baseline
from daiyi_grinding import public_metal_data as data


def record(identity, label=0, split="train"):
    """Make distinct image identities, without claiming physical specimens."""
    return {
        "record_id": identity,
        "path": identity + ".png",
        "label": label,
        "source_split": split,
        "pixel_sha256": hashlib.sha256(identity.encode()).hexdigest(),
        "sha256": hashlib.sha256((identity + "bytes").encode()).hexdigest(),
    }


class PublicAcquisitionTests(unittest.TestCase):
    def test_extract_rejects_escape_before_writing_any_member(self):
        for unsafe in ("../escape", "/absolute", "a\\..\\escape", "C:/escape"):
            with (
                self.subTest(unsafe=unsafe),
                tempfile.TemporaryDirectory() as tmp,
            ):
                root = Path(tmp)
                with zipfile.ZipFile(root / "bad.zip", "w") as archive:
                    archive.writestr("legitimate.txt", b"keep")
                    archive.writestr(unsafe, b"bad")
                with self.assertRaises(ValueError):
                    data.extract_archive(
                        root / "bad.zip", root / "out", root / "m"
                    )
                self.assertFalse((root / "out").exists())

    def test_extract_checks_symlinks_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            info = zipfile.ZipInfo("link")
            info.create_system = 3
            info.external_attr = 0o120777 << 16
            with zipfile.ZipFile(root / "bad.zip", "w") as archive:
                archive.writestr(info, "/etc/passwd")
            with self.assertRaisesRegex(ValueError, "symlink"):
                data.extract_archive(root / "bad.zip", root / "out", root / "m")
            self.assertFalse((root / "out").exists())

    def test_extract_preserves_original_bytes_with_verifiable_members(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = b"publisher original\x00\x01"
            with zipfile.ZipFile(root / "good.zip", "w") as archive:
                archive.writestr("a/source.bin", original)
            with patch.object(data.shutil, "disk_usage") as usage:
                usage.return_value.free = 10 * 1024**3 + len(original)
                rows = data.extract_archive(
                    root / "good.zip", root / "out", root / "m"
                )
            self.assertEqual((root / "out/a/source.bin").read_bytes(), original)
            self.assertEqual(
                rows[0]["sha256"], hashlib.sha256(original).hexdigest()
            )
            with self.assertRaises(FileExistsError):
                data.extract_archive(
                    root / "good.zip", root / "out", root / "m"
                )

    def test_insufficient_disk_space_prevents_partial_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with zipfile.ZipFile(root / "good.zip", "w") as archive:
                archive.writestr("sample.bin", b"x")
            with patch.object(data.shutil, "disk_usage") as usage:
                usage.return_value.free = 10 * 1024**3
                with self.assertRaisesRegex(OSError, "disk headroom"):
                    data.extract_archive(
                        root / "good.zip", root / "out", root / "m"
                    )
            self.assertFalse((root / "out").exists())
            self.assertFalse((root / "m").exists())

    def test_cached_download_must_match_original_source_and_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "raw.zip"
            target.write_bytes(b"original")
            receipt = target.with_name(target.name + ".receipt.json")
            data.write_json(
                receipt,
                {"url": "https://publisher/a", "sha256": data.sha256(target)},
            )
            self.assertEqual(
                data.download("https://publisher/a", target, 100)["sha256"],
                data.sha256(target),
            )
            target.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                data.download("https://publisher/a", target, 100)

    def test_image_metadata_counts_decoded_pixels_not_file_encoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = Image.fromarray(
                np.arange(100, dtype=np.uint8).reshape(10, 10)
            )
            image.save(root / "a.png", compress_level=0)
            image.save(root / "b.png", compress_level=9)
            self.assertNotEqual(
                data.sha256(root / "a.png"), data.sha256(root / "b.png")
            )
            a, b = (
                data.image_metadata(root / "a.png"),
                data.image_metadata(root / "b.png"),
            )
            self.assertEqual(a["pixel_sha256"], b["pixel_sha256"])
            self.assertEqual(a["shape"], [10, 10, 1])


class PublicHoldoutTests(unittest.TestCase):
    def test_transformed_and_cropped_images_never_cross_families(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            random = np.random.default_rng(53)
            original = random.integers(0, 256, (100, 100), dtype=np.uint8)
            transformed = np.rot90(original[10:90, 10:90])
            unrelated = random.integers(0, 256, (100, 100), dtype=np.uint8)
            rows = []
            for key, array in (
                ("a", original),
                ("b", transformed),
                ("c", unrelated),
            ):
                path = root / f"{key}.png"
                Image.fromarray(array).save(path)
                row = record(key)
                row.update(data.image_metadata(path))
                rows.append(row)
            groups, matches = baseline.duplicate_families(rows, root)
            self.assertEqual(groups["a"], groups["b"])
            self.assertNotEqual(groups["a"], groups["c"])
            self.assertEqual(len(matches), 1)

    def test_train_duplicate_of_publisher_test_is_purged(self):
        rows = [
            record("train-copy"),
            record("test-original", split="test"),
            record("other-train"),
        ]
        groups = {
            "train-copy": "family",
            "test-original": "family",
            "other-train": "other",
        }
        splits = baseline.split_rows(rows, groups, "btad")
        roles = {row["record_id"]: row["evaluation_role"] for row in splits}
        self.assertEqual(roles["train-copy"], "excluded_train_overlap_test")
        self.assertEqual(roles["test-original"], "test")
        baseline.assert_no_overlap(splits)

    def test_conflicting_original_labels_are_reported_and_excluded(self):
        rows = [record("a", 0), record("b", 1, "test")]
        splits = baseline.split_rows(rows, {"a": "one", "b": "one"}, "btad")
        self.assertEqual(
            {r["evaluation_role"] for r in splits},
            {"excluded_conflicting_labels"},
        )
        self.assertEqual([r["label"] for r in splits], [0, 1])

    def test_group_holdout_is_stable_when_input_order_changes(self):
        rows = [record(f"image-{n}", n % 2) for n in range(40)]
        groups = {row["record_id"]: f"g{n // 2}" for n, row in enumerate(rows)}
        # Pair equal-label duplicates, rather than conflicting author labels.
        for n, row in enumerate(rows):
            row["label"] = n // 2 % 2
        a = baseline.split_rows(rows, groups, "kaggle_casting")
        b = baseline.split_rows(list(reversed(rows)), groups, "kaggle_casting")
        self.assertEqual(a, b)
        baseline.assert_no_overlap(a)

    def test_independent_encoded_pixels_cannot_leak_even_with_different_groups(
        self,
    ):
        a, b = record("a"), record("b")
        a.update(evaluation_role="train", image_family="a")
        b.update(
            evaluation_role="test",
            image_family="b",
            pixel_sha256=a["pixel_sha256"],
        )
        with self.assertRaisesRegex(ValueError, "pixel_sha256"):
            baseline.assert_no_overlap([a, b])

    def test_auc_and_ap_ties_are_order_independent(self):
        for labels in ([0, 1], [1, 0]):
            result = baseline.metrics(labels, [0.4, 0.4], 0.5)
            self.assertEqual(result["auroc"], 0.5)
            self.assertEqual(result["average_precision"], 0.5)
            self.assertEqual(result["tp"], 0)
            self.assertEqual(result["fn"], 1)

    def test_metric_confusion_reconciles_with_actual_holdout_size(self):
        result = baseline.metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9], 0.5)
        self.assertEqual(
            [result[k] for k in ("tp", "fp", "fn", "tn")], [1, 1, 1, 1]
        )
        self.assertEqual(result["auroc"], 0.75)
        self.assertAlmostEqual(result["average_precision"], 5 / 6)

    def test_classifier_normalization_is_fitted_on_train_alone(self):
        train = np.array([[-4.0, 1], [-3, 1], [3, 1], [4, 1]])
        center, scale, weights, _ = baseline.fit_logistic(train, [0, 0, 1, 1])
        self.assertTrue(np.array_equal(center, train.mean(axis=0)))
        before = center.copy()
        scores = baseline.logistic_scores(
            np.array([[-10.0, 1], [10, 1]]), center, scale, weights
        )
        self.assertTrue(scores[0] < 0.5 < scores[1])
        self.assertTrue(np.array_equal(center, before))

    def test_noncommercial_data_is_not_a_default_enterprise_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "noncommercial"):
                baseline.benchmark(Path(tmp), "kaggle_casting")


if __name__ == "__main__":
    unittest.main()
