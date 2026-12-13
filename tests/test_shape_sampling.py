"""Same-root generation, explicit evidence scope and output preservation."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from daiyi_grinding import shape_sampling
from daiyi_grinding.casting_profiles import TEAM_PROFILE, load_profile


class ShapeSamplingTests(unittest.TestCase):
    def test_generated_variants_and_replay_retain_the_same_root_geometry(self):
        settings = load_profile(TEAM_PROFILE)
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first"
            replay = Path(directory) / "replay"
            first.mkdir()
            replay.mkdir()
            root, samples, manifest = shape_sampling._make_samples(
                first, settings, 2
            )
            again, repeated, _ = shape_sampling._make_samples(
                replay, settings, 2
            )
            np.testing.assert_array_equal(root.points_m, again.points_m)
            self.assertEqual([row["seed"] for row in manifest], [100, 101])
            self.assertEqual(
                len({row["same_root_sha256"] for row in manifest}), 1
            )
            self.assertNotEqual(
                samples[0]["points_m"].shape, samples[1]["points_m"].shape
            )
            for sample, repeated_sample, row in zip(
                samples, repeated, manifest
            ):
                np.testing.assert_array_equal(
                    sample["points_m"], repeated_sample["points_m"]
                )
                saved = np.load(first / "samples" / f"seed{row['seed']}.npz")
                expected = np.vstack(
                    [
                        root.points_m[begin:end]
                        for begin, end in row["parameters"]["root_spans"]
                    ]
                )
                np.testing.assert_array_equal(
                    saved["fragment_root_points_m"], expected
                )
                self.assertTrue(row["geometry_validation"]["watertight"])
                self.assertFalse(row["real_normal_scan"])
                self.assertFalse(row["real_defect_scan"])

    def test_existing_output_is_rejected_before_writing_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "existing"
            output.mkdir()
            sentinel = output / "keep.bin"
            sentinel.write_bytes(b"historical result")
            with patch.object(shape_sampling, "EXPERIMENT_ROOT", root):
                with self.assertRaises(FileExistsError):
                    shape_sampling.run_experiment(output, sample_count=2)
            self.assertEqual(sentinel.read_bytes(), b"historical result")
            self.assertEqual(list(output.iterdir()), [sentinel])

    def test_experiment_root_and_unrelated_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "experiment"
            root.mkdir()
            with patch.object(shape_sampling, "EXPERIMENT_ROOT", root):
                for output in (root, Path(directory) / "unrelated"):
                    with self.subTest(output=output):
                        with self.assertRaisesRegex(ValueError, "new child"):
                            shape_sampling.run_experiment(
                                output, sample_count=2
                            )
            self.assertFalse((Path(directory) / "unrelated").exists())

    def test_invalid_shape_counts_create_no_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "invalid"
            with patch.object(shape_sampling, "EXPERIMENT_ROOT", root):
                for count in (1, 41, True, 2.0):
                    with self.subTest(count=count):
                        with self.assertRaises(ValueError):
                            shape_sampling.run_experiment(
                                output, sample_count=count
                            )
            self.assertFalse(output.exists())

    def test_source_snapshot_includes_shared_projector_and_regressions(self):
        sources = {path.name for path in shape_sampling._source_files()}
        self.assertTrue(
            {
                "registration_stress.py",
                "test_registration_stress.py",
                "shape_similarity.py",
                "test_shape_similarity.py",
                "shape_sampling.py",
                "test_shape_sampling.py",
            }.issubset(sources)
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            bindings = shape_sampling._bind_sources(output)
            recorded = json.loads((output / "source_bindings.json").read_text())
            self.assertEqual(bindings, recorded)
            self.assertTrue(
                all((output / row["snapshot"]).is_file() for row in recorded)
            )


if __name__ == "__main__":
    unittest.main()
