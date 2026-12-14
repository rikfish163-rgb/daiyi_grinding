"""Shared station runtime contracts for independent simulation runners."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from daiyi_grinding import turntable, workstation_run
from daiyi_grinding import workstation_runtime as runtime
from daiyi_grinding.file_io import sha256_file, write_json


class StationRuntimeTests(unittest.TestCase):
    def test_shared_options_preserve_the_two_station_defaults(self):
        for module, defaults in (
            (turntable, ("clearance", 3, 2.0)),
            (workstation_run, ("removal", 2, None)),
        ):
            with self.subTest(station=module.__name__):
                args = module.parser().parse_args(["--output", "new"])
                self.assertEqual(
                    (args.mode, args.max_passes, args.removal_rate_mm_s),
                    defaults,
                )
                self.assertEqual(
                    (args.case, args.views, args.seed), ("mixed", "multi", 7007)
                )

    def test_lock_excludes_competitors_and_releases_after_failure(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(runtime, "MUJOCO_LOCK", Path(directory) / "lock"),
            patch.dict(
                os.environ, runtime.CPU_ENVIRONMENT, OMP_NUM_THREADS="4"
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "OMP_NUM_THREADS"):
                runtime.require_cpu_environment()
            with self.assertRaisesRegex(RuntimeError, "trial failed"):
                with runtime.simulation_lock(wait=True):
                    with runtime.simulation_lock(already_held=True):
                        runtime.require_cpu_environment()
                    with self.assertRaises(BlockingIOError):
                        with runtime.simulation_lock():
                            self.fail("Independent lock acquisition succeeded")
                    raise RuntimeError("trial failed")
            with runtime.simulation_lock():
                runtime.require_cpu_environment()

    def test_invalid_measurement_preserves_last_published_result(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "new" / "trial" / "result.json"
            write_json(path, {"source": path, "mm": np.array([0.1])})
            original = sha256_file(path)
            with self.assertRaises(ValueError):
                write_json(path, {"mm": np.array([np.nan])})
            self.assertEqual(sha256_file(path), original)
            self.assertEqual(list(path.parent.iterdir()), [path])
            self.assertEqual(
                json.loads(path.read_text()), {"source": str(path), "mm": [0.1]}
            )
