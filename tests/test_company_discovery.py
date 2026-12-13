"""Sensor-only discovery: locations, nominal features and missing support."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from daiyi_grinding.company_discovery import (
    SENSOR_FIELDS,
    SensorView,
    discover,
    freeze_prediction,
)


def sensor_fields(*, center=(72, 100), stock=True, seed=1):
    shape = (200, 240)
    yy, xx = np.indices(shape)
    reference = np.full(shape, 0.5)
    k = np.array([[700.0, 0, 119.5], [0, 700.0, 99.5], [0, 0, 1]])
    t = np.diag([1.0, -1, -1, 1])
    t[2, 3] = 0.6
    radius = ((xx - center[0]) ** 2 + (yy - center[1]) ** 2) / 4.5**2
    height = 0.00065 * np.maximum(0, 1 - radius) ** 1.3 if stock else 0
    noise = np.random.default_rng(seed).normal(0, 0.00001, shape)
    return {
        "rgb": np.zeros((*shape, 3), np.uint8),
        "depth": reference - height + noise,
        "reference_depth": reference,
        "surface": (xx > 10) & (xx < 230) & (yy > 10) & (yy < 190),
        "K": k,
        "T_workpiece_camera": t,
    }


def prediction(fields):
    return discover(
        [SensorView.from_fields(row) for row in fields],
        coordinate_frame="test_cad",
    )


class CompanyDiscoveryTests(unittest.TestCase):
    def test_arbitrary_locations_are_discovered_in_camera_to_cad_coordinates(
        self,
    ):
        centers = [(72, 100), (166, 67)]
        for center in centers:
            found = prediction(
                [sensor_fields(center=center, seed=s) for s in (1, 2, 3)]
            )
            self.assertEqual(len(found["candidates"]), 1)
            self.assertEqual(len(found["paths"]), 1, found["candidates"])
            expected = [
                (center[0] - 119.5) * 0.5 / 700,
                -(center[1] - 99.5) * 0.5 / 700,
                0.1,
            ]
            np.testing.assert_allclose(
                found["candidates"][0]["center_m"], expected, atol=0.0007
            )
            np.testing.assert_allclose(
                found["paths"][0]["normal"], [0, 0, 1], atol=1e-8
            )
            self.assertFalse(found["candidate_hints_used"])
            self.assertFalse(found["global_workpiece_release"])

    def test_unchanged_normal_lip_and_hole_do_not_become_excess(self):
        fields = [sensor_fields(stock=False, seed=s) for s in (1, 2)]
        for row in fields:
            row["reference_depth"][40:80, 120:150] -= 0.008
            row["depth"][40:80, 120:150] -= 0.008
            row["surface"][100:120, 120:140] = False
        found = prediction(fields)
        self.assertEqual(found["paths"], [])
        self.assertEqual(found["candidates"], [])

    def test_two_remote_regions_keep_separate_supported_paths(self):
        fields = [sensor_fields(seed=s) for s in (1, 2)]
        for index, row in enumerate(fields, 1):
            second = sensor_fields(center=(166, 67), seed=index)
            row["depth"] += second["depth"] - second["reference_depth"]
        found = prediction(fields)
        self.assertEqual(len(found["candidates"]), 2)
        self.assertEqual(len(found["paths"]), 2)
        self.assertEqual(len(found["targets"]), 4)
        for path in found["paths"]:
            points = np.array(path["nominal_xyz"])
            self.assertLess(np.linalg.norm(np.ptp(points, axis=0)), 0.005)

    def test_positive_excess_too_close_to_hole_is_held(self):
        fields = [sensor_fields(seed=s) for s in (1, 2, 3)]
        for row in fields:
            row["surface"][:, 75:80] = False
        found = prediction(fields)
        self.assertEqual(found["paths"], [])
        self.assertTrue(found["candidates"])
        self.assertTrue(
            any("near_hole" in str(row) for row in found["candidates"])
        )

    def test_normal_controls_are_discovered_off_the_fixed_camera_axes(self):
        fields = [sensor_fields(center=(120, 100), seed=s) for s in (1, 2)]
        for row in fields:
            for u, v in ((109, 100), (131, 100), (120, 89), (120, 111)):
                row["surface"][v - 2 : v + 3, u - 2 : u + 3] = False
        found = prediction(fields)
        self.assertEqual(len(found["paths"]), 1, found["candidates"])

    def test_missing_depth_is_not_filled_or_treated_as_normal(self):
        fields = [sensor_fields(seed=s) for s in (1, 2)]
        for row in fields:
            row["depth"][90:110, 60:85] = np.nan
        found = prediction(fields)
        self.assertFalse(found["paths"])
        self.assertEqual(found["missing_surface_pixels"], 1000)
        self.assertFalse(found["global_workpiece_release"])

    def test_one_view_and_negative_damage_do_not_authorize_paths(self):
        found = prediction([sensor_fields()])
        self.assertFalse(found["paths"])
        self.assertEqual(
            found["candidates"][0]["hold_reason"],
            "insufficient_independent_views",
        )
        fields = [sensor_fields(seed=s) for s in (1, 2)]
        for row in fields:
            row["depth"] = 2 * row["reference_depth"] - row["depth"]
        negative = prediction(fields)
        self.assertFalse(negative["paths"])
        self.assertGreater(negative["negative_components"], 0)

    def test_negative_damage_elsewhere_holds_positive_machining(self):
        fields = [sensor_fields(seed=s) for s in (1, 2)]
        for row in fields:
            row["depth"][55:65, 150:160] += 0.0007
        found = prediction(fields)
        self.assertTrue(found["candidates"])
        self.assertFalse(found["paths"])
        self.assertEqual(
            found["candidates"][0]["hold_reason"],
            "negative_or_registration_mismatch",
        )

    def test_no_reference_coverage_and_large_registration_bias_hold(self):
        fields = [sensor_fields(stock=False, seed=s) for s in (1, 2)]
        for row in fields:
            row["surface"][:] = False
        empty = prediction(fields)
        self.assertTrue(empty["coverage_hold"])
        self.assertEqual(empty["status"], "holds_without_path")
        fields = [sensor_fields(stock=False, seed=s) for s in (1, 2)]
        for row in fields:
            row["depth"] -= 0.0007
        biased = prediction(fields)
        self.assertTrue(biased["reference_bias_hold"])
        self.assertEqual(biased["status"], "holds_without_path")
        self.assertFalse(biased["paths"])

    def test_private_arrays_are_never_read_and_cannot_change_prediction(self):
        class WhitelistOnly(dict):
            def __getitem__(self, key):
                if key not in SENSOR_FIELDS:
                    raise AssertionError(f"Private field read: {key}")
                return super().__getitem__(key)

            def __iter__(self):
                raise AssertionError("May not iterate archive fields")

        fields = [sensor_fields(seed=s) for s in (1, 2)]
        before = prediction(fields)
        for row in fields:
            row.update(
                synthetic_process_input=object(),
                nominal_chart=object(),
                rendered_depth=object(),
                registered_points_m=object(),
                raw_anchor_pixels=object(),
                labels=object(),
                quality=object(),
            )
        after = prediction([WhitelistOnly(row) for row in fields])
        self.assertEqual(before, after)

    def test_archive_loading_is_whitelisted_and_frozen_output_is_write_once(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sensor.npz"
            row = sensor_fields()
            np.savez_compressed(
                path, **row, rendered_depth=np.array([object()])
            )
            view = SensorView.load(path)
            self.assertEqual(
                view.fingerprint(), SensorView.from_fields(row).fingerprint()
            )
            result = prediction([sensor_fields(seed=s) for s in (1, 2)])
            output = Path(directory) / "prediction.json"
            digest = freeze_prediction(output, result)
            self.assertEqual(
                hashlib.sha256(output.read_bytes()).hexdigest(), digest
            )
            self.assertEqual(json.loads(output.read_text()), result)
            with self.assertRaises(FileExistsError):
                freeze_prediction(output, result)

    def test_invalid_calibration_fails_at_boundary(self):
        row = sensor_fields()
        row["T_workpiece_camera"][0, 0] = 2
        with self.assertRaisesRegex(ValueError, "K/T"):
            SensorView.from_fields(row)


if __name__ == "__main__":
    unittest.main()
