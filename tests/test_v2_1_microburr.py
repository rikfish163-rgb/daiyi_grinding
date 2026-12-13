"""微毛刺注入、保真增强、训练分割与阈值选择的行为测试。"""

import unittest
from importlib.util import find_spec

import numpy as np

from daiyi_grinding.learned_defects import sensor_features
from daiyi_grinding.v2_1_microburr import (
    augment_stratified_chip,
    crop_multiscale_bundle,
    inject_microburrs,
    microburr_segmentation_loss,
    select_validation,
    training_sources,
)


def normal_bundle(side=256):
    """带有已知正常残差的平面扫描，所有输入均可直接比较。"""
    nominal = np.full((side, side), 0.5, np.float32)
    depth = nominal - np.float32(0.00007)
    return {
        "rgb": np.full((side, side, 3), [125, 130, 135], np.uint8),
        "depth": depth,
        "reference_depth": nominal,
        "K": np.array(
            [[800, 0, (side - 1) / 2], [0, 800, (side - 1) / 2], [0, 0, 1]],
            np.float32,
        ),
        "labels": np.zeros((side, side), np.uint8),
    }


def inject(bundle, **kwargs):
    return inject_microburrs(
        bundle["rgb"],
        bundle["depth"],
        bundle["reference_depth"],
        bundle["K"],
        **kwargs,
    )


class MicroburrInjectionTests(unittest.TestCase):
    def test_area_height_endpoints_and_scan_error_are_retained(self):
        bundle = normal_bundle()
        before = {key: value.copy() for key, value in bundle.items()}
        for pixels, height in ((5, 0.15), (27, 0.25), (60, 0.60)):
            with self.subTest(pixels=pixels, height=height):
                result = inject(
                    bundle,
                    seed=19,
                    count=1,
                    pixel_range=(pixels, pixels),
                    height_range_mm=(height, height),
                )
                selected = result.arrays["instance"] == 1
                self.assertEqual(int(selected.sum()), pixels)
                self.assertAlmostEqual(
                    float(result.arrays["residual_mm"][selected].max()),
                    height,
                    places=5,
                )
                np.testing.assert_allclose(
                    (bundle["reference_depth"] - result.arrays["depth_m"])
                    * 1000
                    - result.arrays["residual_mm"],
                    (bundle["reference_depth"] - bundle["depth"]) * 1000,
                    atol=5e-5,
                )
                np.testing.assert_array_equal(
                    result.arrays["depth_m"][~selected],
                    bundle["depth"][~selected],
                )
                self.assertTrue(
                    (result.arrays["semantic"][selected] == 2).all()
                )
        for key, value in before.items():
            np.testing.assert_array_equal(value, bundle[key])

    def test_geometry_is_reproducible_and_independent_of_rgb(self):
        bundle = normal_bundle()
        first = inject(bundle, seed=21, count=3, base_scan_source="normal_a")
        second_bundle = {
            **bundle,
            "rgb": np.full_like(bundle["rgb"], [10, 80, 220]),
        }
        second = inject(
            second_bundle, seed=21, count=3, base_scan_source="normal_b"
        )
        for key in first.arrays:
            np.testing.assert_array_equal(first.arrays[key], second.arrays[key])
        self.assertEqual(first.metadata["defects"], second.metadata["defects"])
        repeat = inject(bundle, seed=21, count=3, base_scan_source="normal_a")
        np.testing.assert_array_equal(first.rgb, repeat.rgb)
        self.assertEqual(first.metadata, repeat.metadata)
        for identity in (1, 2, 3):
            pixels = int((first.arrays["instance"] == identity).sum())
            self.assertGreaterEqual(pixels, 5)
            self.assertLessEqual(pixels, 60)

    def test_normal_control_and_invalid_pixels_keep_the_original_scan(self):
        bundle = normal_bundle()
        bundle["depth"][:20] = np.nan
        bundle["reference_depth"][:, :20] = np.nan
        bundle["depth"][30:40, 30:40] = 0
        control = inject(
            bundle, seed=2, count=0, base_scan_source="normal_group"
        )
        np.testing.assert_array_equal(control.rgb, bundle["rgb"])
        np.testing.assert_array_equal(
            control.arrays["depth_m"], bundle["depth"]
        )
        self.assertFalse(control.arrays["instance"].any())
        result = inject(
            bundle, seed=2, count=2, base_scan_source="normal_group"
        )
        self.assertEqual(
            control.metadata["base_scan_group"],
            result.metadata["base_scan_group"],
        )
        invalid = ~result.arrays["surface"]
        self.assertFalse(result.arrays["instance"][invalid].any())
        self.assertTrue(np.isnan(result.arrays["residual_mm"][invalid]).all())
        features = sensor_features(
            result.rgb,
            result.arrays["depth_m"],
            result.arrays["depth_nominal_m"],
            bundle["K"],
        )
        self.assertTrue(np.isfinite(features).all())

    def test_invalid_calibration_and_ranges_are_rejected(self):
        bundle = normal_bundle()
        for change, message in (
            ({"seed": -1}, "seed"),
            ({"count": -1}, "count"),
            ({"pixel_range": (1, 60)}, "pixel_range"),
            ({"height_range_mm": (0.6, 0.15)}, "height_range_mm"),
            ({"height_range_mm": (0.15, np.nan)}, "height_range_mm"),
        ):
            with self.subTest(change=change):
                with self.assertRaisesRegex(ValueError, message):
                    inject(bundle, **{"seed": 1, **change})
        with self.assertRaisesRegex(ValueError, "intrinsics"):
            inject({**bundle, "K": np.zeros((3, 3))}, seed=1)


class MultiScaleAndAugmentationTests(unittest.TestCase):
    def test_background_crop_uses_reference_filled_from_the_complete_view(self):
        bundle = normal_bundle(512)
        bundle["reference_depth"][64:, :] = np.nan
        bundle["reference_depth"][:, 64:] = np.nan
        crop = crop_multiscale_bundle(
            bundle,
            np.random.default_rng(0),
            crop_sizes=(256,),
            focus_probability=0,
        )
        self.assertFalse(np.isfinite(crop["reference_depth"]).any())
        features = sensor_features(
            crop["rgb"],
            crop["depth"],
            crop["reference_depth_for_features"],
            crop["K"],
        )
        self.assertTrue(np.isfinite(features).all())
        self.assertEqual(features.shape, (11, 256, 256))

    def test_microburr_native_crop_does_not_remove_five_pixel_target(self):
        bundle = normal_bundle(768)
        bundle["labels"][383, 382:387] = 2
        crop = crop_multiscale_bundle(
            bundle,
            np.random.default_rng(1),
            crop_sizes=(512,),
            focus_probability=1,
        )
        self.assertEqual(crop["source_crop_size_px"], 256)
        self.assertEqual(int((crop["labels"] == 2).sum()), 5)
        self.assertEqual(crop["labels"].shape, (256, 256))
        self.assertEqual(crop["K"][0, 0], bundle["K"][0, 0])

    def test_larger_window_scales_mask_and_camera_consistently(self):
        bundle = normal_bundle(768)
        bundle["labels"][300:332, 300:332] = 2
        crop = crop_multiscale_bundle(
            bundle,
            np.random.default_rng(1),
            crop_sizes=(512,),
            focus_probability=1,
        )
        self.assertEqual(crop["source_crop_size_px"], 512)
        self.assertEqual(int((crop["labels"] == 2).sum()), 256)
        self.assertEqual(crop["K"][0, 0], 400)
        self.assertTrue(
            np.isfinite(
                sensor_features(
                    crop["rgb"],
                    crop["depth"],
                    crop["reference_depth"],
                    crop["K"],
                )
            ).all()
        )

    def test_gentle_augmentation_keeps_a_quarter_mm_burr_positive(self):
        labels = np.zeros((256, 256), np.uint8)
        labels[100:103, 100:103] = 2
        features = np.zeros((11, 256, 256), np.float32)
        features[10] = 1
        features[3, labels == 2] = 0.25 / 6
        features[4, labels == 2] = 0.25 / 6
        original = features.copy()
        rng = np.random.default_rng(25)
        saw_rgb_dropout = False
        for _ in range(40):
            x, y = augment_stratified_chip(features, labels, rng, gentle=True)
            self.assertEqual(int((y == 2).sum()), 9)
            self.assertGreaterEqual(
                float((x[3][y == 2] * 6).min()), 0.21 - 1e-6
            )
            self.assertLessEqual(float((x[3][y == 2] * 6).max()), 0.29 + 1e-6)
            self.assertTrue(np.isfinite(x).all())
            saw_rgb_dropout |= bool(np.all(x[:3] == 0))
        self.assertTrue(saw_rgb_dropout)
        np.testing.assert_array_equal(features, original)

    def test_stratification_preserves_coarse_drift_and_micro_supervision(self):
        labels = np.zeros((256, 256), np.uint8)
        features = np.zeros((11, 256, 256), np.float32)
        features[10] = 1
        largest_shift = {False: 0.0, True: 0.0}
        for gentle in largest_shift:
            rng = np.random.default_rng(2)
            for _ in range(25):
                x, _ = augment_stratified_chip(
                    features, labels, rng, gentle=gentle
                )
                largest_shift[gentle] = max(
                    largest_shift[gentle], float(np.abs(x[3] * 6).max())
                )
        self.assertLessEqual(largest_shift[True], 0.04 + 1e-6)
        self.assertGreater(largest_shift[False], 0.30)


class SplitAndSelectionTests(unittest.TestCase):
    def test_training_sources_exclude_held_out_views_and_balance_domains(self):
        def scaled_row(split, identity, kind):
            return {
                "split": split,
                "sample_id": identity,
                "sample_kind": kind,
                "defect_kind": "normal"
                if kind == "normal_hard_negative"
                else "burr",
            }

        manifest = {
            "samples": [
                scaled_row("train", "097_train", "normal_hard_negative"),
                scaled_row("train", "p01_train", "local_fov"),
                scaled_row("val", "p07_val", "normal_hard_negative"),
                scaled_row("test", "021_test", "normal_hard_negative"),
            ]
        }
        legacy = {
            "training": [
                {"seed": 9301, "case": "casting_normal"},
                {"seed": 9401, "case": "casting_burr"},
            ],
            "validation": [{"seed": 9501, "case": "casting_normal"}],
            "test": [{"seed": 9601, "case": "casting_normal"}],
        }
        sources, weights = training_sources(manifest, legacy)
        self.assertAlmostEqual(sum(weights), 1)
        masses = {}
        for (domain, row), weight in zip(sources, weights, strict=True):
            masses[domain] = masses.get(domain, 0) + weight
            if "sample_id" in row:
                self.assertTrue(row["sample_id"].endswith("train"))
            else:
                self.assertIn(row["seed"], (9301, 9401))
        for domain, mass in {
            "scaled": 0.6,
            "legacy": 0.2,
            "micro_scaled": 0.05,
            "micro_legacy": 0.15,
        }.items():
            self.assertAlmostEqual(masses[domain], mass)

    def test_selection_rewards_micro_recovery_without_ignoring_normal_fp(self):
        def metric(macro, burr_f1, normal_fp=0):
            return {
                "macro_class_f1": macro,
                "per_kind": {"burr": {"f1": burr_f1}},
                "normal_false_positive_pixels": normal_fp,
            }

        scaled = {"0.45": metric(0.72, 0.8), "0.65": metric(0.72, 0.8)}
        legacy = {"0.45": metric(0.70, 0.6), "0.65": metric(0.70, 0.6)}
        micro = {"0.45": metric(0.4, 0.8), "0.65": metric(0.0, 0.0)}
        self.assertEqual(
            select_validation(scaled, legacy, micro)["threshold"], 0.45
        )
        scaled["0.45"]["normal_false_positive_pixels"] = 10000
        self.assertEqual(
            select_validation(scaled, legacy, micro)["threshold"], 0.65
        )


@unittest.skipUnless(find_spec("torch"), "requires optional PyTorch")
class MicroburrLossTests(unittest.TestCase):
    def test_sparse_normal_false_positive_receives_a_direct_gradient(self):
        import torch

        logits = torch.zeros((1, 3, 256, 256))
        logits[:, 0] = 8
        logits[0, 2, 128, 128] = 9
        logits.requires_grad_(True)
        labels = torch.zeros((1, 256, 256), dtype=torch.long)
        loss = microburr_segmentation_loss(logits, labels, torch.tensor([True]))
        loss.backward()
        self.assertGreater(float(logits.grad[0, 2, 128, 128]), 5e-4)

    def test_tiny_positive_has_a_direct_gradient_in_a_mixed_size_batch(self):
        import torch

        logits = torch.zeros((2, 3, 32, 32), requires_grad=True)
        labels = torch.zeros((2, 32, 32), dtype=torch.long)
        labels[0, 16, 16] = 2
        labels[1, 8:24, 8:24] = 2
        gentle = torch.tensor([True, False])
        loss = microburr_segmentation_loss(logits, labels, gentle)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertLess(float(logits.grad[0, 2, 16, 16]), -0.1)
        self.assertGreater(float(logits.grad[0, 2, 16, 15]), 0)

    def test_normal_only_chip_is_finite_and_penalizes_false_burrs(self):
        import torch

        labels = torch.zeros((1, 16, 16), dtype=torch.long)
        gentle = torch.tensor([True])
        nominal = torch.zeros((1, 3, 16, 16))
        false_burr = nominal.clone()
        false_burr[:, 2] = 3
        normal_loss = microburr_segmentation_loss(nominal, labels, gentle)
        burr_loss = microburr_segmentation_loss(false_burr, labels, gentle)
        self.assertTrue(torch.isfinite(normal_loss))
        self.assertGreater(float(burr_loss), float(normal_loss))


if __name__ == "__main__":
    unittest.main()
