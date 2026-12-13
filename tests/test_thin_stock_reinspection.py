"""Regression checks for measured pre/post registration and fair thin-stock scoring."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from daiyi_grinding.thin_stock_detector import (
    SurfaceFrame,
    align_prior,
    filtered_mask,
    load_frame,
    pair_features,
    valid_depth,
)
from daiyi_grinding.thin_stock_training import counts_at


def frame(depth, dx=0.0, fx=100.0):
    depth = np.asarray(depth, np.float32)
    k = np.array([[fx, 0, 8], [0, fx, 8], [0, 0, 1.0]])
    pose = np.eye(4)
    pose[0, 3] = dx
    rgb = np.zeros((*depth.shape, 3), np.uint8)
    return SurfaceFrame(rgb, depth, np.full_like(depth, 0.3), k, pose)


class TemporalGeometryTests(unittest.TestCase):
    def test_calibrated_reprojection_keeps_nearest_measured_point_and_color(
        self,
    ):
        z = np.full((16, 16), np.nan, np.float32)
        # A +2mm prior-camera offset moves the closer point two px and the farther one one px.
        z[8, 6] = 0.1
        z[8, 7] = 0.2
        earlier = frame(z, dx=0.002)
        earlier.rgb[8, 6] = [200, 0, 0]
        earlier.rgb[8, 7] = [0, 200, 0]
        projected, rgb = align_prior(earlier, frame(np.full_like(z, 0.3)))
        self.assertAlmostEqual(projected[8, 8], 0.1, places=6)
        self.assertEqual(valid_depth(projected).sum(), 1)
        np.testing.assert_array_equal(rgb[8, 8], [200, 0, 0])

    def test_surfaces_at_original_camera_preserve_missing_depth(self):
        z = np.full((16, 16), 0.3, np.float32)
        z[4, 3] = np.nan
        earlier = frame(z)
        depth, rgb = align_prior(earlier, frame(z))
        np.testing.assert_array_equal(depth, z)
        np.testing.assert_array_equal(rgb, earlier.rgb)
        x = pair_features(earlier, frame(z))
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(x[5, 4, 3], 0)
        self.assertEqual(x[6, 4, 3], 0)
        self.assertTrue(np.allclose(x[14:17], 0))

    def test_depth_and_extrinsics_reject_invalid_units_and_reflections(self):
        z = np.ones((16, 16), np.float32)
        base = frame(z)
        bad = base.pose.copy()
        bad[0, 0] = -1
        with self.assertRaises(ValueError):
            SurfaceFrame(base.rgb, z, z, base.K, bad)
        self.assertFalse(
            valid_depth(np.array([0.0, np.nan, 0.04, 10.0, 1000.0])).any()
        )

    def test_loading_ignores_clean_geometry_and_segmentation_truth(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            z = np.full((16, 16), 0.3, np.float32)
            example = frame(z)
            cam = dict(
                T_workpiece_from_camera=example.pose.tolist(),
                K=example.K.tolist(),
            )
            (path / "meta.json").write_text(
                json.dumps(
                    {"camera": cam, "defects": [{"kind": "test sentinel"}]}
                )
            )
            Image.fromarray(example.rgb).save(path / "rgb.png")

            def save(hidden):
                np.savez(
                    path / "arrays.npz",
                    depth_m=z,
                    depth_nominal_m=z,
                    depth_normal_reference_m=hidden,
                    residual_mm=hidden,
                    depth_ideal_m=hidden,
                    semantic=hidden,
                    source_pixel_index=hidden,
                )

            save(np.zeros_like(z))
            first = load_frame(path)
            save(np.full_like(z, np.nan))
            second = load_frame(path)
            np.testing.assert_array_equal(
                pair_features(first, first), pair_features(second, second)
            )

    def test_one_frame_all_missing_produces_no_finite_support(self):
        target = frame(np.full((16, 16), 0.3))
        empty = frame(np.full((16, 16), np.nan), dx=0.012)
        projected, _ = align_prior(empty, target)
        self.assertFalse(valid_depth(projected).any())
        x = pair_features(empty, target)
        self.assertTrue(np.isfinite(x).all())
        self.assertFalse(x[6].any())


class StockScoringTests(unittest.TestCase):
    def test_component_counts_are_identical_to_published_mask_at_each_area(
        self,
    ):
        prob = np.zeros((32, 32), np.float32)
        prob[2:7, 2:7] = 0.9
        prob[20, 20] = 0.95
        truth = np.zeros((32, 32), np.uint8)
        truth[2:5, 2:6] = 1
        truth[20, 20] = 5
        truth[23, 23] = 2
        areas = [1, 4, 30]
        for area, (tp, pred, pos) in zip(
            areas, counts_at(prob, truth, 0.6, areas), strict=True
        ):
            mask = filtered_mask(prob, 0.6, area)
            self.assertEqual(
                (tp, pred, pos),
                (int((mask & (truth > 0)).sum()), int(mask.sum()), 14),
            )

    def test_no_prediction_counts_all_foreground_as_missed(self):
        truth = np.array([[1, 2], [5, 0]], np.uint8)
        self.assertEqual(
            counts_at(np.zeros_like(truth, float), truth, 0.6, [1, 20]),
            [(0, 0, 3), (0, 0, 3)],
        )

    def test_public_budget_replay_uses_budget_threshold_and_primary_denominator(
        self,
    ):
        from daiyi_grinding.thin_stock_fusion_eval import score_budgets

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = np.zeros((21, 8, 8), np.int8)
            data[-1, 2:4, 2:4] = 5
            cache = root / "cache.npy"
            np.save(cache, data)
            probability = np.zeros((8, 8), np.float32)
            probability[2:4, 2:4] = 0.7
            maps = {}
            for mode in ("single", "views", "repeat", "repeat_views"):
                file = root / (mode + ".npy")
                np.save(file, probability)
                maps[mode] = {"file": str(file)}
            row = dict(
                sample_id="part_thin",
                case_id="part",
                geometry_id="same_geometry",
                source="independent",
                state="thin_stock",
                family="heldout",
                view_id="view",
                regime="independent_noise",
                repositioned=False,
                eligible=True,
                cache=str(cache),
                maps=maps,
            )
            (root / "index.json").write_text(
                json.dumps({"model_sha256": "frozen", "records": [row]})
            )
            budgets = {
                "one_exposure_singleview": {
                    "mode": "single",
                    "threshold": 0.65,
                    "min_area": 1,
                },
                "one_exposure_multiview": {
                    "mode": "views",
                    "threshold": 0.65,
                    "min_area": 1,
                },
                "three_exposures_singleview": {
                    "mode": "repeat",
                    "threshold": 0.8,
                    "min_area": 1,
                },
                "three_exposures_multiview": {
                    "mode": "repeat_views",
                    "threshold": 0.8,
                    "min_area": 1,
                },
            }
            policy = root / "policy.json"
            policy.write_text(
                json.dumps(
                    {
                        "model_sha256": "frozen",
                        "budgets": budgets,
                        "rankings": {
                            "independent/single": {
                                "mode": "single",
                                "threshold": 0.8,
                                "min_area": 1,
                            }
                        },
                    }
                )
            )
            output = root / "scored"
            score_budgets(root, policy, output)
            for name in budgets:
                score = json.loads((output / name / "scores.json").read_text())
                group = score["groups"]["independent/heldout/thin_stock"]
                self.assertEqual(
                    (group["views"], group["pixels"], group["positive"]),
                    (1, 64, 4),
                )
                self.assertEqual(
                    group["tp"], 4 if name.startswith("one_") else 0
                )


class ProbabilityMapIdentityTests(unittest.TestCase):
    def test_normal_and_no_process_maps_do_not_overwrite_each_other(self):
        try:
            import torch  # noqa: F401
        except ModuleNotFoundError:
            self.skipTest(
                "Probability-map preparation uses the optional torch runtime"
            )
        from unittest.mock import patch

        from daiyi_grinding.learned_defects import file_sha256
        from daiyi_grinding.thin_stock_detector import FEATURES
        from daiyi_grinding.thin_stock_fusion_eval import (
            prepare,
            validate_map_paths,
        )

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / "cache"
            cache.mkdir()
            image = frame(np.full((16, 16), 0.3, np.float32))

            def store(path, red):
                rgb = image.rgb.copy()
                rgb[0, 0, 0] = red
                np.savez(
                    path,
                    rgb=rgb,
                    depth_m=image.depth,
                    depth_nominal_m=image.nominal,
                    K=image.K,
                    T_workpiece_from_camera=image.pose,
                )

            before = root / "pre.npz"
            normal_before = root / "normal_before.npz"
            current = root / "current.npz"
            store(before, 1)
            store(normal_before, 2)
            store(current, 3)
            data = root / "features.npy"
            np.save(data, np.zeros((21, 16, 16), np.int8))
            records = []
            for state, prior in (
                ("normal", before),
                ("normal_repeat", normal_before),
            ):
                records.append(
                    dict(
                        sample_id="case_" + state,
                        case_id="case",
                        geometry_id="same_geometry",
                        view_id="view",
                        state=state,
                        family="p07",
                        split="val",
                        regime="fixed",
                        source="independent",
                        before=str(prior),
                        current=str(current),
                        label="unused.png",
                        cache=str(data),
                        eligible=True,
                        repositioned=False,
                    )
                )
            index = cache / "index.jsonl"
            index.write_text("".join(json.dumps(row) + "\n" for row in records))
            (cache / "receipt.json").write_text(
                json.dumps(
                    {
                        "split": "val",
                        "planned": 2,
                        "completed": 2,
                        "feature_names": list(FEATURES),
                        "index_sha256": file_sha256(index),
                    }
                )
            )
            checkpoint = root / "model.pt"
            checkpoint.write_bytes(b"map-writer-test")
            (root / "frozen.json").write_text(
                json.dumps(
                    {"completed": True, "model_sha256": file_sha256(checkpoint)}
                )
            )
            repeated = []
            for shot in (1, 2):
                capture = root / f"capture_{shot}.npz"
                store(capture, shot + 3)
                file = root / f"repeat_{shot}.json"
                file.write_text(
                    json.dumps(
                        {
                            "failed": {},
                            "records": [dict(records[0], current=str(capture))],
                        }
                    )
                )
                repeated.append(file)

            class Detector:
                model = None
                post_only = False

                def probabilities(self, prior, current):
                    value = 0.9 if prior.rgb[0, 0, 0] == 1 else 0.1
                    return np.full(current.depth.shape, value, np.float32), {
                        "eligible": True
                    }

            def probabilities(model, device, rows, **kwargs):
                for row in rows:
                    value = 0.9 if row["state"] == "normal" else 0.1
                    yield (
                        row,
                        np.full((16, 16), value, np.float32),
                        np.zeros((16, 16), np.int8),
                    )

            output = root / "maps"
            with (
                patch(
                    "daiyi_grinding.thin_stock_fusion_eval.ThinStockDetector",
                    return_value=Detector(),
                ),
                patch(
                    "daiyi_grinding.thin_stock_fusion_eval._probability_batches",
                    side_effect=probabilities,
                ),
            ):
                prepare(cache, "val", checkpoint, repeated, output, "cpu")
            saved = json.loads((output / "index.json").read_text())["records"]
            for row in saved:
                expected = 0.9 if row["state"] == "normal" else 0.1
                for prediction in row["maps"].values():
                    np.testing.assert_allclose(
                        np.load(prediction["file"]), expected, atol=1e-6
                    )
            saved[1]["maps"]["views"]["file"] = saved[0]["maps"][
                "repeat_views"
            ]["file"]
            with self.assertRaisesRegex(ValueError, "different acquisition"):
                validate_map_paths(saved)


class LatePriorTests(unittest.TestCase):
    def test_late_pair_keeps_identity_and_rejects_reused_or_different_geometry(
        self,
    ):
        from daiyi_grinding.thin_stock_late import late_rows

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pre = root / "part_pre"
            rough = root / "part_rough_residual"
            pre.mkdir()
            rough.mkdir()
            current = root / "current.npz"
            prior = root / "separate_prior.npz"
            prior.touch()
            row = dict(
                sample_id="part_view_normal",
                case_id="part",
                geometry_id="parent",
                state="normal",
                split="val",
                family="p07",
                view_id="view",
                regime="fixed",
                current=str(current),
                label="label.png",
                before=str(pre),
                repositioned=False,
                capture_seed=100,
            )
            first = root / "current_index.json"
            second = root / "prior_index.json"
            first.write_text(json.dumps({"failed": {}, "records": [row]}))
            earlier = dict(
                row, state="thin_stock", current=str(prior), capture_seed=101
            )
            second.write_text(json.dumps({"failed": {}, "records": [earlier]}))
            pairs = late_rows(first, "val", "variable", second)
            self.assertEqual(
                [p["before"] for p in pairs], [str(rough), str(prior)]
            )
            self.assertTrue(
                all(
                    p["geometry_id"] == "parent" and p["state"] == "normal"
                    for p in pairs
                )
            )
            for changes in (
                {"capture_seed": 100},
                {"geometry_id": "different"},
            ):
                second.write_text(
                    json.dumps(
                        {"failed": {}, "records": [dict(earlier, **changes)]}
                    )
                )
                with self.assertRaisesRegex(ValueError, "separate capture"):
                    late_rows(first, "val", "variable", second)


class MultiViewAndHeightTests(unittest.TestCase):
    def test_occluded_point_and_missing_ray_do_not_vote(self):
        from daiyi_grinding.thin_stock_fusion import fuse_measured

        z = np.full((16, 16), 0.3, np.float32)
        z[2, 2] = np.nan
        other = z.copy()
        other[5, 5] = 0.1
        p = np.full(z.shape, 0.2, np.float32)
        e = np.ones_like(p)
        merged, _ = fuse_measured(frame(z), p, [(frame(other), e, True)])
        self.assertAlmostEqual(merged[5, 5], 0.2, places=6)
        self.assertAlmostEqual(merged[4, 4], 0.6, places=6)
        self.assertEqual(merged[2, 2], 0)

    def test_mismatched_identity_or_reused_measurement_is_rejected(self):
        from dataclasses import replace

        from daiyi_grinding.thin_stock_fusion import register_exposure

        first = replace(frame(np.ones((16, 16), np.float32)), instance="A")
        with self.assertRaisesRegex(ValueError, "different workpiece"):
            align_prior(first, replace(first, instance="B"))
        seen = set()
        register_exposure(first, seen)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            register_exposure(replace(first, depth=first.depth.copy()), seen)

    def test_candidate_cloud_reprojects_only_measured_pixels(self):
        from daiyi_grinding.thin_stock_detector import candidate_points

        z = np.full((16, 16), 0.3, np.float32)
        z[0, 0] = np.nan
        f = frame(z, dx=0.01)
        mask = np.zeros(z.shape, bool)
        mask[[0, 6], [0, 9]] = True
        result = candidate_points(f, mask)
        np.testing.assert_array_equal(result["source_pixels_rc"], [[6, 9]])
        np.testing.assert_allclose(
            result["workpiece_points_m"], [[0.013, -0.006, 0.3]], atol=1e-7
        )

    def test_rigid_reference_bias_removal_preserves_a_small_remaining_bump(
        self,
    ):
        from daiyi_grinding.thin_stock_height import estimate_height

        n = 72
        nominal = np.full((n, n), 0.3, np.float32)
        z = nominal.copy() - 0.0004
        z[28:43, 29:44] -= 0.00012
        k = np.array([[400, 0, 36], [0, 400, 36], [0, 0, 1.0]])
        obs = estimate_height(z, nominal, k)
        self.assertTrue(obs.usable[35, 35])
        self.assertAlmostEqual(obs.height_mm[35, 35], 0.12, delta=0.006)
        self.assertAlmostEqual(obs.height_mm[15, 15], 0.0, delta=0.006)

    def test_sloped_facets_with_optical_bias_do_not_create_stock(
        self,
    ):
        from daiyi_grinding.thin_stock_height import height_evidence
        from daiyi_grinding.thin_stock_station import stress_reference

        n, width = 96, 14
        y, x = np.indices((n, n), dtype=np.float32)
        rx, ry = (x - n / 2) / 180, (y - n / 2) / 180
        nominal = np.full((n, n), 0.5, np.float32)
        edge = n - width
        nominal[:, edge:] = 1 / (
            2 + 3 * (rx[:, edge:] - rx[:, edge : edge + 1]) + 0.5 * ry[:, edge:]
        )
        nominal[:width] = 1 / (2 + 3 * (ry[:width] - ry[width]) + rx[:width])
        k = np.array([[180, 0, n / 2], [0, 180, n / 2], [0, 0, 1.0]])

        def observation(depth):
            return SurfaceFrame(
                np.zeros((n, n, 3), np.uint8),
                depth,
                nominal,
                k,
                np.eye(4),
            )

        normal = stress_reference(observation(nominal))
        probability, height = height_evidence(normal, normal)
        self.assertFalse(((probability >= 0.5) & height.stable_reference).any())
        before = nominal.copy()
        before[35:51, 35:51] -= 0.0012
        after = nominal.copy()
        after[35:51, 35:51] -= 0.00016
        probability, height = height_evidence(
            stress_reference(observation(before)),
            stress_reference(observation(after)),
        )
        self.assertGreater(probability[42, 42], 0.5)
        self.assertAlmostEqual(height.height_mm[42, 42], 0.16, delta=0.01)

    def test_completely_removed_footprint_does_not_trigger_height_branch(self):
        from daiyi_grinding.thin_stock_height import (
            height_evidence,
            height_mask,
        )

        z = np.full((48, 48), 0.3, np.float32)
        before = z.copy()
        before[18:30, 16:32] -= 0.0012
        prob, _ = height_evidence(frame(before), frame(z))
        self.assertFalse(height_mask(prob).any())
        after = z.copy()
        after[18:30, 16:32] -= 0.00015
        prob, _ = height_evidence(frame(before), frame(after))
        self.assertTrue(height_mask(prob)[24, 23])

    def test_insufficient_reference_remains_unmeasurable(self):
        from daiyi_grinding.thin_stock_height import estimate_height

        z = np.full((32, 32), np.nan, np.float32)
        z[11:14, 11:14] = 0.3
        value = estimate_height(z, z, frame(z).K)
        self.assertFalse(value.usable.any())


class HeightVariationAndCoverageTests(unittest.TestCase):
    def test_variable_caps_preserve_substrate_and_decrease_actual_closed_volume(
        self,
    ):
        import trimesh

        from daiyi_grinding.thin_stock_variation import vary_stock

        meshes = []
        instances = []
        for n in range(3):
            piece = trimesh.creation.box(extents=[0.003, 0.003, 0.00108])
            piece.vertices += np.array([n * 0.008, 0, 0.00046])
            meshes.append(piece)
            instances.extend([n + 1] * len(piece.faces))
        mesh = trimesh.util.concatenate(meshes)
        pre = dict(
            vertices_m=mesh.vertices,
            faces=mesh.faces,
            face_instance=np.array(instances),
            face_semantic=np.array(instances),
            residual_mm=mesh.vertices[:, 2] * 1000,
        )
        thin_v = mesh.vertices.copy()
        thin_v[:, 2] = np.minimum(thin_v[:, 2], 0.00016)
        thin = dict(pre, vertices_m=thin_v, residual_mm=thin_v[:, 2] * 1000)
        out, proof = vary_stock(pre, thin, [0.055, 0.09, 0.20])
        np.testing.assert_array_equal(
            out["vertices_m"][mesh.vertices[:, 2] < 0],
            mesh.vertices[mesh.vertices[:, 2] < 0],
        )
        for i, target in enumerate([0.055, 0.09, 0.20], 1):
            self.assertAlmostEqual(
                proof[str(i)]["actual_peak_mm"], target, places=9
            )
            self.assertLess(
                proof[str(i)]["post_volume_mm3"],
                proof[str(i)]["pre_volume_mm3"],
            )
            self.assertGreater(proof[str(i)]["post_volume_mm3"], 0)

    def test_secondary_confirmation_requires_a_distinct_viewpoint(self):
        from daiyi_grinding.thin_stock_height import corroborated_masks

        z = np.full((32, 32), 0.3, np.float32)
        f = frame(z)
        p = np.ones_like(z)
        duplicated = corroborated_masks([([f, f], [p, p], [True, True])])
        self.assertFalse(any(m.any() for m in duplicated))
        other = frame(z, dx=0.001)
        confirmed = corroborated_masks([([f, other], [p, p], [True, True])])
        self.assertTrue(all(m[12, 12] for m in confirmed))
        hidden = corroborated_masks(
            [([f, frame(z - 0.1, dx=0.001)], [p, p], [True, True])]
        )
        self.assertFalse(any(m.any() for m in hidden))

    def test_native_pixel_counts_include_invisible_stock_and_false_predictions(
        self,
    ):
        from collections import Counter

        from daiyi_grinding.thin_stock_station import _add

        truth = np.zeros((10, 10), bool)
        prediction = truth.copy()
        prediction[3:5, 2] = True
        c = Counter()
        _add(c, truth, prediction)
        self.assertEqual(
            (c["views"], c["visible_views"], c["alarmed_views"], c["fp"]),
            (1, 0, 1, 2),
        )
        _add(c, prediction, truth)
        self.assertEqual(
            (c["positive"], c["fn"], c["tp"], c["pixels"]), (2, 2, 0, 200)
        )


if __name__ == "__main__":
    unittest.main()
