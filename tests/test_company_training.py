"""Independent-family split and denominator regressions for offline learning."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from daiyi_grinding.company_evaluation import (
    COMPANY_FAMILIES,
    ResidualBaseline,
    audit_family_split,
    audit_input_observations,
    class_prediction,
    evaluate_rows,
    generated_kind_counts,
    load_split_rows,
    observation_status,
    predicted_root_points,
    root_counts,
    visible_root_truth,
    workpiece_from_camera,
)
from daiyi_grinding.company_training import (
    completed_source_receipt,
    selected_training_receipt,
)
from daiyi_grinding.learned_defects import file_sha256, sensor_features
from daiyi_grinding.scaled_training import load_scaled_bundle


class EmptyDetector:
    threshold = 0.60

    def probabilities(self, rgb, depth, reference_depth, intrinsics):
        assert rgb.shape[:2] == depth.shape == reference_depth.shape
        assert intrinsics.shape == (3, 3)
        values = np.zeros((3, *depth.shape), np.float32)
        values[0] = 1
        return values


def write_bundle(root, family, split, seed, *, normal=False, cad=None):
    sample_id = f"{family}_{seed}_{'normal' if normal else 'defect'}"
    folder = root / sample_id
    folder.mkdir()
    semantic = np.full((8, 8), 3, np.uint8)
    if not normal:
        semantic[2:5, 2:7] = 1
    depth = np.ones((8, 8), np.float32)
    np.savez_compressed(
        folder / "arrays.npz",
        depth_m=depth,
        depth_nominal_m=depth,
        semantic=semantic,
        residual_mm=np.zeros_like(depth),
    )
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(folder / "rgb.png")
    meta = {
        "workpiece_id": family,
        "split": split,
        "cad_sha256": cad or family,
        "camera": {
            "K": [[1000, 0, 3], [0, 1000, 3], [0, 0, 1]],
            "T_camera_workpiece": np.eye(4).tolist(),
        },
    }
    (folder / "meta.json").write_text(json.dumps(meta))
    if not normal:
        points = np.column_stack(
            (np.linspace(-0.001, 0.003, 5), np.zeros(5), np.ones(5))
        )
        np.savez_compressed(
            folder / "roots.npz",
            root_points_m=points,
            root_offsets=np.array([0, 5]),
            frame="workpiece",
        )
    return {
        "sample_id": sample_id,
        "directory": sample_id,
        "workpiece_id": family,
        "split": split,
        "seed": seed,
        "sample_kind": "normal_hard_negative" if normal else "local_fov",
        "defect_kind": "normal" if normal else "flash",
        "regime": "nominal_clean",
    }


class CompanySplitTests(unittest.TestCase):
    def test_interrupted_or_unselected_checkpoint_is_not_formal_completion(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "model.pt"
            checkpoint.write_bytes(b"selected model")
            with self.assertRaisesRegex(
                ValueError, "completed training receipt"
            ):
                selected_training_receipt(checkpoint)
            receipt = {
                "trained": True,
                "checkpoint_sha256": file_sha256(checkpoint),
            }
            (root / "training_receipt.json").write_text(json.dumps(receipt))
            self.assertTrue(selected_training_receipt(checkpoint)["trained"])
            checkpoint.write_bytes(b"later unselected model")
            with self.assertRaisesRegex(
                ValueError, "validation-selected model"
            ):
                selected_training_receipt(checkpoint)

    def test_incomplete_or_unaudited_production_cannot_become_final_training(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = {
                "schema": "daiyi-company-paired-dataset-v1",
                "complete": False,
                "total_samples": 3,
            }
            (root / "manifest.json").write_text(json.dumps(manifest))
            splits = {"train": [1], "val": [2], "test": [3]}
            with self.assertRaisesRegex(ValueError, "completed production"):
                completed_source_receipt(root, splits)
            manifest["complete"] = True
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "dataset audit"):
                completed_source_receipt(root, splits)
            (root / "audit.json").write_text(
                json.dumps(
                    {"passed": True, "record_files_checked": 2, "mode": "full"}
                )
            )
            with self.assertRaisesRegex(ValueError, "cover this complete"):
                completed_source_receipt(root, splits)
            (root / "plan.json").write_text("{}")
            (root / "audit.json").write_text(
                json.dumps(
                    {
                        "passed": True,
                        "record_files_checked": 3,
                        "mode": "full",
                        "manifest_sha256": file_sha256(root / "manifest.json"),
                        "plan_sha256": file_sha256(root / "plan.json"),
                    }
                )
            )
            self.assertTrue(completed_source_receipt(root, splits)["complete"])
            manifest["new_generation"] = True
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "bound to this manifest"):
                completed_source_receipt(root, splits)

    def test_only_atomic_completed_case_manifests_enter_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, family in (
                ("train", "p01"),
                ("val", "p07"),
                ("test", "021"),
            ):
                row = write_bundle(root, family, split, 1)
                case = root / "cases" / family
                case.mkdir(parents=True)
                (case / "manifest.json").write_text(
                    json.dumps({"samples": [row]})
                )
            pending = root / "cases" / "pending"
            pending.mkdir()
            (pending / "manifest.json.tmp").write_text("{partial")
            splits, provenance = load_split_rows(root)
            self.assertEqual([len(rows) for rows in splits.values()], [1, 1, 1])
            self.assertEqual(len(provenance["index_files"]), 3)

    def test_jsonl_indices_and_strict_complete_family_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split_index, (split, families) in enumerate(
                COMPANY_FAMILIES.items()
            ):
                rows = [
                    write_bundle(
                        root, family, split, split_index * 100 + index + 1
                    )
                    for index, family in enumerate(sorted(families))
                ]
                (root / f"{split}.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in rows)
                )
            splits, provenance = load_split_rows(root)
            audit = audit_family_split(root, splits)
            self.assertTrue(audit["passed"])
            self.assertFalse(audit["test_labels_read_for_audit"])
            self.assertEqual(
                audit["splits"]["test"]["families"], ["021", "s03"]
            )
            self.assertEqual(len(provenance["index_files"]), 3)

    def test_company_splits_reject_reused_numeric_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits = {
                split: [
                    write_bundle(root, family, split, index + 1)
                    for index, family in enumerate(sorted(families))
                ]
                for split, families in COMPANY_FAMILIES.items()
            }
            with self.assertRaisesRegex(ValueError, "numeric seeds"):
                audit_family_split(root, splits)

    def test_renamed_shared_cad_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits = {
                "train": [write_bundle(root, "p01", "train", 1, cad="same")],
                "val": [write_bundle(root, "p07", "val", 2, cad="same")],
                "test": [write_bundle(root, "021", "test", 3)],
            }
            with self.assertRaisesRegex(ValueError, "cad"):
                audit_family_split(root, splits, strict_company=False)

    def test_pose_or_intermediate_from_training_mother_cannot_enter_val(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits = {
                "train": [write_bundle(root, "p01", "train", 1)],
                "val": [write_bundle(root, "p01", "val", 2)],
                "test": [write_bundle(root, "021", "test", 3)],
            }
            with self.assertRaisesRegex(ValueError, "mother"):
                audit_family_split(root, splits, strict_company=False)

    def test_distinct_variant_cads_from_same_photo_family_cannot_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            training = write_bundle(root, "s01v001", "train", 1)
            validation = write_bundle(root, "s01v002", "val", 2)
            training["nominal_workpiece_id"] = "s01"
            validation["nominal_workpiece_id"] = "s01"
            splits = {
                "train": [training],
                "val": [validation],
                "test": [write_bundle(root, "s03", "test", 3)],
            }
            with self.assertRaisesRegex(ValueError, "family"):
                audit_family_split(root, splits, strict_company=False)

    def test_declared_source_group_rejects_renaming_of_nominal_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            training = write_bundle(root, "s01v001", "train", 1)
            validation = write_bundle(root, "renamed", "val", 2)
            training["source_family_id"] = "same-photo-family"
            validation["source_family_id"] = "same-photo-family"
            with self.assertRaisesRegex(ValueError, "source_family"):
                audit_family_split(
                    root,
                    {"train": [training], "val": [validation]},
                    strict_company=False,
                )

    def test_duplicate_index_entry_and_incomplete_indices_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = write_bundle(root, "097", "train", 1)
            with self.assertRaisesRegex(ValueError, "duplicate sample"):
                audit_family_split(
                    root, {"train": [row, row]}, strict_company=False
                )
            with self.assertRaisesRegex(ValueError, "No completed"):
                load_split_rows(root)


class CompanyScoringTests(unittest.TestCase):
    def test_generated_kind_recall_counts_any_head_and_no_other_kind_false_positives(
        self,
    ):
        semantic = np.array([[1, 2, 5, 1, 2, 5, 0]], np.uint8)
        labels = np.array([[1, 2, 1, 1, 2, 1, 0]], np.uint8)
        prediction = np.array([[2, 1, 0, 0, 0, 2, 2]], np.uint8)
        counts = generated_kind_counts(semantic, labels, prediction, "flash")
        for kind in ("flash", "burr", "casting_root"):
            self.assertEqual(counts[f"{kind}_truth_pixels"], 2)
            self.assertEqual(counts[f"{kind}_recalled_pixels"], 1)
        self.assertFalse(any("fp" in key for key in counts))

    def test_generated_kind_scoring_separates_merged_head_and_preserves_normal_denominator(
        self,
    ):
        class FullDetector(EmptyDetector):
            def probabilities(self, *args):
                return super().probabilities(*args)[[1, 0, 2]]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                write_bundle(root, "021", "test", 1),
                write_bundle(root, "021", "test", 2, normal=True),
            ]
            folder = root / rows[0]["directory"]
            with np.load(folder / "arrays.npz") as data:
                arrays = {key: data[key] for key in data.files}
            arrays["semantic"][3, 2:7] = 2
            arrays["semantic"][4, 2:7] = 5
            np.savez_compressed(folder / "arrays.npz", **arrays)
            metrics = evaluate_rows(
                FullDetector(),
                root,
                rows,
                score_roots=False,
                score_generated_kinds=True,
            )["0.6"]["all"]
            generated = metrics["generated_kind_foreground_recall"]
            for kind in ("flash", "burr", "casting_root"):
                self.assertEqual(generated[kind]["true_foreground_pixels"], 5)
                self.assertEqual(
                    generated[kind]["predicted_any_foreground_on_true_pixels"],
                    5,
                )
                self.assertEqual(generated[kind]["recall"], 1)
            self.assertEqual(metrics["per_kind"]["burr"]["f1"], 0)
            self.assertEqual(
                sum(v["true_foreground_pixels"] for v in generated.values()),
                metrics["foreground"]["tp"] + metrics["foreground"]["fn"],
            )
            self.assertEqual(metrics["normal_views"], 1)
            self.assertEqual(metrics["normal_false_positive_views"], 1)
            self.assertEqual(metrics["normal_pixels"], 64)

    def test_reference_gate_boundary_uses_input_only_and_online_still_reacquires(
        self,
    ):
        observed = np.ones((20, 100), np.float32)
        nominal = np.full_like(observed, np.nan)
        nominal.ravel()[:9] = 1
        self.assertFalse(observation_status(observed, nominal)["eligible"])
        intrinsics = np.array([[1000, 0, 50], [0, 1000, 10], [0, 0, 1]])
        rgb = np.zeros((*observed.shape, 3), np.uint8)
        with self.assertRaisesRegex(ValueError, "Too few valid"):
            sensor_features(rgb, observed, nominal, intrinsics)
        nominal.ravel()[9] = 1
        self.assertTrue(observation_status(observed, nominal)["eligible"])
        features = sensor_features(rgb, observed, nominal, intrinsics)
        self.assertEqual(features.shape, (11, 20, 100))
        self.assertTrue(np.isfinite(features).all())
        near_reference = np.full_like(observed, 0.03)
        status = observation_status(observed, near_reference)
        self.assertFalse(status["eligible"])
        self.assertEqual(status["reference_finite_pixels"], observed.size)
        self.assertEqual(
            status["reference_below_model_range_pixels"], observed.size
        )
        self.assertEqual(
            status["abstention_reason"], "cad_reference_outside_model_range"
        )
        empty = np.full((8, 8), np.nan, np.float32)
        with self.assertRaisesRegex(ValueError, "Too few valid"):
            sensor_features(
                np.zeros((8, 8, 3), np.uint8),
                observed[:8, :8],
                empty,
                np.eye(3),
            )

    def test_input_audit_does_not_open_poisoned_target_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = {}
            for split, family in (
                ("train", "097"),
                ("val", "p07"),
                ("test", "s03"),
            ):
                folder = root / family
                folder.mkdir()
                depth = np.ones((8, 8), np.float32)
                nominal = (
                    depth if split != "test" else np.full_like(depth, np.nan)
                )
                np.savez_compressed(
                    folder / "arrays.npz",
                    depth_m=depth,
                    depth_nominal_m=nominal,
                    semantic=np.array([object()]),
                )
                rows[split] = [
                    {
                        "sample_id": family,
                        "directory": family,
                        "split": split,
                        "workpiece_id": family,
                    }
                ]
            audit = audit_input_observations(
                root,
                rows,
                {"rows_sha256": "fixed"},
                root / "audit.json",
                workers=2,
            )
            self.assertFalse(audit["target_arrays_read"])
            self.assertEqual(
                audit["summary"]["test"]["empty_reference_views"], 1
            )
            self.assertEqual(
                audit["summary"]["test"]["empty_observation_views"], 0
            )

    def test_reference_abstention_keeps_positive_normal_and_root_denominators(
        self,
    ):
        class MustAbstain(EmptyDetector):
            def probabilities(self, *args):
                raise AssertionError(
                    "An unqualified view must not enter the model"
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                write_bundle(root, "021", "test", 1),
                write_bundle(root, "021", "test", 2, normal=True),
            ]
            for row in rows:
                folder = root / row["directory"]
                with np.load(folder / "arrays.npz") as data:
                    arrays = {k: data[k] for k in data.files}
                arrays["depth_normal_reference_m"] = arrays[
                    "depth_nominal_m"
                ].copy()
                arrays["depth_nominal_m"][:] = np.nan
                np.savez_compressed(folder / "arrays.npz", **arrays)
                meta = json.loads((folder / "meta.json").read_text())
                meta["dataset_schema"] = "daiyi-company-paired-dataset-v1"
                (folder / "meta.json").write_text(json.dumps(meta))
            result = evaluate_rows(MustAbstain(), root, rows)["0.6"]["all"]
            self.assertEqual(result["views"], 2)
            self.assertEqual(result["pixels"], 128)
            self.assertEqual(result["abstained_views"], 2)
            self.assertEqual(result["abstained_positive_views"], 1)
            self.assertEqual(result["abstained_normal_views"], 1)
            self.assertEqual(result["normal_views"], 1)
            self.assertEqual(result["normal_pixels"], 64)
            self.assertEqual(result["foreground"]["fn"], 15)
            self.assertGreater(result["root"]["truth_points"], 0)
            self.assertEqual(result["root"]["recall"], 0)

    def test_new_explicit_camera_direction_and_instantiated_visibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = write_bundle(root, "s03", "test", 1)
            folder = root / row["directory"]
            meta = json.loads((folder / "meta.json").read_text())
            transform = np.eye(4)
            transform[:3, 3] = [0.01, 0.02, 0]
            inverse = np.linalg.inv(transform)
            meta["camera"].update(
                {
                    "T_workpiece_from_camera": transform.tolist(),
                    "T_camera_from_workpiece": inverse.tolist(),
                    "T_camera_workpiece": inverse.tolist(),
                    "transform_convention": "T_A_from_B",
                }
            )
            meta["dataset_schema"] = "daiyi-company-paired-dataset-v1"
            (folder / "meta.json").write_text(json.dumps(meta))
            with np.load(folder / "arrays.npz") as data:
                arrays = {k: data[k] for k in data.files}
            arrays["depth_normal_reference_m"] = arrays[
                "depth_nominal_m"
            ].copy()
            # Registered parent CAD can disagree by >3 mm with the instantiated
            # shape. That is prediction error, not a reason to hide truth roots.
            arrays["depth_nominal_m"] += 0.01
            np.savez_compressed(folder / "arrays.npz", **arrays)
            with np.load(folder / "roots.npz") as data:
                points = data["root_points_m"] + transform[:3, 3]
            np.savez_compressed(
                folder / "roots.npz",
                root_points_m=points,
                root_offsets=[0, len(points)],
                frame="workpiece",
            )
            item = load_scaled_bundle(root, row)
            truth, raw = visible_root_truth(root, row, item, meta)
            self.assertEqual(len(truth), raw)
            self.assertGreater(raw, 0)
            mask = np.zeros((8, 8), np.uint8)
            mask[3, 3] = 1
            predicted = predicted_root_points(
                mask,
                np.ones((8, 8)),
                item["K"],
                workpiece_from_camera(meta["camera"]),
            )
            np.testing.assert_allclose(predicted, [[0.01, 0.02, 1]])

    def test_empty_prediction_retains_positive_and_root_denominators(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                write_bundle(root, "021", "test", 1),
                write_bundle(root, "021", "test", 2, normal=True),
            ]
            result = evaluate_rows(EmptyDetector(), root, rows)["0.6"]
            all_metrics = result["all"]
            self.assertEqual(all_metrics["pixels"], 128)
            self.assertEqual(all_metrics["foreground"]["fn"], 15)
            self.assertEqual(all_metrics["foreground"]["f1"], 0.0)
            self.assertEqual(all_metrics["empty_prediction_views"], 2)
            self.assertEqual(all_metrics["empty_positive_prediction_views"], 1)
            self.assertEqual(all_metrics["normal_views"], 1)
            self.assertEqual(all_metrics["normal_pixels"], 64)
            self.assertGreater(all_metrics["root"]["truth_points"], 0)
            self.assertEqual(all_metrics["root"]["recall"], 0)
            self.assertEqual(all_metrics["root"]["f1"], 0)
            self.assertEqual(
                all_metrics["root"]["truth_distance_capped_mean_mm"], 30
            )
            self.assertEqual(
                all_metrics["root"]["empty_prediction_with_truth_views"], 1
            )
            self.assertEqual(
                result["family:021"]["confusion"], all_metrics["confusion"]
            )
            json.dumps(result, allow_nan=False)

    def test_all_normal_empty_predictions_have_undefined_foreground_f1(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = write_bundle(root, "s03", "test", 1, normal=True)
            metrics = evaluate_rows(EmptyDetector(), root, [row])["0.6"]["all"]
            self.assertIsNone(metrics["foreground"]["f1"])
            self.assertIsNone(metrics["root"]["f1"])
            self.assertEqual(metrics["normal_false_positive_view_rate"], 0)

    def test_variant_metrics_aggregate_under_declared_nominal_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                write_bundle(root, "s03v001", "test", 1, normal=True),
                write_bundle(root, "s03v002", "test", 2, normal=True),
            ]
            for row in rows:
                row["nominal_workpiece_id"] = "s03"
                row["draft_direction"] = [0.0, 1.0, 0.0]
            result = evaluate_rows(EmptyDetector(), root, rows)["0.6"]
            self.assertEqual(result["family:s03"]["views"], 2)
            self.assertEqual(result["workpiece:s03v001"]["views"], 1)
            self.assertEqual(
                result["family:s03/draft:(0.0, 1.0, 0.0)"]["views"], 2
            )

    def test_normal_fp_uses_all_normal_views_and_separate_surface_denominator(
        self,
    ):
        class FullDetector(EmptyDetector):
            def probabilities(self, rgb, depth, reference_depth, intrinsics):
                result = super().probabilities(
                    rgb, depth, reference_depth, intrinsics
                )
                return result[[1, 0, 2]]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = write_bundle(root, "s03", "test", 1, normal=True)
            result = evaluate_rows(FullDetector(), root, [row])["0.6"]["all"]
            self.assertEqual(result["normal_false_positive_views"], 1)
            self.assertEqual(result["normal_false_positive_pixels"], 64)
            self.assertEqual(
                result["normal_valid_surface_false_positive_pixel_rate"], 1
            )
            self.assertGreater(result["root"]["predicted_points"], 0)
            self.assertEqual(result["root"]["matched_predicted_points"], 0)
            self.assertEqual(result["root"]["f1"], 0)

    def test_root_empty_cases_and_fixed_metric_tolerance(self):
        points = np.array([[0, 0, 1], [0.01, 0, 1]], dtype=float)
        empty = np.empty((0, 3))
        missed = root_counts(empty, points)
        self.assertEqual(missed["truth_points"], 2)
        self.assertEqual(missed["matched_truth_points"], 0)
        matched = root_counts(points + [0.002, 0, 0], points)
        self.assertEqual(matched["matched_truth_points"], 2)
        self.assertEqual(matched["matched_predicted_points"], 2)
        false = root_counts(points, empty)
        self.assertEqual(false["predicted_points"], 2)
        self.assertEqual(false["matched_predicted_points"], 0)

    def test_confidence_suppression_preserves_background_argmax(self):
        probs = np.array([[[0.51, 0.1]], [[0.48, 0.7]], [[0.01, 0.2]]])
        np.testing.assert_array_equal(class_prediction(probs, 0.45), [[0, 1]])
        np.testing.assert_array_equal(class_prediction(probs, 0.8), [[0, 0]])

    def test_fixed_geometry_baseline_consumes_only_observations(self):
        rgb = np.zeros((8, 8, 3), np.uint8)
        nominal = np.ones((8, 8), np.float32)
        depth = nominal - 0.002
        intrinsics = np.array([[1000, 0, 3], [0, 1000, 3], [0, 0, 1]])
        detector = ResidualBaseline()
        pred = class_prediction(
            detector.probabilities(rgb, depth, nominal, intrinsics),
            detector.threshold,
        )
        self.assertTrue((pred == 1).all())
        self.assertFalse(detector.metadata()["truth_used_for_inference"])


if __name__ == "__main__":
    unittest.main()
