"""Regression tests for inventory identity, provenance and actual availability."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from daiyi_grinding import company_inventory as inventory


def put_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class CompanyInventoryTests(unittest.TestCase):
    def test_paths_are_relocatable_but_cannot_escape_or_traverse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(
                inventory.relative_path(
                    root, "/home/hts/demo1/daiyi_grinding/runs/a.npz"
                ),
                "runs/a.npz",
            )
            for path in ("../scan.npz", "/etc/passwd", "runs/../scan.npz"):
                with self.assertRaises(ValueError):
                    inventory.relative_path(root, path)
            (root / "outside").symlink_to("/etc")
            with self.assertRaises(ValueError):
                inventory.relative_path(root, "outside/passwd")

    def test_missing_cloud_is_never_advertised_and_unknown_mothers_stay_null(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "rgb.jpg").write_bytes(b"image")
            inv = inventory.Inventory(root)
            inv.collection("photos", "company_photo")
            row = inv.add(
                "photos",
                "s1",
                {"rgb": "rgb.jpg", "cloud": "missing.npz"},
                {"rgb": ["rgb"], "point_cloud": ["cloud"]},
                specimen_group_id="documented-sample-1",
            )
            self.assertEqual(row["modalities"], ["rgb"])
            self.assertEqual(row["missing_assets"], ["cloud"])
            self.assertEqual(row["status"], "partial")
            counts = inventory.summarize_records(inv.records)
            self.assertIsNone(counts["unique_mother_id"])
            self.assertEqual(counts["unique_specimen_group_id"], 1)
            self.assertFalse(
                inventory.select_records(
                    inv.records, modalities=["point_cloud"], status="any"
                )
            )

    def test_pipeline_seed_from_metadata_counts_states_without_recounting_geometry(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inv = inventory.Inventory(root)
            parent = Path("runs/dataset_097_021_06")
            samples = []
            for number, (kind, state) in enumerate(
                (
                    ("overview", None),
                    ("local_fov", None),
                    ("intermediate_state", "thin_stock"),
                )
            ):
                directory = f"samples/s{number}"
                folder = root / parent / directory
                put_json(folder / "meta.json", {"seed": 42, "instance": 1})
                np.savez(
                    folder / "arrays.npz",
                    depth_m=np.ones((2, 2)),
                    semantic=np.ones((2, 2)),
                )
                (folder / "rgb.png").write_bytes(b"image")
                samples.append(
                    {
                        "sample_id": f"s{number}",
                        "directory": directory,
                        "workpiece_id": "097",
                        "split": "test",
                        "instance": 1,
                        "sample_kind": kind,
                        "intermediate_state": state,
                        "point_count": 0,
                        "defect_kind": "flash",
                    }
                )
            manifest = parent / "manifest.json"
            inventory.pipeline_dataset(inv, manifest, {"samples": samples})
            counts = inventory.summarize_records(inv.records)
            self.assertEqual(counts["unique_mother_id"], 1)
            self.assertEqual(counts["unique_seed_case_id"], 1)
            self.assertEqual(counts["unique_defect_geometry_id"], 1)
            self.assertEqual(counts["unique_state_id"], 2)
            self.assertEqual(counts["unique_view_id"], 3)
            self.assertNotIn("point_cloud", counts["by_modality"])
            self.assertNotIn("protection", counts["by_modality"])

    def test_loader_selects_observation_fields_and_never_returns_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(
                root / "arrays.npz",
                depth_m=np.ones((2, 2)),
                semantic=np.ones((2, 2)),
                residual_mm=np.ones((2, 2)),
                protection=np.ones((2, 2)),
            )
            record = {
                "record_id": "example",
                "assets": {"arrays": "arrays.npz"},
                "missing_assets": [],
            }
            loaded = inventory.load_observation(record, root)
            self.assertEqual(set(loaded), {"depth_m"})

    def test_weldgrind_states_keep_optimizer_split_and_intentional_omissions(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / inventory.WELD
            samples, programs = [], []
            for index in (1, 2):
                identity = f"workpiece_001_state_0{index}"
                program_path = base / "program_inputs/train" / f"{identity}.npz"
                program_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(
                    program_path,
                    points=np.ones((4, 3)),
                    trajectory=np.zeros((2, 3)),
                )
                fingerprints = {}
                for kind in (
                    "rgb",
                    "depth",
                    "camera",
                    "trajectory_world",
                    "trajectory_meta",
                    "asset_metadata",
                ):
                    relative = f"val/{identity}/{kind}.json"
                    full = base / "raw/old" / relative
                    full.parent.mkdir(parents=True, exist_ok=True)
                    full.write_bytes(b"{}")
                    fingerprints[kind] = {
                        "path": relative,
                        "sha256": inventory.sha256(full),
                    }
                sam = base / "sam/predictions" / f"{identity}.npz"
                sam.parent.mkdir(parents=True, exist_ok=True)
                np.savez(sam, mask=np.ones((2, 2)))
                samples.append(
                    {
                        "sample_id": identity,
                        "source_root": "raw/old",
                        "cohort": "old",
                        "base_id": "workpiece_001",
                        "shape": "butt_plate",
                        "state_name": f"state{index}",
                        "source_split": "val",
                        "source_fingerprints": fingerprints,
                        "paths": {
                            "mesh_target": f"val/{identity}/mesh_target.ply"
                        },
                    }
                )
                programs.append(
                    {
                        "sample_id": identity,
                        "npz": f"train/{identity}.npz",
                        "optimizer_split": "train",
                    }
                )
            put_json(base / "cohort_manifest.json", {"samples": samples})
            put_json(
                base / "DATASET_INFO.json",
                {"raw_scope": "Only source_fingerprints"},
            )
            for split in ("train", "val", "test"):
                (base / f"program_inputs/{split}.jsonl").write_text(
                    "\n".join(json.dumps(row) for row in programs)
                    if split == "train"
                    else ""
                )
            file = base / "DATASET_INFO.json"
            (base / "FILES.sha256.tsv").write_text(
                f"{inventory.sha256(file)}\t{file.stat().st_size}\tDATASET_INFO.json\n"
            )
            inv = inventory.Inventory(root)
            inventory.weldgrind(inv)
            counts = inventory.summarize_records(inv.records)
            self.assertEqual(counts["records"], 2)
            self.assertEqual(counts["unique_mother_id"], 1)
            self.assertEqual(counts["unique_state_id"], 2)
            self.assertEqual(counts["by_split"], {"train": 2})
            self.assertTrue(
                all(row["source_split"] == "val" for row in inv.records)
            )
            self.assertEqual(counts["available_records"], 2)
            self.assertNotIn("cad", counts["by_modality"])
            self.assertEqual(
                inv.evidence["weldgrind"][
                    "intentionally_unpublished_original_path_counts"
                ],
                {"mesh_target": 2},
            )
            self.assertTrue(
                inventory.audit_assets(root, list(inv.assets.values()))[
                    "passed"
                ]
            )

    def test_history_does_not_promote_completion_to_observational_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "runs/episode"
            put_json(
                folder / "result.json",
                {
                    "scene": "workstation",
                    "cad_workpiece": "097",
                    "seed": 7,
                    "case": "burr",
                    "goal_complete": True,
                    "motion_gate_passed": True,
                    "workpiece_profile": None,
                },
            )
            np.savez(folder / "view_00_observation.npz", depth=np.ones((2, 2)))
            put_json(folder / "status.json", {"stage": "complete"})
            inv = inventory.Inventory(root)
            inventory.history(inv, [folder / "result.json"])
            row = inv.records[0]
            self.assertIsNone(row["observational_release"])
            self.assertTrue(row["legacy_goal_complete"])
            self.assertEqual(row["saved_view_count"], 1)
            self.assertNotIn("point_cloud", row["modalities"])
            self.assertNotIn("physical_force", row["modalities"])
            put_json(
                folder / "interruption.json", {"reason": "process_interrupted"}
            )
            inv = inventory.Inventory(root)
            inventory.history(inv, [folder / "result.json"])
            self.assertEqual(inv.records[0]["status"], "interrupted")

    def test_scan_prunes_snapshots_and_parent_owned_expansion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for directory in (
                "runs/a/source/copy",
                "runs/a/before",
                "runs/company_expansion_20261202/acquisition",
                "runs/keep",
            ):
                put_json(
                    root / directory / "result.json", {"scene": "workstation"}
                )
            inv = inventory.Inventory(root)
            _, results, _, _ = inv.scan()
            self.assertEqual([p.parent.name for p in results], ["keep"])
            self.assertEqual(len(inv.exclusions), 3)

    def test_history_resolves_cad_from_saved_scene_and_separates_legacy_runs(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = []
            for name in ("cad", "legacy"):
                folder = root / "runs" / name
                put_json(folder / "result.json", {"simulation_only": True})
                np.savez(folder / "observation.npz", depth=np.ones((2, 2)))
                results.append(folder / "result.json")
            (root / "runs/cad/scene.xml").write_text(
                '<mujoco><worldbody><body name="workpiece_021"/></worldbody></mujoco>'
            )
            inv = inventory.Inventory(root)
            inventory.history(inv, results)
            self.assertEqual(inv.records[0]["workpiece_id"], "021")
            self.assertEqual(
                inv.records[0]["collection_id"], "historical_station_runs"
            )
            self.assertIsNone(inv.records[1]["workpiece_id"])
            self.assertEqual(
                inv.records[1]["collection_id"], "legacy_other_runs"
            )

    def test_taught_views_share_a_mother_and_are_derived_simulation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / inventory.EXPERIMENT / "taught_scan_20261202/normal"
            observations = []
            for index in range(3):
                path = f"view_{index}.npz"
                folder.mkdir(parents=True, exist_ok=True)
                np.savez(
                    folder / path,
                    rgb=np.zeros((2, 2, 3)),
                    depth=np.ones((2, 2)),
                    K=np.eye(3),
                    actual_q=np.zeros(6),
                )
                observations.append(path)
            put_json(
                folder / "manifest.json",
                {
                    "workpiece_id": "097",
                    "seed": 42,
                    "case": "normal",
                    "program": [{"q": [0] * 6}],
                    "observations": observations,
                },
            )
            inv = inventory.Inventory(root)
            inventory.saved_taught_scans(inv)
            counts = inventory.summarize_records(inv.records)
            self.assertEqual(counts["unique_mother_id"], 1)
            self.assertEqual(counts["unique_seed_case_id"], 1)
            self.assertEqual(counts["unique_view_id"], 3)
            self.assertTrue(
                all(row["role"] == "derived" for row in inv.records)
            )
            self.assertNotIn("point_cloud", counts["by_modality"])

    def test_audit_detects_tampering_and_output_is_immutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "scan.npz"
            file.write_bytes(b"original")
            inv = inventory.Inventory(root)
            inv.collection("test", "test")
            inv.add(
                "test",
                "record",
                {"scan": file},
                {"point_cloud": ["scan"]},
                expected_hashes={"scan": inventory.sha256(file)},
            )
            output = root / "catalog"
            inventory.write_inventory(inv, output)
            records = inventory.load_records(output)
            self.assertEqual(records[0]["assets"]["scan"], "scan.npz")
            with self.assertRaises(FileExistsError):
                inventory.write_inventory(inv, output)
            file.write_bytes(b"modified")
            result = inventory.audit_assets(
                root, list(inv.assets.values()), hashes=True
            )
            self.assertFalse(result["passed"])
            self.assertEqual(result["failures"][0]["reason"], "sha256_mismatch")

    def test_inventory_import_does_not_load_models_or_physics(self):
        code = (
            "import sys; import daiyi_grinding.company_inventory; "
            "assert 'mujoco' not in sys.modules; assert 'torch' not in sys.modules"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
