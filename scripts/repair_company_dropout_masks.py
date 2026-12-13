"""Restore missing-return diagnostics on the ideal camera lattice.

Only company expansion records are accepted. Original arrays/meta are retained
as hard links before atomic replacement. RGB, depth, labels, clouds, geometry,
seed and identities stay byte-for-byte unchanged. The corrected field is the
sensor dropout mask before registration; gathering only surviving observed
points had erased it in early generator versions.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import multiprocessing
import os
from pathlib import Path

import numpy as np
import trimesh

from daiyi_grinding import company_dataset as cd
from daiyi_grinding import company_raster
from daiyi_grinding import dataset_pipeline as dp

FRAME = "ideal_camera_pixels_before_registration"
SCRIPT_SHA = dp.sha256_file(__file__)


def repair_case(job):
    root, case_id, library = job
    root = Path(root)
    case_folder = root / "cases" / case_id
    case = json.loads((case_folder / "manifest.json").read_text())
    states = {}
    corrected, unchanged, dropped = 0, 0, 0
    for row in case["samples"]:
        folder = root / row["directory"]
        meta = json.loads((folder / "meta.json").read_text())
        if meta.get("dataset_schema") != cd.SCHEMA:
            raise ValueError(f"Not a company expansion record: {folder}")
        validation_scope = (
            "defect.geometry_validation is source synthesis validation before affine/removal; "
            "defect.volume_mm3 and case.state_volume_mm3 describe current saved geometry"
        )
        if meta.get("dropout_mask_frame") == FRAME:
            if meta.get("geometry_validation_scope") != validation_scope:
                meta["geometry_validation_scope"] = validation_scope
                cd._atomic_json(folder / "meta.json", meta)
            unchanged += 1
            continue
        state = row["state_id"]
        if state not in states:
            with np.load(
                case_folder / f"geometry_{state}.npz", allow_pickle=False
            ) as data:
                states[state] = trimesh.Trimesh(
                    data["vertices_m"], data["faces"], process=False
                )
        record = meta["camera"]
        transform = np.asarray(record["T_workpiece_from_camera"])
        k = np.asarray(record["K"])
        camera = dp.CameraModel(
            record["width"],
            record["height"],
            k[0, 0],
            k[1, 1],
            k[0, 2],
            k[1, 2],
            transform[:3, 3],
            transform[:3, :3],
            record["fov_deg"],
        )
        ideal = company_raster.rasterize(states[state], camera, library)[
            "depth_m"
        ]
        with np.load(folder / "arrays.npz", allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        np.testing.assert_array_equal(
            ideal.astype(np.float32), arrays["depth_ideal_m"]
        )
        sample = dataclasses.replace(
            dp.SensorDegradationSample(**meta["sensor_sample"]),
            registration_translation_mm=(0.0, 0.0, 0.0),
            registration_rotation_mrad=(0.0, 0.0, 0.0),
        )
        view_seed = dp._derived_seed(f"{case_id}:{row['view_id']}")
        observation = dp.degrade_depth(
            ideal, camera, sample, np.random.default_rng(view_seed)
        )
        backup = (
            root
            / "post_generation"
            / "dropout_mask_v1"
            / case_id
            / row["sample_id"]
        )
        backup.mkdir(parents=True, exist_ok=True)
        for name in ("arrays.npz", "meta.json"):
            if not (backup / name).exists():
                os.link(folder / name, backup / name)
        cd._sync_directory(backup)
        arrays["dropout"] = observation["dropout"]
        temporary = folder / "arrays.dropout_repair.npz"
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(folder / "arrays.npz")
        cd._sync_directory(folder)
        meta["dropout_mask_frame"] = FRAME
        meta["geometry_validation_scope"] = validation_scope
        meta["dropout_ideal_pixels"] = int(observation["dropout"].sum())
        meta["diagnostic_mask_correction"] = {
            "schema": "daiyi-dropout-lattice-correction-v1",
            "script_sha256": SCRIPT_SHA,
            "source": "same saved scene, same camera/profile/view seed before registration",
            "original_arrays_and_metadata": str(backup.relative_to(root)),
            "geometry_depth_rgb_labels_clouds_unchanged": True,
        }
        cd._atomic_json(folder / "meta.json", meta)
        corrected += 1
        dropped += int(observation["dropout"].sum())
    receipt = {
        "case_id": case_id,
        "corrected_records": corrected,
        "already_correct_records": unchanged,
        "restored_dropout_pixels": dropped,
        "script_sha256": SCRIPT_SHA,
    }
    cd._atomic_json(
        root / "post_generation" / "dropout_mask_v1" / case_id / "receipt.json",
        receipt,
    )
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    root = Path(args.output).resolve()
    plan = json.loads((root / "plan.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    assert plan["config"]["schema"] == cd.SCHEMA
    cases = sorted({row["case_id"] for row in manifest["samples"]})
    jobs = [(str(root), case, plan["renderer_path"]) for case in cases]
    results, errors = [], []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=max(1, min(args.workers, 16)),
        mp_context=multiprocessing.get_context("spawn"),
    ) as executor:
        futures = {executor.submit(repair_case, job): job[1] for job in jobs}
        for index, future in enumerate(
            concurrent.futures.as_completed(futures), 1
        ):
            try:
                results.append(future.result())
            except Exception as error:
                errors.append(
                    {"case_id": futures[future], "error": repr(error)}
                )
            if index % 50 == 0:
                print(
                    json.dumps(
                        {
                            "cases_done": index,
                            "total": len(cases),
                            "errors": len(errors),
                        }
                    ),
                    flush=True,
                )
    report = {
        "schema": "daiyi-dropout-lattice-correction-v1",
        "case_count": len(cases),
        "corrected_records": sum(r["corrected_records"] for r in results),
        "already_correct_records": sum(
            r["already_correct_records"] for r in results
        ),
        "restored_dropout_pixels": sum(
            r["restored_dropout_pixels"] for r in results
        ),
        "script_sha256": SCRIPT_SHA,
        "errors": errors,
        "passed": not errors,
    }
    cd._atomic_json(
        root / "post_generation" / f"dropout_mask_receipt_{len(cases)}.json",
        report,
    )
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
