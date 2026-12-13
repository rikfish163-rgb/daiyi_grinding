"""Independent post-grind RGB-D captures from stored, same-part stock meshes."""

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import multiprocessing
import tempfile
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

from . import company_dataset as cd
from . import company_raster
from . import dataset_pipeline as dp


def seed_for(identity):
    return int.from_bytes(
        hashlib.sha256(identity.encode()).digest()[:8], "little"
    )


def camera_from_record(record):
    transform = np.asarray(record["T_workpiece_from_camera"])
    intrinsics = np.asarray(record["K"])
    return dp.CameraModel(
        record["width"],
        record["height"],
        intrinsics[0, 0],
        intrinsics[1, 1],
        intrinsics[0, 2],
        intrinsics[1, 2],
        transform[:3, 3],
        transform[:3, :3],
        record["fov_deg"],
    )


def _load_state(file, keep=None):
    with np.load(file, allow_pickle=False) as arrays:
        faces = arrays["faces"]
        instance = arrays["face_instance"]
        use = (
            np.ones(len(faces), bool)
            if keep is None
            else (instance == 0) | np.isin(instance, keep)
        )
        mesh = trimesh.Trimesh(arrays["vertices_m"], faces[use], process=False)
        return (
            mesh,
            arrays["face_semantic"][use],
            arrays["residual_mm"][mesh.faces].mean(axis=1),
        )


def _case(job):
    base, path, target, library, repeat = job
    cv2.setNumThreads(1)
    case = json.loads(path.read_text())
    cid = case["case_id"]
    final = target / "cases" / cid
    if (final / "index.json").is_file():
        return json.loads((final / "index.json").read_text())
    keep_rng = np.random.default_rng(seed_for(cid + ":partial-retained"))
    keep = sorted(
        (
            keep_rng.choice(
                [1, 2, 3], int(keep_rng.integers(1, 3)), replace=False
            )
        ).tolist()
    )
    states = {
        name: _load_state(
            path.parent / case["state_geometry_files"][source], subset
        )
        for name, source, subset in (
            ("thin_stock", "thin_stock", None),
            ("normal", "normal", None),
            ("mixed", "thin_stock", keep),
        )
    }
    parent_mesh = dp.load_mesh(
        dp.load_workpiece_package(case["source"]["package_path"]).mesh_path
    )
    records = []
    with tempfile.TemporaryDirectory(dir=target / "partial") as tmp:
        staging = Path(tmp) / cid
        staging.mkdir()
        for row in case["samples"]:
            if row["state_id"] != "pre":
                continue
            before = base / row["directory"]
            meta = json.loads((before / "meta.json").read_text())
            camera = camera_from_record(meta["camera"])
            view = row["view_id"]
            shift_seed = seed_for(cid + view + ":repose")
            rng = np.random.default_rng(shift_seed)
            shift = bool(shift_seed % 2)
            if shift:
                # Rigid measured camera reposition, local camera axes in workpiece coordinates.
                camera = dataclasses.replace(
                    camera,
                    position_m=camera.position_m
                    + camera.rotation @ rng.uniform(-0.0015, 0.0015, 3),
                    rotation=camera.rotation
                    @ Rotation.from_rotvec(
                        rng.uniform(-0.008, 0.008, 3)
                    ).as_matrix(),
                )
            for state, (mesh, semantics, residual) in states.items():
                identity = cid + "_" + view + "_" + state
                draw = (
                    "independent-post-v1:"
                    if repeat == 0
                    else f"independent-repeat-{repeat}:"
                )
                capture_seed = seed_for(draw + identity)
                rng = np.random.default_rng(capture_seed)
                profile = dp.SCALED_REGIME_PROFILES[row["regime"]]
                sensor = profile.draw(rng)
                raster = company_raster.rasterize(mesh, camera, library)
                if not np.isfinite(raster["depth_m"]).any():
                    raise ValueError(
                        f"No CAD surface in repositioned view {identity}"
                    )
                obs = cd._degrade_registered(raster, camera, sensor, rng)
                face = obs["face_index"].clip(min=0)
                usable = (obs["face_index"] >= 0) & obs["surface"]
                labels = np.where(
                    usable
                    & (residual[face] > 0.03)
                    & np.isin(semantics[face], (1, 2, 5)),
                    semantics[face],
                    0,
                ).astype(np.uint8)
                rgb = dp._synthetic_rgb(
                    obs, None, rng=rng, domain_randomization=True
                )
                reference = cd._nominal_reference(
                    parent_mesh, camera, sensor, rng, library
                )
                filename = identity + ".npz"
                meta_cam = cd.camera_record(camera)
                np.savez(
                    staging / filename,
                    rgb=rgb,
                    depth_m=obs["depth_m"].astype(np.float32),
                    depth_nominal_m=reference.astype(np.float32),
                    K=np.asarray(meta_cam["K"]),
                    T_workpiece_from_camera=np.asarray(
                        meta_cam["T_workpiece_from_camera"]
                    ),
                )
                Image.fromarray(labels).save(
                    staging / (identity + "_labels.png")
                )
                records.append(
                    dict(
                        sample_id=identity,
                        case_id=cid,
                        geometry_id=case["geometry_id"],
                        family=row["family_id"],
                        split=row["split"],
                        view_id=view,
                        state=state,
                        regime=row["regime"],
                        before=str(before),
                        current=str(final / filename),
                        label=str(final / (identity + "_labels.png")),
                        repositioned=shift,
                        capture_seed=capture_seed,
                        regime_sample=sensor.record(),
                        retained_instances=keep
                        if state == "mixed"
                        else ([] if state == "normal" else [1, 2, 3]),
                    )
                )
        cd._atomic_json(staging / "index.json", records)
        cd._sync_tree(staging)
        staging.rename(final)
        cd._sync_directory(final.parent)
    return records


def generate(
    dataset, output, workers, confirm, repeat=0, validation_only=False
):
    base = Path(dataset).resolve()
    target = Path(output).resolve()
    paths = sorted((base / "cases").glob("*/manifest.json"))
    if not confirm:
        families = {}
        for f in paths:
            cad, split, _ = f.parent.name.split("_")
            if split == "test":
                continue
            families.setdefault((cad.split("v")[0], split), []).append(f)
        paths = []
        for (_, split), fs in sorted(families.items()):
            paths.extend(
                sorted(
                    fs,
                    key=lambda f: seed_for("recapture-split:" + f.parent.name),
                )[: 20 if split == "train" else 18]
            )
    if validation_only:
        paths = [p for p in paths if "_val_" in p.parent.name]
    if repeat < 0 or not paths:
        raise ValueError("No planned case manifests")
    target.mkdir(parents=True, exist_ok=True)
    plan = {
        "repeat": repeat,
        "validation_only": validation_only,
        "schema": "thin-stock-independent-recapture-v1",
        "source": str(base),
        "confirm": confirm,
        "case_manifest_sha256": {
            str(p.relative_to(base)): dp.sha256_file(p) for p in paths
        },
        "generator_sha256": dp.sha256_file(__file__),
    }
    if (target / "plan.json").exists():
        if json.loads((target / "plan.json").read_text()) != plan:
            raise ValueError("Recapture resume plan changed")
    else:
        cd._atomic_json(target / "plan.json", plan)
    for sub in ("cases", "partial"):
        (target / sub).mkdir(exist_ok=True)
    library = company_raster.build_renderer(target / "renderer")
    jobs = [(base, path, target, library, repeat) for path in paths]
    failed = {}
    rows = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = {pool.submit(_case, job): job[1].parent.name for job in jobs}
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            try:
                rows.extend(future.result())
            except Exception as error:
                failed[futures[future]] = repr(error)
            if i % 10 == 0 or i == len(jobs):
                print(
                    json.dumps(
                        dict(
                            cases=i,
                            total=len(jobs),
                            rows=len(rows),
                            failed=failed,
                        )
                    ),
                    flush=True,
                )
    rows.sort(key=lambda r: r["sample_id"])
    cd._atomic_json(
        target / "index.json",
        {
            "requested_cases": len(paths),
            "failed": failed,
            "records": rows,
            "source": str(base),
        },
    )
    return len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--repeat", type=int, default=0)
    p.add_argument("--validation-only", action="store_true")
    args = p.parse_args()
    generate(
        args.dataset,
        args.output,
        args.workers,
        args.confirm,
        args.repeat,
        args.validation_only,
    )


if __name__ == "__main__":
    main()
