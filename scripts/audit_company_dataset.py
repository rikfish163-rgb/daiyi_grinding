"""Audit actual company dataset files independently of generator counters.

Reads a stable snapshot of the published manifest and atomic case shards.
``--full`` checks every RGB-D/cloud pixel correspondence; without it, one
record per state and case gets that expensive check, while every file, cloud
count, trajectory, camera identity and normal mask is still inspected.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

FILES = (
    "rgb.png",
    "arrays.npz",
    "meta.json",
    "points.npz",
    "roots.npz",
    "semantic.png",
    "defect_mask.png",
    "protection.png",
    "trajectory.json",
)


def array_hash(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def audit_case(job):
    root, case_id, full = job
    root = Path(root)
    folder = root / "cases" / case_id
    case = json.loads((folder / "manifest.json").read_text())
    result = {
        "case_id": case_id,
        "records": 0,
        "actual_cloud_points": 0,
        "positive_mask_pixels": 0,
        "cloud_mask_points": 0,
        "bytes": 0,
        "arrays_checked": 0,
        "normal_records": 0,
        "positive_records_with_visible_target": 0,
        "positive_records_without_visible_target": 0,
        "geometry_id": case["geometry_id"],
        "generator_sha256": case["generator_sha256"],
        "stock_support_policy": None,
        "diagnostic_dropout_pixels": 0,
        "by_view": {},
    }
    with np.load(folder / "nominal_geometry.npz", allow_pickle=False) as data:
        nominal_vertices = data["vertices_m"]
        assert (
            array_hash(nominal_vertices, data["faces"]) == case["geometry_id"]
        )
    volumes = case["state_volume_mm3"]
    actual_volumes = {}
    common_faces = None
    for state in ("pre", "rough_residual", "thin_stock"):
        with np.load(
            folder / f"geometry_{state}.npz", allow_pickle=False
        ) as data:
            np.testing.assert_array_equal(
                data["vertices_m"][: len(nominal_vertices)], nominal_vertices
            )
            if common_faces is None:
                common_faces = data["faces"]
            else:
                np.testing.assert_array_equal(data["faces"], common_faces)
            triangles = data["vertices_m"][data["faces"]]
            identities = data["face_instance"]
        actual_volumes[state] = []
        for identity in range(1, 4):
            selected = triangles[identities == identity]
            volume = (
                np.einsum(
                    "ij,ij->i",
                    selected[:, 0],
                    np.cross(selected[:, 1], selected[:, 2]),
                ).sum()
                / 6
                * 1e9
            )
            actual_volumes[state].append(float(volume))
        np.testing.assert_allclose(
            actual_volumes[state], volumes[state], rtol=1e-7, atol=1e-4
        )
    result["actual_state_volume_mm3"] = actual_volumes
    assert all(
        p >= r >= t > 0
        for p, r, t in zip(
            volumes["pre"], volumes["rough_residual"], volumes["thin_stock"]
        )
    )
    seen_states = set()
    views = {}
    for row in case["samples"]:
        sample = root / row["directory"]
        for name in FILES:
            path = sample / name
            assert path.is_file(), path
            result["bytes"] += path.stat().st_size
        meta = json.loads((sample / "meta.json").read_text())
        assert (
            meta.get("dropout_mask_frame")
            == "ideal_camera_pixels_before_registration"
        ), sample
        with np.load(sample / "arrays.npz", allow_pickle=False) as diagnostic:
            actual_dropout_pixels = int(diagnostic["dropout"].sum())
        if "dropout_ideal_pixels" in meta:
            assert meta["dropout_ideal_pixels"] == actual_dropout_pixels
        result["diagnostic_dropout_pixels"] += actual_dropout_pixels
        if result["stock_support_policy"] is None and meta.get("defects"):
            compact = [
                d
                for d in meta["defects"]
                if d["kind"] in {"burr", "casting_root"}
            ]
            policies = {
                d["parameters"].get(
                    "stock_support_policy", "legacy_per_vertex_projection"
                )
                for d in compact
            }
            result["stock_support_policy"] = "+".join(sorted(policies))
        trajectory = json.loads((sample / "trajectory.json").read_text())
        assert meta["sample_id"] == row["sample_id"]
        assert meta["geometry_id"] == case["geometry_id"]
        assert meta["state_id"] == row["state_id"]
        camera = meta["camera"]
        forward = np.asarray(camera["T_camera_from_workpiece"])
        inverse = np.asarray(camera["T_workpiece_from_camera"])
        np.testing.assert_allclose(forward @ inverse, np.eye(4), atol=1e-12)
        view = views.setdefault(row["view_id"], [])
        view.append((row["state_id"], camera, row["reference_id"]))
        normal = row["state_id"] == "normal"
        assert trajectory["point_count"] == sum(
            len(path["xyz_m"]) for path in trajectory["paths"]
        )
        assert bool(trajectory["paths"]) != normal
        assert not trajectory["levels"]["reachability_reviewed"]
        assert not trajectory["levels"]["mujoco_integrated"]
        assert trajectory["tool_category"] == (
            "none" if normal else "fixed_abrasive_belt"
        )
        with Image.open(sample / "defect_mask.png") as image:
            mask = np.asarray(image, dtype=bool)
        if normal:
            assert not mask.any()
            result["normal_records"] += 1
        result["positive_mask_pixels"] += int(mask.sum())
        with np.load(sample / "points.npz", allow_pickle=False) as cloud:
            count = int(cloud["count"])
            assert count == row["point_count"] == meta["point_count"]
            assert count >= 100
            cloud_mask = cloud["defect_mask"]
            cloud_instance = cloud["instance"]
            assert len(cloud_mask) == len(cloud_instance) == count
            assert int(cloud_mask.sum()) == int(mask.sum())
            if normal:
                assert not cloud_mask.any()
            else:
                target_count = int((cloud_instance == row["instance"]).sum())
                key = (
                    "positive_records_with_visible_target"
                    if target_count
                    else "positive_records_without_visible_target"
                )
                result[key] += 1
            result["cloud_mask_points"] += int(cloud_mask.sum())
            result["actual_cloud_points"] += count
            if full or row["state_id"] not in seen_states:
                seen_states.add(row["state_id"])
                result["arrays_checked"] += 1
                with np.load(
                    sample / "arrays.npz", allow_pickle=False
                ) as arrays:
                    surface = arrays["surface"]
                    depth = arrays["depth_m"]
                    dropout = arrays["dropout"]
                    assert dropout.shape == depth.shape
                    assert not (
                        dropout & ~np.isfinite(arrays["depth_ideal_m"])
                    ).any()
                    if "dropout_ideal_pixels" in meta:
                        assert (
                            int(dropout.sum()) == meta["dropout_ideal_pixels"]
                        )
                    assert depth.shape == (camera["height"], camera["width"])
                    assert int(surface.sum()) == count
                    assert np.isfinite(depth[surface]).all()
                    assert (depth[surface] > 0).all()
                    rc = cloud["source_pixels_rc"]
                    np.testing.assert_array_equal(
                        rc, np.column_stack(np.nonzero(surface))
                    )
                    np.testing.assert_array_equal(
                        cloud_mask, mask[rc[:, 0], rc[:, 1]]
                    )
                    np.testing.assert_array_equal(
                        cloud["semantic"], arrays["semantic"][surface]
                    )
                    np.testing.assert_array_equal(
                        cloud_instance, arrays["instance"][surface]
                    )
                    np.testing.assert_allclose(
                        cloud["residual_mm"], arrays["residual_mm"][surface]
                    )
                    k = np.asarray(camera["K"])
                    z = depth[surface]
                    xyz = np.column_stack(
                        [
                            (rc[:, 1] - k[0, 2]) / k[0, 0] * z,
                            (rc[:, 0] - k[1, 2]) / k[1, 1] * z,
                            z,
                        ]
                    )
                    predicted = xyz @ inverse[:3, :3].T + inverse[:3, 3]
                    np.testing.assert_allclose(
                        cloud["points_m"], predicted, atol=1e-7, rtol=1e-6
                    )
                    if normal:
                        np.testing.assert_allclose(
                            arrays["depth_ideal_m"],
                            arrays["depth_normal_reference_m"],
                        )
                with Image.open(sample / "rgb.png") as rgb:
                    rgb.load()
                    assert rgb.mode == "RGB"
                    assert rgb.size == (camera["width"], camera["height"])
        result["records"] += 1
    for name, view in views.items():
        assert len(view) == 4
        assert {v[0] for v in view} == {
            "pre",
            "rough_residual",
            "thin_stock",
            "normal",
        }
        assert all(v[1:] == view[0][1:] for v in view)
        result["by_view"][name] = len(view)
    poses = {
        json.dumps(view[0][1]["T_workpiece_from_camera"])
        for view in views.values()
    }
    assert len(poses) == 9, (
        "the nine target views must have distinct actual camera poses"
    )
    assert result["records"] == 36
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--historical-manifest", action="append", default=[])
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    started = time.perf_counter()
    root = Path(args.output).resolve()
    manifest_bytes = (root / "manifest.json").read_bytes()
    plan_bytes = (root / "plan.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    plan = json.loads(plan_bytes)
    source_hash_checks = []
    for source_path in sorted((root / "sources").glob("*.json")):
        source = json.loads(source_path.read_text())
        for file_key, hash_key in (
            ("package_path", "package_sha256"),
            ("mesh_path", "mesh_sha256"),
        ):
            actual = hashlib.sha256(
                Path(source[file_key]).read_bytes()
            ).hexdigest()
            assert actual == source[hash_key], (source_path, file_key)
        source_hash_checks.append(str(source_path.relative_to(root)))
    cases = sorted({row["case_id"] for row in manifest["samples"]})
    active_cases = {case["case_id"] for case in plan["cases"]}
    assert set(cases) <= active_cases, set(cases) - active_cases
    if manifest["complete"]:
        assert set(cases) == active_cases
    retired = {case["case_id"] for case in plan.get("retired_cases", [])}
    assert not (set(cases) & retired)
    groups = {}
    for row in manifest["samples"]:
        for key in (
            "source_family_id",
            "cad_sha256",
            "case_id",
            "geometry_id",
            "trajectory_id",
        ):
            groups.setdefault((key, str(row[key])), set()).add(row["split"])
    leakage = [key for key, splits in groups.items() if len(splits) != 1]
    assert not leakage, leakage
    planned_seeds = {row["seed"] for row in plan["cases"]}
    assert len(planned_seeds) == len(plan["cases"])
    histories = []
    for path in args.historical_manifest:
        old = json.loads(Path(path).read_text())
        old_seeds = {row["seed"] for row in old["samples"]}
        overlap = planned_seeds & old_seeds
        assert not overlap, (path, overlap)
        histories.append(
            {
                "manifest": str(Path(path).resolve()),
                "records": len(old["samples"]),
                "seed_overlap": sorted(overlap),
                "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            }
        )
    jobs = [(str(root), case, args.full) for case in cases]
    results, errors = [], []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=max(1, min(16, args.workers)),
        mp_context=multiprocessing.get_context("spawn"),
    ) as executor:
        futures = {executor.submit(audit_case, job): job[1] for job in jobs}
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
                            "case_shards_audited": index,
                            "total": len(cases),
                            "errors": len(errors),
                        }
                    ),
                    flush=True,
                )
    totals = {
        key: sum(r[key] for r in results)
        for key in (
            "records",
            "actual_cloud_points",
            "positive_mask_pixels",
            "cloud_mask_points",
            "bytes",
            "arrays_checked",
            "normal_records",
            "positive_records_with_visible_target",
            "positive_records_without_visible_target",
        )
    }
    report = {
        "schema": "daiyi-company-independent-audit-v1",
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
        "full_arrays": args.full,
        "manifest_records": len(manifest["samples"]),
        "case_shards": len(cases),
        "unique_geometry_instances": len({r["geometry_id"] for r in results}),
        "files_per_record": len(FILES),
        "actual_files_checked": totals["records"] * len(FILES),
        "totals": totals,
        "zero_group_leakage": not leakage,
        "historical_seed_checks": histories,
        "bound_source_hash_checks": source_hash_checks,
        "errors": errors,
        "passed": not errors and totals["records"] == len(manifest["samples"]),
        "counts_by_cad": dict(
            Counter(r["workpiece_id"] for r in manifest["samples"])
        ),
        "generator_case_counts": dict(
            Counter(r["generator_sha256"] for r in results)
        ),
        "stock_support_case_counts": dict(
            Counter(r["stock_support_policy"] for r in results)
        ),
        "retired_requests_excluded": sorted(retired),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "case_results": sorted(results, key=lambda r: r["case_id"]),
    }
    path = root / f"integrity_audit_{len(manifest['samples'])}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if manifest["complete"]:
        (root / "integrity_audit.json").write_text(path.read_text())
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "case_results"}, indent=2
        )
    )
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
