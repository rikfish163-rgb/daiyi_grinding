"""Reproducible company expansion with grouped geometry and causal state pairs.

Run ``python -m daiyi_grinding.company_dataset --output <new-directory>``.
The persisted plan is resumed by the same command. Case directories are atomic
shards; interrupted attempts remain in ``partial/`` and never enter manifests.
No MuJoCo, torch, robot connection or historical dataset modification is used.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import math
import multiprocessing
import os
import time
import uuid
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import company_raster, project
from . import dataset_pipeline as dp
from .procedural_castings import materialize_procedural_castings
from .scaled_dataset import _worker_load_cad

SCHEMA = "daiyi-company-paired-dataset-v1"
STATES = ("pre", "rough_residual", "thin_stock", "normal")
CAMERAS = ("overview", "local_fov", "oblique_fov")
KINDS = ("flash", "burr", "casting_root")
QUOTAS = {
    "097": ("train", 160),
    **{f"p{i:02d}": ("train", 80) for i in range(1, 7)},
    "p07": ("val", 40),
    "p08": ("val", 40),
    "021": ("test", 100),
    "s01": ("train", 100),
    "s02": ("train", 100),
    "s03": ("test", 80),
}
REQUIRED_FILES = (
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
GENERATOR_SHA256 = dp.sha256_file(__file__)


def _sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _sync_tree(path):
    """Flush case files and child directories before publishing their name."""
    directories = [path]
    for entry in path.rglob("*"):
        if entry.is_dir():
            directories.append(entry)
        elif entry.is_file():
            with entry.open("rb") as stream:
                os.fsync(stream.fileno())
    for directory in sorted(
        directories, key=lambda p: len(p.parts), reverse=True
    ):
        _sync_directory(directory)


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    serialized = (
        json.dumps(
            dp._json_record(value),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(serialized)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    _sync_directory(path.parent)


def read_completed_case(folder):
    """Reject interrupted or damaged published shards before resuming work."""
    folder = Path(folder)
    try:
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest["case_id"] != folder.name or len(manifest["samples"]) != 36:
            raise ValueError("case identity or record count differs")
        for row in manifest["samples"]:
            sample = folder / "samples" / row["sample_id"]
            for name in REQUIRED_FILES:
                path = sample / name
                if not path.is_file() or path.stat().st_size == 0:
                    raise ValueError(f"missing or empty {path}")
                if path.suffix == ".npz":
                    with zipfile.ZipFile(path) as archive:
                        if not archive.namelist():
                            raise ValueError(f"empty array archive {path}")
            for name in ("meta.json", "trajectory.json"):
                json.loads((sample / name).read_text())
        for name in (
            "nominal_geometry.npz",
            *(f"geometry_{s}.npz" for s in STATES),
        ):
            with zipfile.ZipFile(folder / name) as archive:
                if not archive.namelist():
                    raise ValueError(f"empty geometry archive {folder / name}")
        return manifest
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        raise ValueError(
            f"Invalid completed shard {folder}: {error}"
        ) from error


def _array_hash(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def draft_capabilities(package_path, directions):
    """Measure support for every requested defect kind before planning a draft."""
    records = []
    for draft in directions:
        _, _, features, _, _ = _worker_load_cad(
            str(package_path), {"draft_direction": tuple(draft)}
        )
        support = {
            kind: len(dp._defect_entries(kind, features)) for kind in KINDS
        }
        records.append(
            {
                "draft_direction": list(draft),
                "support_curves": support,
                "all_kinds_supported": all(support.values()),
                "cad_sha256": features.cad_sha256,
            }
        )
    return records


def create_plan(
    output,
    *,
    sample_cads=None,
    case_scale=1.0,
    seed_base=2027000000,
    image_size=(384, 288),
):
    """Persist case identity before execution, refusing changed resume inputs."""
    output = Path(output).resolve()
    sample_cads = Path(sample_cads or output.parent / "sample_cads").resolve()
    if not 0 < case_scale <= 20:
        raise ValueError("case_scale must lie in (0, 20]")
    if seed_base < 2_000_000_000:
        raise ValueError("Expansion seeds require the reserved >=2e9 namespace")
    if min(image_size) < 48 or max(image_size) > 2048:
        raise ValueError("image dimensions must be between 48 and 2048")
    output.mkdir(parents=True, exist_ok=True)
    config = {
        "schema": SCHEMA,
        "seed_base": seed_base,
        "case_scale": case_scale,
        "image_size": list(image_size),
        "sample_cads": str(sample_cads),
        "states": list(STATES),
        "camera_kinds": list(CAMERAS),
        "defect_kinds": list(KINDS),
    }
    plan_path = output / "plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        if plan["config"] != config:
            raise ValueError("Resume parameters differ from the persisted plan")
        return plan
    if any(output.iterdir()):
        raise ValueError("New plan requires an empty output directory")
    proc = materialize_procedural_castings(output / "procedural_cads")
    proc_paths = {r["workpiece_id"]: r["package_path"] for r in proc}
    library = company_raster.build_renderer(output / "renderer")
    sources, jobs, capabilities = {}, [], {}
    for family_index, (cad, (split, count)) in enumerate(QUOTAS.items()):
        if cad in {"097", "021"}:
            package = project.ROOT / f"config/workpieces/wp_{cad}.json"
            source_kind = "enterprise_cad"
        elif cad.startswith("p"):
            package = Path(proc_paths[cad])
            source_kind = "research_procedural_geometry"
        else:
            package = sample_cads / f"wp_{cad}.json"
            source_kind = "company_sample_dimension_photo_proxy"
        family_packages = [package]
        if cad.startswith("s"):
            family_packages.extend(
                sorted(sample_cads.glob(f"wp_{cad}v[0-9][0-9][0-9].json"))
            )
        family_keys = []
        for family_package in family_packages:
            key = family_package.stem.removeprefix("wp_")
            if not cad.startswith("s"):
                key = cad
            family_keys.append(key)
            sources[key] = {
                "package_path": str(family_package.resolve()),
                "source_kind": source_kind,
                "family_id": cad,
                "split": split,
            }
            if cad == "s03" and family_package.is_file():
                capabilities[key] = draft_capabilities(
                    family_package, ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
                )
                if not any(
                    row["all_kinds_supported"] for row in capabilities[key]
                ):
                    raise ValueError(
                        f"No jointly supported synthesis draft for {key}"
                    )
        for index in range(max(len(family_keys), round(count * case_scale))):
            workpiece = family_keys[index % len(family_keys)]
            seed = seed_base + family_index * 10000 + index
            case_id = f"{workpiece}_{split}_s{seed}"
            # Both +X and the large +Y cavity have independent joint probes.
            draft = (
                ((1.0, 0.0, 0.0) if index % 2 == 0 else (0.0, 1.0, 0.0))
                if cad == "s03"
                else (0.0, 0.0, 1.0)
            )
            if workpiece in capabilities:
                supported = [
                    row["draft_direction"]
                    for row in capabilities[workpiece]
                    if row["all_kinds_supported"]
                ]
                draft = supported[index % len(supported)]
            jobs.append(
                {
                    "case_id": case_id,
                    "workpiece_id": workpiece,
                    "split": split,
                    "seed": seed,
                    "draft_direction": list(draft),
                }
            )
    plan = {
        "config": config,
        "sources": sources,
        "cases": jobs,
        "draft_capabilities": capabilities,
        "renderer_path": library,
        "expected_records_per_case": 36,
        "generator_sha256": GENERATOR_SHA256,
        "split_policy": {
            "group_by": [
                "source_family_id",
                "geometry_id",
                "defect_instance_id",
                "trajectory_id",
            ],
            "family_splits": {k: v["split"] for k, v in sources.items()},
            "unseen_enterprise_cad_test": "021",
            "unseen_company_sample_family_test": "s03",
            "old_frozen_097_test_seeds_excluded": [9601, 9602],
            "old_v2_and_weights_untouched": True,
        },
    }
    _atomic_json(plan_path, plan)
    return plan


def _bind_sources(output, plan):
    """Pin exact package/mesh hashes, including sources arriving after planning."""
    bound = {}
    for cad, source in plan["sources"].items():
        path = Path(source["package_path"])
        if not path.is_file():
            continue
        package = dp.load_workpiece_package(path)
        raw = json.loads(path.read_text())
        record = {
            **source,
            "package_sha256": dp.sha256_file(path),
            "mesh_path": str(package.mesh_path),
            "mesh_sha256": dp.sha256_file(package.mesh_path),
            "source_family_id": raw.get("source_family_id", cad),
            "physical_sample_count_in_this_dataset": 0,
            "real_scan_count": 0,
        }
        binding = Path(output) / "sources" / f"{cad}.json"
        if binding.is_file():
            if json.loads(binding.read_text()) != record:
                raise ValueError(f"Pinned source changed: {cad}")
        else:
            _atomic_json(binding, record)
        bound[cad] = record
    return bound


def geometry_transform(mesh, seed):
    """Draw an invertible dimensional casting variant, without topology claims."""
    rng = np.random.default_rng(dp._derived_seed(f"geometry:{seed}"))
    matrix = np.diag(rng.uniform(0.975, 1.025, 3))
    matrix[0, 1] = rng.uniform(-0.008, 0.008)
    matrix[1, 2] = rng.uniform(-0.008, 0.008)
    center = mesh.bounds.mean(axis=0)
    translation = center - matrix @ center
    return matrix, translation


def _transform_points(points, matrix, translation):
    return np.asarray(points) @ matrix.T + translation


def _transform_normals(normals, matrix):
    return dp.unit(np.asarray(normals) @ np.linalg.inv(matrix))


def state_defect(defect, chart, matrix, translation, state):
    """Remove positive stock on the original closed mesh, preserving roots.

    This is a bounded geometric removal model. It is not calibrated to grinding
    forces, grain wear, elastic contact or actual material removal rates.
    """
    vertices = np.asarray(defect.mesh.vertices)
    if defect.kind in {"burr", "casting_root"}:
        # The closed compact shell has paired upper/lower chart vertices.
        # Reprojecting them separately can choose different neighbouring CAD
        # faces, invert a thin cap, and invent material below the true support.
        bases = np.tile(defect.chart.base_m.reshape(-1, 3), (2, 1))
        normals = np.tile(defect.chart.normal_m.reshape(-1, 3), (2, 1))
        if len(bases) != len(vertices):
            raise ValueError(
                "Compact shell lost its shared CAD-chart correspondence"
            )
        support_policy = "shared_synthesis_chart"
    else:
        bases, normals, _ = chart.project(vertices)
        support_policy = "per_vertex_cad_projection"
    pre = _transform_points(vertices, matrix, translation)
    bases = _transform_points(bases, matrix, translation)
    normals = _transform_normals(normals, matrix)
    residual = np.einsum("ij,ij->i", pre - bases, normals) * 1000
    positive = np.maximum(residual, 0.0)
    if state == "pre":
        target = positive
    elif state == "rough_residual":
        target = positive * 0.45
    elif state == "thin_stock":
        target = np.minimum(positive * 0.18, 0.16)
    else:
        raise ValueError(f"Unsupported positive state: {state}")
    fraction = np.ones(len(vertices))
    np.divide(target, positive, out=fraction, where=positive > 1e-9)
    result_vertices = bases + (pre - bases) * fraction[:, None]
    result_mesh = trimesh.Trimesh(
        result_vertices, defect.mesh.faces, process=False
    )
    if not result_mesh.is_watertight or result_mesh.volume <= 0:
        raise ValueError(f"State {state} lost closed positive defect volume")
    roots = [_transform_points(p, matrix, translation) for p in defect.roots_m]
    transformed_chart = dataclasses.replace(
        defect.chart,
        base_m=_transform_points(defect.chart.base_m, matrix, translation),
        normal_m=_transform_normals(defect.chart.normal_m, matrix),
        origin_m=_transform_points(defect.chart.origin_m, matrix, translation),
        tangent=dp.unit(matrix @ defect.chart.tangent),
        lateral=dp.unit(matrix @ defect.chart.lateral),
    )
    return dataclasses.replace(
        defect,
        mesh=result_mesh,
        vertex_residual_mm=np.where(residual > 0, target, residual),
        roots_m=roots,
        root_tangents=[dp.unit(p @ matrix.T) for p in defect.root_tangents],
        root_normals=[
            _transform_normals(p, matrix) for p in defect.root_normals
        ],
        boundaries_m=[
            _transform_points(p, matrix, translation)
            for p in defect.boundaries_m
        ],
        chart=transformed_chart,
        peak_height_mm=float(target.max()),
        parameters={
            **defect.parameters,
            "state_id": state,
            "removal_model": "positive_vertex_stock_contraction",
            "stock_support_policy": support_policy,
        },
    )


def validate_compact_support(defect):
    """Reject collapsed or folded positive-stock charts before accepting them."""
    if defect.kind not in {"burr", "casting_root"}:
        return
    chart = defect.chart
    base = chart.base_m
    first = (
        np.cross(base[1:, :-1] - base[:-1, :-1], base[1:, 1:] - base[:-1, :-1])
        / 2
    )
    second = (
        np.cross(base[1:, 1:] - base[:-1, :-1], base[:-1, 1:] - base[:-1, :-1])
        / 2
    )
    normal = dp.unit(np.vstack(defect.root_normals).mean(axis=0))
    heights = chart.height_mm
    active = (
        np.maximum.reduce(
            [
                heights[:-1, :-1],
                heights[1:, :-1],
                heights[:-1, 1:],
                heights[1:, 1:],
            ]
        )
        > 0.03
    )
    supported = (
        chart.valid[:-1, :-1]
        & chart.valid[1:, :-1]
        & chart.valid[:-1, 1:]
        & chart.valid[1:, 1:]
    )
    expected = np.abs(np.diff(chart.u_m)[:, None] * np.diff(chart.v_m)[None, :])
    expected_area = float(expected[active].sum() * 1e6)
    signed_area = float(
        ((first + second) @ normal)[active & supported].sum() * 1e6
    )
    ratio = signed_area / max(expected_area, 1e-12)
    oriented = (first + second) @ normal
    folded = active & (oriented < -expected * 1e-8)
    collapsed = active & (np.abs(oriented) <= expected * 1e-8)
    measurement = {
        "expected_active_area_mm2": expected_area,
        "supported_signed_projected_area_mm2": signed_area,
        "supported_area_fraction": ratio,
        "folded_positive_cells": int(folded.sum()),
        "collapsed_positive_cells": int(collapsed.sum()),
    }
    if signed_area <= 1e-8 or folded.any() or collapsed.any():
        raise ValueError(
            f"Compact positive stock lacks CAD support: {measurement}"
        )
    defect.geometry_validation["company_compact_support"] = measurement


def camera_record(camera):
    """Serialize both explicitly named transforms, correcting the old ambiguity."""
    workpiece_from_camera = np.eye(4)
    workpiece_from_camera[:3, :3] = camera.rotation
    workpiece_from_camera[:3, 3] = camera.position_m
    inverse = np.linalg.inv(workpiece_from_camera)
    return {
        **camera.record(),
        "T_camera_workpiece": inverse.tolist(),
        "T_camera_from_workpiece": inverse.tolist(),
        "T_workpiece_from_camera": workpiece_from_camera.tolist(),
        "transform_convention": "T_A_from_B maps column coordinates B to A",
    }


def sample_case_cameras(defect, orbit_deg, rng, image_size):
    """Orbit the target surface normal without rotating behind its hemisphere.

    The global casting draft need not equal a curved/side root's normal.
    Rotating its tangent basis around the draft can put the local camera into
    the casting. These observations use cameras, not a physical turntable.
    """
    normal = dp.unit(np.vstack(defect.root_normals).mean(axis=0))
    if np.linalg.norm(normal) < 0.5:
        raise ValueError("Target root has no well-defined viewing normal")
    return dp._sample_cameras(defect, normal, orbit_deg, rng, image_size)


def observable_camera(camera, scene, nominal, center, library):
    """Validate a planned view and construct an exterior view when obstructed.

    Moving outside the CAD bounding sphere is a geometric planning decision;
    the seed and sensor draw are fixed. Rejected camera coordinates and surface
    counts stay in metadata instead of being hidden by random resampling.
    """

    def counts(view):
        return [
            int(company_raster.rasterize(mesh, view, library)["surface"].sum())
            for mesh in (scene.mesh, nominal)
        ]

    before = counts(camera)
    record = {
        "method": "original_visible_view",
        "original_surface_pixels": before,
        "original_camera": camera_record(camera),
        "changed": False,
    }
    if min(before) >= 2048:
        return camera, record
    center = np.asarray(center)
    offset = camera.position_m - center
    original_distance = float(np.linalg.norm(offset))
    radius = float(np.linalg.norm(scene.mesh.vertices - center, axis=1).max())
    distance = max(original_distance, radius + 0.06)
    fov = max(
        12.0,
        math.degrees(
            2
            * math.atan(
                math.tan(math.radians(camera.fov_deg / 2))
                * original_distance
                / distance
            )
        ),
    )
    exterior = dp.look_at(
        center + dp.unit(offset) * distance,
        center,
        camera.width,
        camera.height,
        fov,
    )
    after = counts(exterior)
    record.update(
        {
            "method": "exterior_bounding_sphere_view",
            "changed": True,
            "exterior_distance_m": distance,
            "cad_radius_m": radius,
            "surface_pixels_after": after,
            "selected_camera": camera_record(exterior),
        }
    )
    if min(after) < 2048:
        raise ValueError(f"No usable exterior camera view: {record}")
    return exterior, record


def _degrade_registered(raster, camera, profile_sample, rng):
    """Preserve source pixel identity through sensor registration reprojection."""
    no_drift = dataclasses.replace(
        profile_sample,
        registration_translation_mm=(0.0, 0.0, 0.0),
        registration_rotation_mrad=(0.0, 0.0, 0.0),
    )
    before = dp.degrade_depth(raster["depth_m"], camera, no_drift, rng)
    flat_source = np.flatnonzero(np.isfinite(before["depth_m"]))
    points = camera.unproject(before["depth_m"]).reshape(-1, 3)[flat_source]
    rotation = Rotation.from_rotvec(
        np.asarray(profile_sample.registration_rotation_mrad) * 1e-3
    ).as_matrix()
    translation = np.asarray(profile_sample.registration_translation_mm) / 1000
    uv, camera_points = camera.project(points @ rotation.T + translation)
    pixel = np.rint(uv).astype(np.int64)
    valid = (
        (pixel[:, 0] >= 0)
        & (pixel[:, 0] < camera.width)
        & (pixel[:, 1] >= 0)
        & (pixel[:, 1] < camera.height)
        & (camera_points[:, 2] > 0)
    )
    source = flat_source[valid]
    destination = pixel[valid, 1] * camera.width + pixel[valid, 0]
    values = camera_points[valid, 2]
    order = np.lexsort((values, destination))
    _, first = np.unique(destination[order], return_index=True)
    order = order[first]
    source, destination, values = (
        source[order],
        destination[order],
        values[order],
    )
    depth = np.full(camera.width * camera.height, np.nan)
    depth[destination] = values
    source_map = np.full(depth.shape, -1, np.int32)
    source_map[destination] = source
    result = {
        "depth_m": depth.reshape(raster["depth_m"].shape),
        "surface": np.isfinite(depth).reshape(raster["depth_m"].shape),
        "source_pixel_index": source_map.reshape(raster["depth_m"].shape),
    }
    for key in (
        "sigma_mm",
        "incidence_deg",
        "specular",
        "oxide",
        "flying",
        "dropout",
        "normals",
    ):
        old = before[key]
        suffix = old.shape[2:]
        fill = False if old.dtype == bool else 0.0
        mapped = np.full((len(depth), *suffix), fill, dtype=old.dtype)
        mapped[destination] = old.reshape((-1, *suffix))[source]
        if key == "normals":
            mapped[destination] = mapped[destination] @ rotation.T
        result[key] = mapped.reshape(old.shape)
    ids = np.full(len(depth), -1, np.int64)
    ids[destination] = raster["face_index"].ravel()[source]
    result["face_index"] = ids.reshape(raster["face_index"].shape)
    # Missing sensor returns cannot be gathered from the surviving point set.
    # Retain this diagnostic mask on its original ideal-camera lattice.
    result["dropout"] = before["dropout"].copy()
    return result


def _nominal_reference(mesh, camera, sample, rng, library):
    rotation = Rotation.from_rotvec(
        np.asarray(sample.cad_misalignment_rotation_mrad) * 1e-3
    ).as_matrix()
    shifted = dataclasses.replace(
        camera,
        rotation=rotation @ camera.rotation,
        position_m=camera.position_m
        + np.asarray(sample.cad_misalignment_translation_mm) / 1000,
    )
    depth = company_raster.rasterize(mesh, shifted, library)["depth_m"]
    valid = np.isfinite(depth)
    if sample.warpage_amplitude_mm and valid.any():
        field = gaussian_filter(rng.normal(size=depth.shape), 32)
        field -= field[valid].mean()
        field /= max(float(np.abs(field[valid]).max()), 1e-9)
        depth = depth + field * sample.warpage_amplitude_mm / 1000
    return depth


def _render(
    scene,
    camera,
    profile,
    profile_sample,
    rng,
    library,
    nominal_depth,
    normal_depth,
):
    raster = company_raster.rasterize(scene.mesh, camera, library)
    obs = _degrade_registered(raster, camera, profile_sample, rng)
    surface = obs["surface"] & (obs["face_index"] >= 0)
    index = np.maximum(obs["face_index"], 0)
    residual = np.where(surface, scene.face_residual_mm()[index], np.nan)
    semantic = np.where(surface, scene.face_semantic[index], 0).astype(np.uint8)
    instance = np.where(surface, scene.face_instance[index], 0).astype(
        np.uint16
    )
    # Embedded shell bottoms are retained nominal stock, not removable defects.
    no_stock = surface & (residual <= 0.03)
    semantic[no_stock] = dp.SEMANTIC_LABELS["nominal_cad"]
    instance[no_stock] = 0
    defect_mask = surface & np.isin(semantic, (1, 2, 5))
    protection = dp._protection_mask(semantic, surface, 5)
    rgb = dp._synthetic_rgb(obs, semantic, rng=rng, domain_randomization=True)
    arrays = {
        "depth_m": obs["depth_m"].astype(np.float32),
        "depth_ideal_m": raster["depth_m"].astype(np.float32),
        "depth_nominal_m": nominal_depth.astype(np.float32),
        "depth_normal_reference_m": normal_depth.astype(np.float32),
        "depth_sigma_mm": np.where(surface, obs["sigma_mm"], np.nan).astype(
            np.float32
        ),
        "incidence_deg": np.where(surface, obs["incidence_deg"], np.nan).astype(
            np.float32
        ),
        "semantic": semantic,
        "instance": instance,
        "residual_mm": residual.astype(np.float32),
        "defect_mask": defect_mask,
        "protection": protection,
        "surface": surface,
        **{
            k: obs[k]
            for k in (
                "specular",
                "oxide",
                "flying",
                "dropout",
                "source_pixel_index",
            )
        },
    }
    pixels = np.column_stack(np.nonzero(surface)).astype(np.int32)
    points = camera.unproject(obs["depth_m"])[surface]
    root_points, root_tangents, _, _, _ = dp._root_arrays(scene.defects)
    if len(root_points):
        distance, nearest = cKDTree(root_points).query(points)
        tangent = root_tangents[nearest]
    else:
        distance, tangent = np.full(len(points), np.nan), np.zeros_like(points)
    cloud = {
        "points_m": points.astype(np.float32),
        "normals": obs["normals"][surface].astype(np.float32),
        "source_pixels_rc": pixels,
        "semantic": semantic[surface],
        "instance": instance[surface],
        "residual_mm": residual[surface].astype(np.float32),
        "defect_mask": defect_mask[surface],
        "protection": protection[surface],
        "sigma_mm": obs["sigma_mm"][surface].astype(np.float32),
        "root_distance_mm": (distance * 1000).astype(np.float32),
        "root_tangent": tangent.astype(np.float32),
        "count": len(points),
        "frame": "workpiece",
        "source": "registered_observed_depth_unprojection",
    }
    if len(points) < 100:
        raise ValueError("Observation has fewer than 100 valid cloud points")
    metadata = {
        "camera": camera_record(camera),
        "sensor_profile": profile.record(),
        "sensor_sample": profile_sample.record(),
        "point_count": len(points),
        "mean_sigma_mm": float(np.nanmean(arrays["depth_sigma_mm"])),
        "depth_valid_fraction": float(surface.mean()),
        "peak_residual_mm": float(np.nanmax(residual)),
        "visible_instances": [int(v) for v in np.unique(instance) if v],
        "positive_pixels": int(defect_mask.sum()),
        "rgb_source": "geometry_only_domain_randomized_cast_metal_shading",
        "label_registration": "source-pixel identity preserved through z-buffer",
        "dropout_mask_frame": "ideal_camera_pixels_before_registration",
        "cloud_sampling": "one point per observed valid depth pixel; spacing varies with range",
    }
    return arrays, rgb, cloud, metadata


def _trajectory(defects, identity, state, package):
    paths = []
    if state != "normal":
        defect = defects[identity - 1]
        for root, normal in zip(defect.roots_m, defect.root_normals):
            paths.append(
                {"xyz_m": root.tolist(), "normal_workpiece": normal.tolist()}
            )
    return {
        "schema": "daiyi-nominal-root-band-trajectory-v1",
        "frame": "workpiece",
        "paths": paths,
        "point_count": sum(len(p["xyz_m"]) for p in paths),
        "tool_category": "fixed_abrasive_belt" if paths else "none",
        "tool_assignment_basis": "station assumption; grit, belt width and force uncalibrated",
        "path_scope": "nominal root band supervision; not full coverage or executable TCP",
        "levels": {
            "label_root": True,
            "supervision_nominal_trajectory": bool(paths),
            "reachability_reviewed": False,
            "mujoco_integrated": False,
            "physical_executed": False,
        },
        "process_tilt_deg": 0.0 if paths else None,
        "max_process_tilt_deg_assumption": 2.0,
        "protected_zones": list(package.protection_regions),
        "protected_zone_scope": "declared zones only; absence is not measured permission",
        "normal_cad_is_retained_stock": True,
    }


def _build_case(job):
    output, case, source, config, library = job
    output = Path(output)
    case_id, seed = case["case_id"], case["seed"]
    final = output / "cases" / case_id
    if final.exists():
        return read_completed_case(final)
    started = time.perf_counter()
    package, mesh, features, neighbourhood, surface_index = _worker_load_cad(
        source["package_path"],
        {
            "draft_direction": tuple(case["draft_direction"]),
            "flat_surface_top_band_mm": None,
        },
    )
    if dp.sha256_file(package.mesh_path) != source["mesh_sha256"]:
        raise ValueError(f"Bound CAD hash changed before case {case_id}")
    matrix, translation = geometry_transform(mesh, seed)

    def validate_candidate(defect):
        validate_compact_support(defect)
        if defect.kind in {"burr", "casting_root"}:
            volumes = [
                state_defect(
                    defect, None, matrix, translation, state
                ).mesh.volume
                * 1e9
                for state in STATES[:3]
            ]
            if not (
                volumes[0] > volumes[1] > volumes[2] > 0
                and volumes[0] - volumes[2] > 1e-5
            ):
                raise ValueError(
                    f"Compact stock has no positive bounded removal: {volumes}"
                )

    defects = dp.generate_defects(
        mesh,
        features,
        seed,
        kinds=KINDS,
        neighbourhood=neighbourhood,
        surface_index=surface_index,
        geometry_validator=validate_candidate,
    )
    nominal = trimesh.Trimesh(
        _transform_points(mesh.vertices, matrix, translation),
        mesh.faces,
        process=False,
    )
    geometry_id = _array_hash(nominal.vertices, nominal.faces)
    state_defects = {s: [] for s in STATES if s != "normal"}
    for defect in defects:
        chart = dp.build_local_chart(
            mesh,
            np.vstack(defect.roots_m),
            neighbourhood=neighbourhood,
            surface_index=surface_index,
            draft_direction=features.draft_direction,
        )
        for state in state_defects:
            state_defects[state].append(
                state_defect(defect, chart, matrix, translation, state)
            )
    scenes = {
        s: dp.assemble_scene(nominal, ds) for s, ds in state_defects.items()
    }
    scenes["normal"] = dp.assemble_scene(nominal, [])
    staging = output / "partial" / f"{case_id}-{uuid.uuid4().hex[:12]}"
    staging.mkdir(parents=True)
    np.savez_compressed(
        staging / "nominal_geometry.npz",
        vertices_m=nominal.vertices,
        faces=nominal.faces,
        affine_matrix=matrix,
        affine_translation_m=translation,
    )
    for state, scene in scenes.items():
        # Full deformed scene is saved once per physical state, not once per view.
        np.savez_compressed(
            staging / f"geometry_{state}.npz",
            vertices_m=scene.mesh.vertices,
            faces=scene.mesh.faces,
            residual_mm=scene.vertex_residual_mm,
            face_semantic=scene.face_semantic,
            face_instance=scene.face_instance,
        )
    rows = []
    for identity, defect in enumerate(state_defects["pre"], 1):
        trajectory_id = f"{case_id}:d{identity:02d}"
        for view_index, kind in enumerate(CAMERAS):
            view_id = f"d{identity:02d}_{kind}"
            view_seed = dp._derived_seed(f"{case_id}:{view_id}")
            regime = tuple(dp.SCALED_REGIME_PROFILES)[
                (seed + identity + view_index) % 5
            ]
            profile = dp.SCALED_REGIME_PROFILES[regime]
            sample = profile.draw(np.random.default_rng(view_seed))
            camera_rng = np.random.default_rng(
                dp._derived_seed(f"{case_id}:camera:{view_id}")
            )
            cameras = sample_case_cameras(
                defect,
                (seed * 7 + identity * 73) % 360,
                camera_rng,
                config["image_size"],
            )
            camera, _, weak = cameras[kind]
            camera, camera_selection = observable_camera(
                camera,
                scenes["pre"],
                nominal,
                np.vstack(defect.roots_m).mean(axis=0),
                library,
            )
            normal_depth = company_raster.rasterize(nominal, camera, library)[
                "depth_m"
            ]
            nominal_depth = _nominal_reference(
                mesh, camera, sample, np.random.default_rng(view_seed), library
            )
            reference_id = f"{case_id}_{view_id}_normal"
            for state in STATES:
                sample_id = f"{case_id}_{view_id}_{state}"
                arrays, rgb, cloud, metadata = _render(
                    scenes[state],
                    camera,
                    profile,
                    sample,
                    np.random.default_rng(view_seed),
                    library,
                    nominal_depth,
                    normal_depth,
                )
                row = {
                    "sample_id": sample_id,
                    "directory": f"cases/{case_id}/samples/{sample_id}",
                    **case,
                    "geometry_id": geometry_id,
                    "family_id": source["family_id"],
                    "source_family_id": source["source_family_id"],
                    "source_kind": source["source_kind"],
                    "defect_instance_id": f"{trajectory_id}"
                    if state != "normal"
                    else None,
                    "trajectory_id": trajectory_id,
                    "state_id": state,
                    "view_id": view_id,
                    "reference_id": reference_id,
                    "sample_kind": "normal_hard_negative"
                    if state == "normal"
                    else kind,
                    "defect_kind": "normal"
                    if state == "normal"
                    else defect.kind,
                    "defect_style": "defect_free"
                    if state == "normal"
                    else defect.style,
                    "instance": 0 if state == "normal" else identity,
                    "intermediate_state": state
                    if state in STATES[1:3]
                    else None,
                    "regime": regime,
                    "has_point_cloud": True,
                    "cad_sha256": source["mesh_sha256"],
                    **{
                        k: metadata[k]
                        for k in (
                            "point_count",
                            "mean_sigma_mm",
                            "depth_valid_fraction",
                            "peak_residual_mm",
                            "positive_pixels",
                        )
                    },
                }
                metadata.update(
                    {
                        **row,
                        "dataset_schema": SCHEMA,
                        "weak_alignment": weak,
                        "camera_selection": camera_selection,
                        "defects": [d.record() for d in scenes[state].defects],
                        "scope": {
                            "offline_only": True,
                            "mujoco_used": False,
                            "real_scan": False,
                            "physical_sample": False,
                            "geometry_variation": "affine dimensional variant of one master topology",
                            "removal_model": "same closed defect vertex correspondence; bounded positive contraction",
                            "reachability_reviewed": False,
                        },
                        "normal_reference_scope": "same instantiated geometry and camera, zero defects",
                        "nominal_reference_scope": "parent CAD with synthetic registration/warpage errors",
                    }
                )
                folder = staging / "samples" / sample_id
                dp._write_sample(
                    folder,
                    arrays,
                    rgb,
                    cloud,
                    dp._root_bundle(scenes[state].defects),
                    metadata,
                )
                Image.fromarray(arrays["defect_mask"]).save(
                    folder / "defect_mask.png"
                )
                _atomic_json(
                    folder / "trajectory.json",
                    _trajectory(state_defects["pre"], identity, state, package),
                )
                rows.append(row)
    manifest = {
        "schema": SCHEMA,
        **case,
        "geometry_id": geometry_id,
        "source": source,
        "defect_instances": len(defects),
        "geometry_variation": "unique affine dimensions; parent topology unchanged",
        "geometry_affine_matrix": matrix.tolist(),
        "geometry_affine_translation_m": translation.tolist(),
        "state_geometry_files": {s: f"geometry_{s}.npz" for s in STATES},
        "state_volume_mm3": {
            s: [float(d.mesh.volume * 1e9) for d in ds]
            for s, ds in state_defects.items()
        },
        "original_defects": [d.record() for d in defects],
        "generator_sha256": GENERATOR_SHA256,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "samples": rows,
    }
    _atomic_json(staging / "manifest.json", manifest)
    _sync_tree(staging)
    final.parent.mkdir(exist_ok=True)
    staging.replace(final)
    _sync_directory(final.parent)
    return manifest


def publish_manifests(output, plan):
    """Publish only atomically completed cases, with counts separated by unit."""
    output = Path(output)
    cases = [
        json.loads(p.read_text())
        for p in sorted((output / "cases").glob("*/manifest.json"))
    ]
    samples = [r for case in cases for r in case["samples"]]
    by_cad = {}
    for cad, source in plan["sources"].items():
        selected = [c for c in cases if c["workpiece_id"] == cad]
        cad_rows = [r for c in selected for r in c["samples"]]
        by_cad[cad] = {
            "source_kind": source["source_kind"],
            "split": source["split"],
            "master_cad_count": int(bool(selected)),
            "independent_geometry_instances": len(selected),
            "defect_instances": sum(c["defect_instances"] for c in selected),
            "pose_views": len(cad_rows) // len(STATES),
            "rgbd_records": len(cad_rows),
            "point_clouds": len(cad_rows),
            "physical_samples": 0,
            "real_scans": 0,
        }
    counts = {
        "by_split": dict(Counter(r["split"] for r in samples)),
        "by_cad": dict(Counter(r["workpiece_id"] for r in samples)),
        "by_state": dict(Counter(r["state_id"] for r in samples)),
        "by_regime": dict(Counter(r["regime"] for r in samples)),
        "by_source_kind": dict(Counter(r["source_kind"] for r in samples)),
        "by_draft": dict(Counter(str(c["draft_direction"]) for c in cases)),
    }
    summary = {
        "schema": SCHEMA,
        "total_samples": len(samples),
        "total_point_clouds": len(samples),
        "independent_geometry_instances": len(cases),
        "defect_instances": sum(c["defect_instances"] for c in cases),
        "unique_geometry_hashes": len({c["geometry_id"] for c in cases}),
        "master_cad_count": sum(v["master_cad_count"] for v in by_cad.values()),
        "pose_views": len(samples) // len(STATES),
        "physical_samples": 0,
        "real_scans": 0,
        "mujoco_used": False,
        "planned_cases": len(plan["cases"]),
        "completed_cases": len(cases),
        "complete": len(cases) == len(plan["cases"]),
        "image_size": plan["config"]["image_size"],
        "counts": counts,
        "per_cad_units": by_cad,
        "split_policy": plan["split_policy"],
        "limitations": [
            "All observations are synthetic; no new physical samples or scans.",
            "Independent instances vary affine dimensions, not the parent topology.",
            "Clouds are unprojected observed pixels; they are not uniform submillimetre surface scans.",
            "Material removal is geometric contraction with matched vertex identity, not measured grinding physics.",
            "Nominal root trajectories are supervision; reachability, collisions and TCP execution are unreviewed.",
            "RGB is geometry-only shading, not photorealistic or calibrated to the sample photos.",
        ],
    }
    _atomic_json(output / "manifest.json", {**summary, "samples": samples})
    _atomic_json(output / "summary.json", summary)
    for split in ("train", "val", "test"):
        path = output / f"{split}.jsonl"
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for row in samples:
                if row["split"] == split:
                    stream.write(
                        json.dumps(row, ensure_ascii=False, allow_nan=False)
                        + "\n"
                    )
        temporary.replace(path)
    return summary


def generate(output, *, workers=14, limit_cases=None, **plan_options):
    """Generate pending case shards with single-threaded numerical libraries."""
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[name] = "1"
    os.environ["MUJOCO_GL"] = "egl"
    output = Path(output).resolve()
    plan = create_plan(output, **plan_options)
    bound = _bind_sources(output, plan)
    for folder in sorted((output / "cases").glob("*")):
        read_completed_case(folder)
    publish_manifests(output, plan)
    jobs = [
        (
            str(output),
            case,
            bound[case["workpiece_id"]],
            plan["config"],
            plan["renderer_path"],
        )
        for case in plan["cases"]
        if case["workpiece_id"] in bound
        and not (output / "cases" / case["case_id"] / "manifest.json").exists()
    ]
    if limit_cases is not None:
        jobs = jobs[:limit_cases]
    started = time.perf_counter()
    errors = []
    if jobs:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=max(1, min(16, workers, len(jobs))),
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor:
            pending = {
                executor.submit(_build_case, job): job[1] for job in jobs
            }
            for index, future in enumerate(
                concurrent.futures.as_completed(pending), 1
            ):
                case = pending[future]
                try:
                    result = future.result()
                    status = {
                        "case_id": case["case_id"],
                        "records": len(result["samples"]),
                        "case_seconds": result["elapsed_seconds"],
                    }
                except Exception as error:
                    status = {"case_id": case["case_id"], "error": repr(error)}
                    errors.append(status)
                    _atomic_json(
                        output / "failures" / f"{case['case_id']}.json", status
                    )
                print(
                    json.dumps(
                        {
                            **status,
                            "jobs_done": index,
                            "jobs_total": len(jobs),
                            "elapsed_seconds": round(
                                time.perf_counter() - started, 1
                            ),
                        }
                    ),
                    flush=True,
                )
                if index % 14 == 0:
                    publish_manifests(output, plan)
    summary = publish_manifests(output, plan)
    if errors:
        raise RuntimeError(
            f"{len(errors)} case jobs failed; see {output / 'failures'}"
        )
    return summary


def audit_dataset(output, *, full=False):
    """Check actual bundle files, paired identities and grouped split isolation."""
    output = Path(output).resolve()
    plan = json.loads((output / "plan.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    samples = manifest["samples"]
    errors, geometries, groups, count, points = [], set(), {}, 0, 0
    ids = {r["sample_id"] for r in samples}
    if len(ids) != len(samples):
        errors.append("duplicate sample IDs")
    for case in plan["cases"]:
        path = output / "cases" / case["case_id"] / "manifest.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        geometries.add(record["geometry_id"])
        volumes = record["state_volume_mm3"]
        if any(
            not (p >= r >= t > 0)
            for p, r, t in zip(
                volumes["pre"], volumes["rough_residual"], volumes["thin_stock"]
            )
        ):
            errors.append(f"non-monotonic stock volumes: {case['case_id']}")
    for index, row in enumerate(samples):
        folder = output / row["directory"]
        for name in REQUIRED_FILES:
            if not (folder / name).is_file():
                errors.append(f"missing {folder / name}")
        if row["reference_id"] not in ids:
            errors.append(f"missing normal reference {row['sample_id']}")
        for key in (
            "source_family_id",
            "case_id",
            "geometry_id",
            "trajectory_id",
        ):
            groups.setdefault((key, str(row[key])), set()).add(row["split"])
        count += 1
        if full or index % 36 == 0:
            with np.load(folder / "arrays.npz", allow_pickle=False) as arrays:
                surface = arrays["surface"]
                with np.load(
                    folder / "points.npz", allow_pickle=False
                ) as cloud:
                    rc = cloud["source_pixels_rc"]
                    assert (
                        len(cloud["points_m"])
                        == int(surface.sum())
                        == row["point_count"]
                    )
                    np.testing.assert_array_equal(
                        cloud["semantic"],
                        arrays["semantic"][rc[:, 0], rc[:, 1]],
                    )
                    np.testing.assert_array_equal(
                        cloud["defect_mask"],
                        arrays["defect_mask"][rc[:, 0], rc[:, 1]],
                    )
                    assert np.isfinite(cloud["points_m"]).all()
            trajectory = json.loads((folder / "trajectory.json").read_text())
            if row["state_id"] == "normal" and trajectory["point_count"] != 0:
                errors.append(
                    f"normal trajectory not empty: {row['sample_id']}"
                )
            if row["state_id"] != "normal" and trajectory["point_count"] == 0:
                errors.append(
                    f"positive nominal trajectory empty: {row['sample_id']}"
                )
        points += row["point_count"]
    errors.extend(
        f"split leakage {key}"
        for key, value in groups.items()
        if len(value) != 1
    )
    if len(geometries) != manifest["completed_cases"]:
        errors.append("geometry instances are not independently hashed")
    result = {
        "schema": SCHEMA,
        "mode": "full" if full else "files_all_arrays_one_per_case",
        "record_files_checked": count,
        "unique_geometry_instances": len(geometries),
        "point_count_from_manifest": points,
        "zero_group_leakage": not any(len(v) != 1 for v in groups.values()),
        "errors": errors,
        "passed": not errors,
        "physical_validation": False,
        "reachability_reviewed": False,
    }
    _atomic_json(output / "audit.json", result)
    if errors:
        raise ValueError(f"Dataset audit failed: {errors[:5]}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sample-cads")
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--case-scale", type=float, default=1.0)
    parser.add_argument("--seed-base", type=int, default=2027000000)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--height", type=int, default=288)
    parser.add_argument("--limit-cases", type=int)
    parser.add_argument(
        "--mode", choices=("generate", "prepare", "audit"), default="generate"
    )
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args(argv)
    options = dict(
        sample_cads=args.sample_cads,
        case_scale=args.case_scale,
        seed_base=args.seed_base,
        image_size=(args.width, args.height),
    )
    if args.mode == "audit":
        result = audit_dataset(args.output, full=args.full)
    elif args.mode == "prepare":
        result = create_plan(args.output, **options)
    else:
        result = generate(
            args.output,
            workers=args.workers,
            limit_cases=args.limit_cases,
            **options,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
