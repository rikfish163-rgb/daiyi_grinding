"""Reproducible company-sample acquisition matrix and separate controls.

Run with ``python -m daiyi_grinding.sample_acquisition_run --output NEW_CHILD``.
No simulator, robot, optical SDK or trained model is used.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import trimesh
from scipy.spatial import cKDTree

from . import project
from .sample_acquisition import (
    MISSING_REASONS,
    POSE_DIRECTIONS,
    SAMPLE_IDS,
    CameraCalibration,
    Condition,
    NoiseModel,
    acquisition_schedule,
    camera_transform,
    evaluate_coverage,
    independent_seed,
    observe_surface,
    render_mesh,
    repeat_statistics,
    surface_reference,
)

COMPANY_ROOT = (
    project.RUNS / "enterprise_offline_20261123/company_expansion_20261202"
)
ACQUISITION_ROOT = COMPANY_ROOT / "acquisition"
DEFAULT_CAD_ROOT = COMPANY_ROOT / "sample_cads"
SOURCE_DOCUMENTS = (
    project.ROOT
    / "feishu_docs/工件样品概况__wiki-PgR0wKBsZitEVtk7LSzchUaKn5c.md",
    project.ROOT / "docs/field_data_collection_20261127.md",
    project.ROOT / "docs/hardware_reconciliation_20261120.md",
    project.ROOT
    / "feishu_docs/3D相机的使用__wiki-SNEFwM9pEitxaykEJfQcDZGnnwb.md",
    project.ROOT
    / "feishu_docs/戴屹数据采集设备__wiki-NZOewZ26Ai9D8gkVcSZcclhUnzf.md",
    project.ROOT
    / "attachments/AT-S1000-05C-S1-M_CN__file-EC96b88GhoLCfHx5IGLcjR2Fnda.pdf",
)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _csv(path, records):
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _ply(path, points):
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        "comment simulated camera coordinates, metres\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\nend_header\n"
    ).encode("ascii")
    with Path(path).open("xb") as stream:
        stream.write(header)
        stream.write(np.asarray(points, dtype="<f4").tobytes())


def _dense_curve(points):
    points = np.asarray(points, float)
    rows = []
    for a, b in zip(points[:-1], points[1:]):
        segments = max(1, int(np.ceil(np.linalg.norm(b - a) / 0.0005)))
        rows.extend(np.linspace(a, b, segments, endpoint=False))
    rows.append(points[-1])
    return np.asarray(rows)


def _reference(mesh, geometry, seed, count):
    roots = geometry["candidate_roots"]
    trees = {
        root["name"]: cKDTree(_dense_curve(root["points_m"])) for root in roots
    }

    def distance(points):
        return np.minimum.reduce(
            [tree.query(points)[0] for tree in trees.values()]
        )

    regions = {
        "whole_surface": lambda points, _: np.ones(len(points), bool),
        "normal_surface": lambda points, _: distance(points) > 0.008,
        "candidate_root_region": lambda points, _: distance(points) <= 0.004,
        "nominal_edge_band": lambda points, _: distance(points) <= 0.0015,
    }
    definitions = {
        "whole_surface": "完整名义网格的面积均匀样本；含不可见背面、内腔和底面。",
        "normal_surface": "距候选根部曲线超过8 mm的名义保留表面，不是缺陷分类结果。",
        "candidate_root_region": "距metadata候选曲线不超过4 mm的表面；根部位置未经实物确认。",
        "nominal_edge_band": "距同一候选曲线不超过1.5 mm的名义边缘带；不代表照片中的真实薄片。",
    }
    for name, tree in trees.items():
        regions[f"root_{name}"] = lambda points, _, tree=tree: (
            tree.query(points)[0] <= 0.004
        )
        definitions[f"root_{name}"] = (
            f"候选曲线{name}的4 mm邻域；normal_stock_at_root，removal_authorized=false。"
        )
    reference = surface_reference(
        mesh, regions, definitions, seed=seed, count=count
    )
    for root in roots:
        curve = np.asarray(root["points_m"], float)
        if np.linalg.norm(curve[0] - curve[-1]) < 1e-6:
            curve = curve[:-1]
        reference.root_sector_ids[root["name"]] = cKDTree(curve).query(
            reference.points_m
        )[1]
    return reference


def _load_inputs(cad_root):
    meshes, geometries, files = {}, {}, []
    for sample_id in SAMPLE_IDS:
        mesh_path = cad_root / f"wp_{sample_id}_c0.stl"
        geometry_path = cad_root / f"wp_{sample_id}_geometry.json"
        package_path = cad_root / f"wp_{sample_id}.json"
        geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
        package = json.loads(package_path.read_text(encoding="utf-8"))
        if geometry["units"] != "m" or geometry["workpiece_id"] != sample_id:
            raise ValueError(
                f"Unexpected nominal mesh units/identity: {geometry_path}"
            )
        if package["cad_sha256"] != _sha256(mesh_path):
            raise ValueError(f"Nominal package mesh hash mismatch: {sample_id}")
        mesh = trimesh.load(mesh_path, file_type="stl", process=True)
        if (
            not mesh.is_watertight
            or not mesh.is_winding_consistent
            or mesh.volume <= 0
        ):
            raise ValueError(
                f"Nominal STL must reload as a closed oriented solid: {sample_id}"
            )
        if not np.allclose(
            mesh.extents * 1000, geometry["outer_extents_mm"], atol=0.02
        ):
            raise ValueError(f"Nominal STL envelope mismatch: {sample_id}")
        for root in geometry["candidate_roots"]:
            points = np.asarray(root["points_m"], float)
            if (
                points.ndim != 2
                or points.shape[1] != 3
                or not np.isfinite(points).all()
                or root["removal_authorized"]
            ):
                raise ValueError(
                    f"Invalid or unexpectedly authorized candidate root: {sample_id}"
                )
        meshes[sample_id], geometries[sample_id] = mesh, geometry
        files.extend([mesh_path, geometry_path, package_path])
    return meshes, geometries, files


def _bind_sources(output, input_files):
    sources = [
        *SOURCE_DOCUMENTS,
        project.SOURCE / "sample_castings.py",
        project.SOURCE / "sample_acquisition.py",
        Path(__file__),
        project.ROOT / "tests/test_sample_acquisition.py",
        project.ROOT / "tests/test_sample_acquisition_run.py",
        *input_files,
    ]
    snapshot = output / "source_snapshot"
    snapshot.mkdir()
    records = []
    for index, source in enumerate(sources):
        destination = snapshot / f"{index:02d}_{source.name}"
        shutil.copyfile(source, destination)
        records.append(
            {
                "path": str(source),
                "sha256": _sha256(source),
                "snapshot": str(destination.relative_to(output)),
                "bytes": source.stat().st_size,
            }
        )
    _json(output / "source_bindings.json", records)
    return records


def _save_reference(output, sample_id, reference):
    directory = output / "evaluation" / sample_id
    directory.mkdir(parents=True)
    np.savez_compressed(
        directory / "surface_reference.npz",
        points_m=reference.points_m,
        face_index=reference.face_index,
        **{f"region_{name}": mask for name, mask in reference.regions.items()},
        **{
            f"root_sector_{name}": values
            for name, values in reference.root_sector_ids.items()
        },
    )
    _json(
        directory / "regions.json",
        {
            "role": "evaluation_only_never_observed_points",
            "sampling": "area_uniform_triangle_samples",
            "count": len(reference.points_m),
            "regions": reference.region_definitions,
            "counts": {
                name: int(mask.sum())
                for name, mask in reference.regions.items()
            },
            "removal_authorized": False,
        },
    )


def _save_camera(output, name, transform, calibration, source_mesh_sha):
    record = {
        **calibration.record(),
        "T_camera_workpiece_m": transform.tolist(),
        "T_workpiece_camera_m": np.linalg.inv(transform).tolist(),
        "extrinsics_kind": "known_synthetic_rigid_transform_not_field_calibration",
        "standoff_definition": "minimum_nominal_vertex_camera_Z_m",
        "source_nominal_mesh_sha256": source_mesh_sha,
    }
    path = output / "calibration" / f"{name}.json"
    _json(path, record)
    return {"path": str(path.relative_to(output)), "sha256": _sha256(path)}


def _capture(
    output,
    capture_id,
    condition,
    repeat_id,
    dataset,
    surface,
    transform,
    calibration,
    noise,
    seed,
    reference,
    mesh,
    camera_record,
    *,
    missing_mask=None,
    extra_metadata=None,
):
    observation = observe_surface(
        surface, transform, calibration, noise, seed, missing_mask=missing_mask
    )
    covered, visible, metrics = evaluate_coverage(
        mesh, reference, surface, observation, transform, calibration
    )
    directory = output / "captures" / dataset / capture_id
    directory.mkdir(parents=True)
    raw = directory / "raw_depth_cloud.npz"
    np.savez_compressed(
        raw,
        depth_m=observation.depth_m,
        missing_reason=observation.missing_reason,
        pixels_uv=observation.pixels_uv,
        points_camera_m=observation.points_camera_m,
        points_workpiece_m=observation.points_workpiece_m,
    )
    _ply(directory / "points_camera_m.ply", observation.points_camera_m)
    np.savez_compressed(
        directory / "evaluation_masks.npz",
        covered_reference_samples=covered,
        visible_reference_samples=visible,
    )
    hit_count = int(np.isfinite(surface.depth_m).sum())
    valid = len(observation.points_camera_m)
    row = {
        "capture_id": capture_id,
        "condition_id": condition.condition_id,
        "sample_id": condition.sample_id,
        "sample_identity": f"photo_proxy_{condition.sample_id}",
        "distance_mm": condition.distance_mm,
        "pose_id": condition.pose_id,
        "extra_repeat_id": repeat_id,
        "dataset": dataset,
        "source_kind": "simulated_camera_observation",
        "physical_sample_serial": None,
        "rng_seed": seed,
        "noise_model": asdict(noise),
        "calibration": camera_record,
        "source_nominal_mesh_sha256": camera_record["nominal_mesh_sha256"],
        "raw_depth_cloud": str(raw.relative_to(output)),
        "raw_depth_cloud_sha256": _sha256(raw),
        "geometric_hit_pixels": hit_count,
        "valid_points": valid,
        "missing_hit_pixels": hit_count - valid,
        "missing_fraction_of_geometric_hits": (1 - valid / hit_count)
        if hit_count
        else None,
        "image_empty": valid == 0,
        "injected_mask_pixels": int((observation.missing_reason == 5).sum()),
        "missing_reason_counts": {
            meaning: int((observation.missing_reason == code).sum())
            for code, meaning in MISSING_REASONS.items()
        },
        "evaluation_regions": metrics,
        "covered_reference_samples": int(covered.sum()),
        "simulated_frame_bias_m": observation.frame_bias_m,
    }
    row["root_curve_bins"] = {}
    for name, bin_ids in reference.root_sector_ids.items():
        mask = reference.regions[f"root_{name}"]
        count = int(bin_ids.max()) + 1
        reference_counts = np.bincount(bin_ids[mask], minlength=count)
        covered_counts = np.bincount(bin_ids[mask & covered], minlength=count)
        row["root_curve_bins"][name] = {
            "definition": "nearest_metadata_curve_node_4mm_surface_neighbourhood",
            "reference_samples_by_bin": reference_counts.tolist(),
            "covered_samples_by_bin": covered_counts.tolist(),
            "bins_with_reference_samples": int((reference_counts > 0).sum()),
            "bins_with_observed_samples": int((covered_counts > 0).sum()),
            "missing_bin_ids": np.flatnonzero(
                (reference_counts > 0) & (covered_counts == 0)
            ).tolist(),
            "bins_without_reference_samples": np.flatnonzero(
                reference_counts == 0
            ).tolist(),
        }
    if extra_metadata:
        row.update(extra_metadata)
    _json(directory / "capture.json", row)
    print(
        f"{dataset}/{capture_id}: valid={valid}, missing_hit={hit_count - valid}",
        flush=True,
    )
    return row, observation, covered


def _synthetic_sheet_scene(nominal, geometry):
    """Add an explicitly synthetic 0.4 mm thick, 6 mm high upper-root ribbon."""
    root = next(
        root
        for root in geometry["candidate_roots"]
        if root["name"] == "upper_interface"
    )
    points = np.asarray(root["points_m"], float)
    if np.linalg.norm(points[-1] - points[0]) < 1e-6:
        points = points[:-1]
    tangent = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    across = np.cross(tangent, [0.0, 0.0, 1.0])
    across /= np.linalg.norm(across, axis=1)[:, None]
    base = points - [0, 0, 0.0005]
    top = points + [0, 0, 0.006]
    vertices = np.stack(
        [
            base - across * 0.0002,
            base + across * 0.0002,
            top + across * 0.0002,
            top - across * 0.0002,
        ],
        axis=1,
    ).reshape(-1, 3)
    faces = []
    for index in range(len(points)):
        next_index = (index + 1) % len(points)
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
            quad = [
                4 * index + a,
                4 * next_index + a,
                4 * next_index + b,
                4 * index + b,
            ]
            faces.extend(
                [[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]]
            )
    sheet = trimesh.Trimesh(vertices, np.asarray(faces), process=True)
    sheet.fix_normals()
    if not sheet.is_watertight or not sheet.is_winding_consistent:
        raise ValueError(
            "Synthetic sheet control must be a closed oriented solid"
        )
    combined = trimesh.util.concatenate([nominal, sheet])
    first_sheet_face = len(nominal.faces)
    return (
        combined,
        first_sheet_face,
        {
            "source_kind": "synthetic_thin_sheet_control",
            "root": root["name"],
            "thickness_mm": 0.4,
            "height_above_candidate_curve_mm": 6.0,
            "attachment_overlap_mm": 0.5,
            "nominal_mesh_unchanged": True,
            "assembly": "separate_closed_sheet_overlapping_nominal_at_root_no_boolean_union",
            "first_sheet_face_index": first_sheet_face,
            "removal_authorized": False,
            "real_defect_geometry": False,
        },
    )


def _thin_controls(
    output, nominal, geometry, calibration, noise, seed, count, nominal_sha
):
    mesh, first_sheet_face, construction = _synthetic_sheet_scene(
        nominal, geometry
    )
    regions = {
        "whole_surface": lambda points, faces: np.ones(len(points), bool),
        "normal_surface": lambda points, faces: faces < first_sheet_face,
        "synthetic_thin_sheet": lambda points, faces: faces >= first_sheet_face,
        "synthetic_sheet_root": lambda points, faces: (
            (faces >= first_sheet_face) & (points[:, 2] < 0.151)
        ),
        "synthetic_thin_tip": lambda points, faces: (
            (faces >= first_sheet_face) & (points[:, 2] >= 0.152)
        ),
    }
    definitions = {
        "whole_surface": "名义工件与有厚度合成薄片共同组成的三维表面。",
        "normal_surface": "原名义CAD表面；另加薄片不会改变其保留属性。",
        "synthetic_thin_sheet": "0.4 mm厚、候选曲线之上6 mm的独立闭合薄片表面。",
        "synthetic_sheet_root": "合成薄片面且Z<151 mm，仅用于本固定模型对照。",
        "synthetic_thin_tip": "合成薄片面且Z>=152 mm，仅用于本固定模型对照。",
    }
    reference = surface_reference(
        mesh,
        regions,
        definitions,
        seed=independent_seed(seed, 4, 0),
        count=max(60000, count),
    )
    _save_reference(output, "s03_synthetic_sheet_control", reference)
    evaluation_dir = output / "evaluation" / "s03_synthetic_sheet_control"
    np.savez_compressed(
        evaluation_dir / "scene_mesh.npz",
        vertices_m=mesh.vertices,
        faces=mesh.faces,
    )
    _json(evaluation_dir / "construction.json", construction)
    condition = Condition("s03", 450, "oblique")
    rows = []
    for view in ("primary", "opposite"):
        opposite = view == "opposite"
        transform = camera_transform(nominal, condition, opposite=opposite)
        name = f"{condition.condition_id}_thin_control_{view}"
        camera_record = _save_camera(
            output, name, transform, calibration, nominal_sha
        )
        camera_record["nominal_mesh_sha256"] = nominal_sha
        surface = render_mesh(mesh, transform, calibration)
        sheet_pixels = surface.face_index >= first_sheet_face
        pixel_columns = np.nonzero(sheet_pixels)[1]
        missing_mask = np.zeros(surface.depth_m.shape, bool)
        if len(pixel_columns):
            median_column = float(np.median(pixel_columns))
            missing_mask = sheet_pixels & (
                np.indices(sheet_pixels.shape)[1] <= median_column
            )
        np.savez_compressed(
            evaluation_dir / f"{view}_render_and_missing_mask.npz",
            ideal_depth_m=surface.depth_m,
            face_index=surface.face_index,
            injected_missing_mask=missing_mask,
        )
        paired_seed = independent_seed(seed, 3, int(opposite))
        for variant in ("complete_projected_return", "missing_segment"):
            row, _, covered = _capture(
                output,
                f"{name}_{variant}",
                condition,
                0,
                "thin_sheet_control",
                surface,
                transform,
                calibration,
                noise,
                paired_seed,
                reference,
                mesh,
                camera_record,
                missing_mask=missing_mask
                if variant == "missing_segment"
                else None,
                extra_metadata={
                    "control_variant": variant,
                    "view": view,
                    "coupling": "same_noise_realization_paired_mask_ablation_not_independent_repeats",
                    "synthetic_sheet_construction": construction,
                    "visible_sheet_pixels_before_dropout": int(
                        sheet_pixels.sum()
                    ),
                    "control_mask_area_pixels": int(missing_mask.sum())
                    if variant == "missing_segment"
                    else 0,
                    "candidate_segment_mask_pixels": int(missing_mask.sum()),
                },
            )
            rows.append(row)
    _json(output / "thin_sheet_controls.json", rows)
    return rows


def _range(values):
    values = np.asarray([value for value in values if value is not None], float)
    return (
        {
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "mean": float(values.mean()),
        }
        if len(values)
        else None
    )


def _fraction(mask, covered):
    return float(covered[mask].mean()) if mask.any() else None


def _percent(value):
    return f"{value:.2%}" if value is not None else "无参考样本"


def _repeat_mm(value):
    return f"{value:.6f}" if value is not None else "无共同有效像素"


def _write_report(output, summary, primary, fusion, controls):
    repeat = summary["ten_extra_repeats"]
    lines = [
        "# 公司样品相机观测离线采集验证",
        "",
        "本轮完成三种照片外形名义网格的28次相机观测：18个不同配置，以及工件3在450 mm、oblique姿态下额外10次独立噪声重复。不是28件工件，也不是现场采样。主矩阵、对侧补采和合成薄片对照的分母分别列出。",
        "",
        "双侧融合仍未补齐全部候选根部。主矩阵中覆盖完全缺失的名义边缘带配置为："
        + ("、".join(summary["missing_edge_primary_frames"]) or "无")
        + "。有效点数不能替代局部根部与边缘覆盖检查。",
        "",
        "## 数据与相机来源",
        "",
        "使用 `sample_castings.materialize_sample_castings(output, variants_per_family=0)` 生成并经STL重载检查的 `wp_s01_c0.stl`、`wp_s02_c0.stl`、`wp_s03_c0.stl`，单位为米。快照保存实际网格、geometry元信息、包和SHA256；名义CAD基于照片及约尺寸，内腔、壁厚与孔径仍为建模假设。",
        "",
        "相机来源是《工件样品概况》和S1-M厂家PDF：450 mm处435×260 mm视场、1936×1464分辨率、0.045 mm单点重复精度、300–600 mm工作距离、典型0.6 s。硬件核对文档另有S2-C型号记录，尚未确认现场铭牌，本轮不将两者等同。",
        "",
        f"实际计算分辨率为{summary['camera']['width']}×{summary['camera']['height']}，主点在像素中心，fx/fy分别由两个视场方向独立缩放，零畸变为假设。主矩阵全程使用同一套内参。300/450 mm指相机坐标中最近名义网格顶点的Z距离，不是包围盒中心距离；相机光轴穿过包围盒中心，三种方向记录于summary.json。",
        "",
        "高斯轴向噪声在450 mm处取σ=0.045 mm并按距离平方缩放，另加σ=0.015 mm的公共帧偏置。固定姿态不施加拆装扰动。基础、掠射和边界丢点系数分别为0.02、0.35、0.25；入射余弦小于0.12时拒绝。上述噪声、距离规律、反光与缺测近似均未做实物识别，未模拟结构光双目投影器、曝光、RGB或材质光学。",
        "",
        "已读取现有现场采集需求、设备与SDK使用文档。当前工作区不存在独立的 `field_data_collection/` 导出目录，不能声称获得该目录原始点云；以已有需求文档作字段与流程参照。既有六视角手动采集记录缺位姿/角度，不能充当本轮外参或实测噪声。",
        "",
        "## 观测与覆盖定义",
        "",
        "CPU透视光栅渲染真实三角面，逐像素按透视正确的1/Z插值保留首个命中面。先遮挡后判量程与丢点；被挡区域、画面外、无交点和空返回不补点。原始NaN深度、缺测原因、UV对应关系、相机点云和工件点云均保留。观测点只来自带噪深度反投影，不以真值表面重采样替代相机。",
        "",
        "覆盖分母是每件网格固定的面积均匀表面样本，含背面、内腔与底面；原始样本、区域掩膜及每帧覆盖掩膜在evaluation/与captures/。样本必须对应首个命中面的局部平面/法向，且与有效测量点距离≤1.5 mm才算覆盖，排除距离很近的薄片背面。10 μm局部平面容差在曲面轮廓可能保守低估可见率。真值只进入独立评估。",
        "",
        "根部为metadata候选曲线4 mm邻域，名义边缘带为1.5 mm邻域，正常表面距候选曲线超过8 mm。候选根部不等于实物去除边界，所有正常唇缘、裙边、法兰、支承及孔口仍为保留结构。名义网格不含照片中未经确认的薄片，因此主矩阵不能直接说明真实薄片可见性。",
        "",
        "## 18个配置",
        "",
        "缺测率只对几何首命中像素计算，背景空射线另列于每帧missing_reason_counts，避免把背景误算为材质丢点。覆盖率分母始终包含整个对应ROI的可见与不可见部分。",
        "",
        "| 条件ID | 有效点 | 几何命中内缺测 | 正常面覆盖 | 候选根部覆盖 | 名义边缘带覆盖 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in primary:
        region = row["evaluation_regions"]
        lines.append(
            f"| {row['condition_id']} | {row['valid_points']} | {_percent(row['missing_fraction_of_geometric_hits'])} | {_percent(region['normal_surface']['effective_coverage_fraction'])} | {_percent(region['candidate_root_region']['effective_coverage_fraction'])} | {_percent(region['nominal_edge_band']['effective_coverage_fraction'])} |"
        )
    lines += [
        "",
        "工件2环向候选曲线按最近metadata曲线节点分成48段。下表只计有参考样本的段；任一段内至少有一个覆盖样本即为该段被观测，不等于整段连续成像。未观测段号及每段原始计数保留在每帧capture.json。",
        "",
        "| 工件2条件 | 有观测样本的段 | 有参考样本的段 | 无观测段号 |",
        "| --- | ---: | ---: | --- |",
    ]
    for row in primary:
        if row["sample_id"] == "s02":
            for bins in row["root_curve_bins"].values():
                lines.append(
                    f"| {row['condition_id']} | {bins['bins_with_observed_samples']} | {bins['bins_with_reference_samples']} | {','.join(map(str, bins['missing_bin_ids']))} |"
                )
    lines += [
        "",
        "## 同姿态额外10次重复",
        "",
        f"固定条件为s03_d450_oblique，10次额外重复的有效点数范围{repeat['valid_points_min']}–{repeat['valid_points_max']}，均值{repeat['valid_points_mean']:.2f}，样本标准差{repeat['valid_points_sample_std']:.2f}点。10帧共同有效像素数{repeat['all_frame_common_pixels']}，其逐像素深度样本标准差中位数{_repeat_mm(repeat['repeat_depth_std_common_median_mm'])} mm、P95 {_repeat_mm(repeat['repeat_depth_std_common_p95_mm'])} mm。",
        "",
        "逐像素标准差采用ddof=1，只在至少两次有效时计算；从未有效的像素均值/标准差仍为NaN。主矩阵中同一条件的首次采集与额外10次合计11帧，另存独立统计，不混入10次重复分母。每次使用独立PCG64种子，外参和设置完全相同；本轮只验证噪声/丢点重复波动，不代表装夹重复性。",
        "",
        "| 额外重复ID | 噪声种子 | 有效点 | 根部覆盖 | 边缘带覆盖 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["extra_repeat_rows"]:
        lines.append(
            f"| {row['capture_id']} | {row['rng_seed']} | {row['valid_points']} | {_percent(row['root_coverage'])} | {_percent(row['edge_coverage'])} |"
        )
    lines += [
        "",
        "## 单侧与双侧观测融合",
        "",
        "另采18帧相反水平方向、相同仰角的观测；此分母为18次补充采集，不计入28次。双侧只合并两份有效反投影点和覆盖并集，不插值、不补洞、不使用名义表面填充。使用已知合成外参，不包含现场标定误差或ICP误差。",
        "",
        "| 条件ID | 单侧正常面 | 双侧正常面 | 单侧根部 | 双侧根部 | 双侧仍缺根部样本 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in fusion:
        lines.append(
            f"| {row['condition_id']} | {_percent(row['single_normal_coverage'])} | {_percent(row['dual_normal_coverage'])} | {_percent(row['single_root_coverage'])} | {_percent(row['dual_root_coverage'])} | {row['dual_root_missing_samples']} |"
        )
    lines += [
        "",
        "## 合成薄片完整/缺段小对照",
        "",
        "在工件3顶部候选接口上另加闭合薄片：厚0.4 mm、曲线之上高6 mm、根部重叠0.5 mm，名义CAD保持原样。正反两个相机方向分别保存完整投影返回和局部缺段，共4个受控输出、2个独立噪声实现；配对使用同一深度噪声，只把可见薄片像素左半段标为缺测，以隔离缺段影响。不是4次独立实采，也不是实体薄片验证。完整仅表示未额外删除可见薄片，几何自遮挡始终保留。",
        "",
        "| 视向 | 对照 | 有效点 | 合成薄片有效覆盖 | 合成根部覆盖 | 合成薄顶覆盖 | 注入缺段像素 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in controls:
        regions = row["evaluation_regions"]
        lines.append(
            f"| {row['view']} | {row['control_variant']} | {row['valid_points']} | {_percent(regions['synthetic_thin_sheet']['effective_coverage_fraction'])} | {_percent(regions['synthetic_sheet_root']['effective_coverage_fraction'])} | {_percent(regions['synthetic_thin_tip']['effective_coverage_fraction'])} | {row['injected_mask_pixels']} |"
        )
    lines += [
        "",
        "## 复现与验证范围",
        "",
        "```bash",
        "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl \\",
        ".venv/bin/python -m daiyi_grinding.sample_acquisition_run \\",
        f"  --output {ACQUISITION_ROOT}/NEW_RUN \\",
        f"  --cad-root {summary['cad_root']} --seed {summary['base_seed']} \\",
        f"  --width {summary['camera']['width']} --height {summary['camera']['height']} \\",
        f"  --reference-count {summary['reference_count_per_nominal']}",
        "```",
        "",
        "输出必须是acquisition/下不存在的新目录，拒绝覆盖。source_snapshot/保留实际输入、实现、专项测试与规格文档；source_bindings.json绑定哈希；capture_plan.csv固定28次条件与重复号；calibration/保留每种视向的完整K、双向刚性变换和单位；captures/保存单视角原始数据。summary.json与CSV包含全部数字，repeat_statistics*.npz保留重复统计。",
        "",
        "本轮无MuJoCo、无机器人运动、无训练权重或默认配置变更。只验证照片近似网格上的投影、遮挡、简化噪声与数据保存。未覆盖现场铭牌确认、标定、结构光解码、真实反光薄片、材料去除边界、独立量具精度或企业实测验收，也不能将面积覆盖率当作0.10 mm定位或±0.30 mm磨削放行。",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_experiment(
    output,
    *,
    cad_root=DEFAULT_CAD_ROOT,
    seed=20261202,
    width=484,
    height=366,
    reference_count=30000,
):
    """Run 28 primary frames, 18 opposite-side supplements and four controls."""
    output = Path(output).resolve()
    if output == ACQUISITION_ROOT.resolve() or not output.is_relative_to(
        ACQUISITION_ROOT.resolve()
    ):
        raise ValueError(
            "Output must be a new child of the acquisition directory"
        )
    if output.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing acquisition output: {output}"
        )
    if type(seed) is not int or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    if type(reference_count) is not int or reference_count < 100:
        raise ValueError("Reference count must be an integer >= 100")
    calibration = CameraCalibration(width, height)
    noise = NoiseModel()
    cad_root = Path(cad_root).resolve()
    meshes, geometries, input_files = _load_inputs(cad_root)
    started = time.perf_counter()
    output.mkdir(parents=True)
    (output / "calibration").mkdir()
    sources = _bind_sources(output, input_files)
    mesh_hashes = {
        sample_id: _sha256(cad_root / f"wp_{sample_id}_c0.stl")
        for sample_id in SAMPLE_IDS
    }
    references = {}
    for index, sample_id in enumerate(SAMPLE_IDS):
        reference = _reference(
            meshes[sample_id],
            geometries[sample_id],
            independent_seed(seed, 0, index),
            reference_count,
        )
        references[sample_id] = reference
        _save_reference(output, sample_id, reference)
        np.savez_compressed(
            output / "evaluation" / sample_id / "rendered_mesh_arrays.npz",
            vertices_m=meshes[sample_id].vertices,
            faces=meshes[sample_id].faces,
        )
    schedule = acquisition_schedule()
    plan = [
        {
            "capture_id": f"{condition.condition_id}_a{repeat:02d}",
            "condition_id": condition.condition_id,
            "sample_id": condition.sample_id,
            "distance_mm": condition.distance_mm,
            "pose_id": condition.pose_id,
            "extra_repeat_id": repeat,
            "dataset": "matrix" if not repeat else "extra_repeat",
            "rng_seed": independent_seed(seed, 1, index),
        }
        for index, (condition, repeat) in enumerate(schedule)
    ]
    _csv(output / "capture_plan.csv", plan)
    primary_rows, primary_cache, surfaces, repeats = [], {}, {}, []
    fixed_base = None
    for (condition, repeat), planned in zip(schedule, plan):
        mesh = meshes[condition.sample_id]
        if condition.condition_id not in surfaces:
            transform = camera_transform(mesh, condition)
            surface = render_mesh(mesh, transform, calibration)
            camera_record = _save_camera(
                output,
                condition.condition_id,
                transform,
                calibration,
                mesh_hashes[condition.sample_id],
            )
            camera_record["nominal_mesh_sha256"] = mesh_hashes[
                condition.sample_id
            ]
            np.savez_compressed(
                output
                / "evaluation"
                / condition.sample_id
                / f"{condition.condition_id}_render.npz",
                ideal_depth_m=surface.depth_m,
                face_index=surface.face_index,
                incidence_cosine=surface.incidence_cosine,
            )
            surfaces[condition.condition_id] = (
                surface,
                transform,
                camera_record,
            )
        surface, transform, camera_record = surfaces[condition.condition_id]
        row, observation, covered = _capture(
            output,
            planned["capture_id"],
            condition,
            repeat,
            planned["dataset"],
            surface,
            transform,
            calibration,
            noise,
            planned["rng_seed"],
            references[condition.sample_id],
            mesh,
            camera_record,
        )
        primary_rows.append(row)
        if not repeat:
            primary_cache[condition.condition_id] = (row, observation, covered)
            if condition == Condition("s03", 450, "oblique"):
                fixed_base = observation.depth_m
        else:
            repeats.append(observation.depth_m)
    ten_repeat_summary, ten_arrays = repeat_statistics(repeats)
    eleven_repeat_summary, eleven_arrays = repeat_statistics(
        [fixed_base, *repeats]
    )
    np.savez_compressed(output / "repeat_statistics_extra10.npz", **ten_arrays)
    np.savez_compressed(
        output / "repeat_statistics_base_plus10.npz", **eleven_arrays
    )
    supplemental_rows, fusion_rows = [], []
    (output / "fusion").mkdir()
    for index, (condition, repeat) in enumerate(schedule[:18]):
        mesh = meshes[condition.sample_id]
        reference = references[condition.sample_id]
        transform = camera_transform(mesh, condition, opposite=True)
        surface = render_mesh(mesh, transform, calibration)
        name = f"{condition.condition_id}_opposite"
        np.savez_compressed(
            output / "evaluation" / condition.sample_id / f"{name}_render.npz",
            ideal_depth_m=surface.depth_m,
            face_index=surface.face_index,
            incidence_cosine=surface.incidence_cosine,
        )
        camera_record = _save_camera(
            output,
            name,
            transform,
            calibration,
            mesh_hashes[condition.sample_id],
        )
        camera_record["nominal_mesh_sha256"] = mesh_hashes[condition.sample_id]
        row, observation, covered = _capture(
            output,
            name,
            condition,
            0,
            "opposite_side_supplement",
            surface,
            transform,
            calibration,
            noise,
            independent_seed(seed, 2, index),
            reference,
            mesh,
            camera_record,
        )
        supplemental_rows.append(row)
        first_row, first_observation, first_covered = primary_cache[
            condition.condition_id
        ]
        dual = first_covered | covered
        root_mask = reference.regions["candidate_root_region"]
        normal_mask = reference.regions["normal_surface"]
        np.savez_compressed(
            output / "fusion" / f"{condition.condition_id}.npz",
            points_workpiece_m=np.vstack(
                [
                    first_observation.points_workpiece_m,
                    observation.points_workpiece_m,
                ]
            ),
            primary_observed_points=len(first_observation.points_workpiece_m),
            covered_reference_samples=dual,
            still_missing_reference_samples=~dual,
        )
        fusion_rows.append(
            {
                "condition_id": condition.condition_id,
                "primary_capture_id": first_row["capture_id"],
                "supplement_capture_id": row["capture_id"],
                "single_normal_coverage": _fraction(normal_mask, first_covered),
                "dual_normal_coverage": _fraction(normal_mask, dual),
                "single_root_coverage": _fraction(root_mask, first_covered),
                "dual_root_coverage": _fraction(root_mask, dual),
                "dual_root_missing_samples": int((root_mask & ~dual).sum()),
                "fused_points": len(first_observation.points_workpiece_m)
                + len(observation.points_workpiece_m),
            }
        )
    controls = _thin_controls(
        output,
        meshes["s03"],
        geometries["s03"],
        calibration,
        noise,
        seed,
        reference_count,
        mesh_hashes["s03"],
    )
    all_rows = primary_rows + supplemental_rows + controls
    _json(output / "captures.json", all_rows)
    _csv(output / "single_dual_coverage.csv", fusion_rows)
    primary = primary_rows[:18]
    _csv(
        output / "condition_metrics.csv",
        [
            {
                "condition_id": row["condition_id"],
                "sample_id": row["sample_id"],
                "distance_mm": row["distance_mm"],
                "pose_id": row["pose_id"],
                "valid_points": row["valid_points"],
                "missing_fraction_of_geometric_hits": row[
                    "missing_fraction_of_geometric_hits"
                ],
                **{
                    f"{name}_coverage": metrics["effective_coverage_fraction"]
                    for name, metrics in row["evaluation_regions"].items()
                    if name
                    in (
                        "whole_surface",
                        "normal_surface",
                        "candidate_root_region",
                        "nominal_edge_band",
                    )
                },
            }
            for row in primary
        ],
    )
    summary = {
        "schema_version": "daiyi-company-sample-acquisition-v1",
        "source_kind": "simulated_camera_observation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_seed": seed,
        "cad_root": str(cad_root),
        "source_nominal_mesh_sha256": mesh_hashes,
        "camera": calibration.record(),
        "noise_model": asdict(noise),
        "pose_directions_target_to_camera": POSE_DIRECTIONS,
        "reference_count_per_nominal": reference_count,
        "counts": {
            "nominal_photo_proxy_families": 3,
            "physical_samples_acquired": 0,
            "unique_primary_conditions": 18,
            "primary_matrix_frames": 18,
            "extra_fixed_condition_repeats": 10,
            "primary_total_frames": 28,
            "opposite_side_supplement_frames": 18,
            "synthetic_thin_sheet_control_outputs": 4,
            "synthetic_thin_sheet_independent_noise_realizations": 2,
            "all_saved_capture_outputs": len(all_rows),
        },
        "ten_extra_repeats": ten_repeat_summary,
        "base_plus_ten_repeats": eleven_repeat_summary,
        "extra_repeat_rows": [
            {
                "capture_id": row["capture_id"],
                "rng_seed": row["rng_seed"],
                "valid_points": row["valid_points"],
                "root_coverage": row["evaluation_regions"][
                    "candidate_root_region"
                ]["effective_coverage_fraction"],
                "edge_coverage": row["evaluation_regions"]["nominal_edge_band"][
                    "effective_coverage_fraction"
                ],
            }
            for row in primary_rows[18:]
        ],
        "matrix_valid_points": _range([row["valid_points"] for row in primary]),
        "matrix_missing_fraction_of_geometric_hits": _range(
            [row["missing_fraction_of_geometric_hits"] for row in primary]
        ),
        "empty_primary_frames": [
            row["capture_id"] for row in primary_rows if row["image_empty"]
        ],
        "missing_root_primary_frames": [
            row["capture_id"]
            for row in primary_rows
            if row["evaluation_regions"]["candidate_root_region"]["status"]
            == "missing"
        ],
        "missing_edge_primary_frames": [
            row["capture_id"]
            for row in primary_rows
            if row["evaluation_regions"]["nominal_edge_band"]["status"]
            == "missing"
        ],
        "missing_reasons": MISSING_REASONS,
        "runtime": {
            "seconds": time.perf_counter() - started,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "trimesh": trimesh.__version__,
            "threads": {
                name: os.environ.get(name)
                for name in (
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                )
            },
            "mujoco_used": False,
        },
        "limitations": [
            "照片参数化名义网格不是企业实测CAD；实物尺寸与薄片根部未确认。",
            "主矩阵不含照片中未经确认的薄片；合成薄片对照分母单列。",
            "S1-M与S2-C型号资料存在差异；未核对现场铭牌。",
            "内参、零畸变、外参、噪声规律和丢点规则均含模拟假设。",
            "缺少结构光投影器、真实反光材质、曝光、RGB、标定/配准误差及独立量具。",
            "工作区未发现field_data_collection/独立导出目录，未读取不存在的原始点云。",
            "不代表现场采样、机器人动作、磨后放行或企业实测验收。",
        ],
    }
    changed_sources = [
        row["path"] for row in sources if _sha256(row["path"]) != row["sha256"]
    ]
    if changed_sources:
        _json(
            output / "failure.json",
            {"reason": "source_changed_during_run", "paths": changed_sources},
        )
        raise RuntimeError(
            "Acquisition inputs changed during the run; retained artifacts are not published as a complete result"
        )
    _json(output / "summary.json", summary)
    _write_report(output, summary, primary, fusion_rows, controls)
    print(
        f"Saved {len(all_rows)} outputs with separate dataset denominators: {output}",
        flush=True,
    )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cad-root", type=Path, default=DEFAULT_CAD_ROOT)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--width", type=int, default=484)
    parser.add_argument("--height", type=int, default=366)
    parser.add_argument("--reference-count", type=int, default=30000)
    arguments = parser.parse_args(argv)
    run_experiment(
        arguments.output,
        cad_root=arguments.cad_root,
        seed=arguments.seed,
        width=arguments.width,
        height=arguments.height,
        reference_count=arguments.reference_count,
    )


if __name__ == "__main__":
    main()
