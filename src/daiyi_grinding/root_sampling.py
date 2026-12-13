"""Reproduce an independent 097-to-021 CPU root-localization comparison.

Run ``python -m daiyi_grinding.root_sampling --output NEW_DIRECTORY`` with
OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS set to one. The
pre-existing dataset supplies observations; held-out references are parsed
only after every held-out prediction has been written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import trimesh

from . import project
from .registration_stress import SurfaceProjector
from .root_localization import (
    FEATURE_NAMES,
    RootConfig,
    RootOffsetRegressor,
    RootPrediction,
    extract_root_candidates,
    load_observation,
    score_root_predictions,
    training_root_targets,
    validate_mother_split,
    voxel_centroids,
)
from .shape_similarity import PartingLine

EXPERIMENT_ROOT = (
    project.RUNS / "enterprise_offline_20261123/shape_sampling_20261202"
)
DEFAULT_OUTPUT = EXPERIMENT_ROOT / "root_localization_01"
DEFAULT_DATASET = (
    project.RUNS
    / "enterprise_offline_20261123"
    / "dataset_scale_20261124/dataset_v2"
)
SOURCE_ROOT = EXPERIMENT_ROOT / "sources"
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
)
CONDITIONS = ("full", "voxel_2mm", "voxel_2mm_gap")
NORMAL_SIGMA_MM = 0.12


def _json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save_candidates(path, candidates):
    np.savez_compressed(
        path,
        points_m=candidates.points_m,
        normals=candidates.normals,
        tangents=candidates.tangents,
        lateral=candidates.lateral,
        features=candidates.features,
        track_ids=candidates.track_ids,
    )


def predict_observation(
    output, points_m, projector, model, config=RootConfig()
):
    """Persist observed input and both predictions before any reference read."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "input.npz", points_m=points_m)
    start = time.perf_counter()
    candidates = extract_root_candidates(points_m, projector, config)
    geometry_seconds = time.perf_counter() - start
    _save_candidates(output / "candidates.npz", candidates)
    geometric = candidates.geometric_prediction()
    start = time.perf_counter()
    learned = model.predict(candidates, projector)
    correction_seconds = time.perf_counter() - start
    for name, prediction in (("geometry", geometric), ("learning", learned)):
        np.savez_compressed(
            output / f"{name}.npz",
            points_m=prediction.points_m,
            track_ids=prediction.track_ids,
        )
    diagnostics = {
        **candidates.diagnostics,
        "geometry_seconds": geometry_seconds,
        "learning_incremental_seconds": correction_seconds,
        "learning_total_seconds": geometry_seconds + correction_seconds,
    }
    _json(output / "prediction.json", diagnostics)
    return diagnostics


def score_prediction_directory(output, reference_loader):
    """Read persisted predictions before invoking the supervision callback."""
    output = Path(output)
    predictions = {}
    for name in ("geometry", "learning"):
        with np.load(output / f"{name}.npz", allow_pickle=False) as arrays:
            predictions[name] = RootPrediction(
                arrays["points_m"], arrays["track_ids"]
            )
    roots = reference_loader()
    scores = {
        name: score_root_predictions(prediction, roots)
        for name, prediction in predictions.items()
    }
    _json(output / "scores.json", scores)
    return scores


def load_references(path, instance):
    """Read only training supervision or post-prediction evaluation references."""
    with np.load(path, allow_pickle=False) as arrays:
        points = arrays["root_points_m"]
        normals = arrays["root_normal"]
        offsets = arrays["root_offsets"]
        instances = arrays["root_instance"]
    roots = []
    for begin, end in zip(offsets[:-1], offsets[1:]):
        ids = instances[begin:end]
        if len(ids) and np.all(ids == instance):
            roots.append(PartingLine(points[begin:end], normals[begin:end]))
    if not roots:
        raise ValueError(f"No reference root for instance {instance}: {path}")
    return roots


def _select_sources(dataset, sample_count):
    manifest = json.loads((dataset / "manifest.json").read_text())
    selected = {}
    for workpiece, split in (("097", "train"), ("021", "test")):
        rows = [
            row
            for row in manifest["samples"]
            if row["workpiece_id"] == workpiece
            and row["split"] == split
            and row["sample_kind"] == "overview"
            and row["defect_kind"] == "flash"
            and row["has_point_cloud"]
        ]
        rows.sort(key=lambda row: (row["seed"], row["sample_id"]))
        if len(rows) < sample_count:
            raise ValueError(f"Insufficient saved {workpiece} flash clouds")
        records = []
        for row in rows[:sample_count]:
            directory = dataset / row["directory"]
            metadata = json.loads((directory / "meta.json").read_text())
            provenance = metadata["provenance"]
            if (
                provenance["real_scans_used"]
                or provenance["mujoco_used"]
                or metadata["workpiece_id"] != workpiece
            ):
                raise ValueError("Expected explicitly offline synthetic assets")
            cad = Path(provenance["cad_path"])
            if _sha256(cad) != metadata["cad_sha256"]:
                raise ValueError("Source CAD differs from the saved sample")
            records.append(
                {
                    **row,
                    "cad_sha256": metadata["cad_sha256"],
                    "cad_path": str(cad),
                    "points_path": str(directory / "points.npz"),
                    "roots_path": str(directory / "roots.npz"),
                    "metadata_path": str(directory / "meta.json"),
                    "source_kind": "saved_offline_synthetic_local_cloud",
                }
            )
        selected[split] = records
    return selected["train"], selected["test"]


def _bind_sources(output, dataset, records):
    paths = {
        dataset / "manifest.json",
        project.SOURCE / "root_localization.py",
        Path(__file__),
        project.SOURCE / "registration_stress.py",
        project.SOURCE / "dataset_pipeline.py",
        project.ROOT / "tests/test_root_localization.py",
        project.ROOT / "tests/test_root_sampling.py",
        project.ROOT / "tests/test_registration_stress.py",
        project.ROOT / "config/learned_detector.json",
        SOURCE_ROOT / "meeting_20261126.json",
        SOURCE_ROOT / "meeting_20261126.xml",
        project.ROOT
        / "feishu_docs"
        / "工件CAD路径接入与点云下采样验证__docx-CuaPdIowZoeiZxxQuencm05Xnac.md",
        project.ROOT
        / "feishu_docs"
        / "差异分割与配准对无标注铸件打磨路径精度的影响__wiki-N5I6w2s85i7w3AkNXQWcecOenad.md",
        project.ROOT
        / "feishu_docs"
        / "铸件飞边打磨几何方法复现实现__wiki-Nq92wWaaviCPt9kvvTLcwZEHnbf.md",
    }
    for record in records:
        paths.update(
            Path(record[key])
            for key in (
                "cad_path",
                "points_path",
                "roots_path",
                "metadata_path",
            )
        )
    snapshot = output / "source_snapshot"
    snapshot.mkdir()
    bindings = []
    for index, path in enumerate(sorted(paths)):
        target = snapshot / f"{index:03d}_{path.name}"
        shutil.copyfile(path, target)
        bindings.append(
            {
                "path": str(path),
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
                "snapshot": target.relative_to(output).as_posix(),
            }
        )
    _json(output / "source_bindings.json", bindings)
    return bindings


def _projectors(records):
    result = {}
    for record in records:
        key = record["workpiece_id"]
        if key not in result:
            mesh = trimesh.load(record["cad_path"], force="mesh", process=False)
            result[key] = SurfaceProjector(
                mesh, candidate_faces=32, batch_size=256
            )
    return result


def _train(output, records, projectors, config):
    folder = output / "training"
    folder.mkdir()
    all_features, all_targets, summaries = [], [], []
    start = time.perf_counter()
    for record in records:
        points = load_observation(record["points_path"])
        projector = projectors[record["workpiece_id"]]
        for condition, cloud in (
            ("full", points),
            ("voxel_2mm", voxel_centroids(points)),
        ):
            prefix = folder / f"{record['sample_id']}_{condition}"
            np.savez_compressed(str(prefix) + "_input.npz", points_m=cloud)
            candidates = extract_root_candidates(cloud, projector, config)
            _save_candidates(str(prefix) + "_candidates.npz", candidates)
            roots = load_references(record["roots_path"], record["instance"])
            features, targets, counts = training_root_targets(candidates, roots)
            all_features.append(features)
            all_targets.append(targets)
            np.savez_compressed(
                str(prefix) + "_supervision.npz",
                features=features,
                target_offsets_mm=targets,
            )
            summaries.append(
                {
                    "sample_id": record["sample_id"],
                    "condition": condition,
                    **counts,
                    "observed_points": len(cloud),
                }
            )
        print(
            json.dumps({"stage": "training", "sample": record["sample_id"]}),
            flush=True,
        )
    model = RootOffsetRegressor.fit(
        np.vstack(all_features), np.concatenate(all_targets), ridge=1.0
    )
    _json(output / "model.json", model.record())
    _json(output / "training.json", summaries)
    return model, summaries, time.perf_counter() - start


def _observation_gap(points):
    center = points.mean(axis=0)
    _, vectors = np.linalg.eigh((points - center).T @ (points - center))
    axis = vectors[:, -1]
    axis *= 1 if axis[np.abs(axis).argmax()] >= 0 else -1
    coordinate_mm = (points - center) @ axis * 1000
    low, high = np.quantile(coordinate_mm, [0.4, 0.6])
    keep = (coordinate_mm < low) | (coordinate_mm > high)
    return (
        points[keep],
        points[~keep],
        {
            "origin_m": center.tolist(),
            "axis": axis.tolist(),
            "low_mm": float(low),
            "high_mm": float(high),
            "removed_points": int((~keep).sum()),
            "policy": "middle 20 percent by observed PCA-coordinate quantiles",
            "reference_used_to_select_gap": False,
        },
    )


def _predict_held_out(output, records, projectors, model, config):
    pending = []
    for record in records:
        points = load_observation(record["points_path"])
        sparse = voxel_centroids(points)
        gap_cloud, removed, gap = _observation_gap(sparse)
        projector = projectors[record["workpiece_id"]]
        for condition, cloud in (
            ("full", points),
            ("voxel_2mm", sparse),
            ("voxel_2mm_gap", gap_cloud),
        ):
            directory = output / "predictions" / record["sample_id"] / condition
            diagnostics = predict_observation(
                directory, cloud, projector, model, config
            )
            if condition == "voxel_2mm_gap":
                _json(directory / "gap.json", gap)
                np.savez_compressed(directory / "removed.npz", points_m=removed)
            pending.append(
                {
                    "directory": directory.relative_to(output).as_posix(),
                    "sample_id": record["sample_id"],
                    "workpiece_id": record["workpiece_id"],
                    "defect_style": record["defect_style"],
                    "condition": condition,
                    "reference_path": record["roots_path"],
                    "instance": record["instance"],
                    "diagnostics": diagnostics,
                }
            )
        print(
            json.dumps({"stage": "prediction", "sample": record["sample_id"]}),
            flush=True,
        )
    return pending


def _normal_controls(output, records, projectors, model, config):
    pending = []
    for index, workpiece in enumerate(("097", "021")):
        record = next(
            row for row in records if row["workpiece_id"] == workpiece
        )
        points = load_observation(record["points_path"])
        indices = np.linspace(
            0, len(points) - 1, min(4096, len(points))
        ).astype(int)
        projector = projectors[workpiece]
        bases, _, faces = projector.project(points[indices])
        normals = projector.mesh.face_normals[faces]
        noise = np.random.default_rng(61202 + index).normal(
            0, NORMAL_SIGMA_MM / 1000, bases.shape
        )
        for condition, cloud in (
            ("clean_CAD", bases),
            ("noisy_CAD", bases + noise),
            ("noisy_CAD_outward_1_2mm", bases + noise + normals * 0.0012),
        ):
            directory = output / "normal_controls" / f"{workpiece}_{condition}"
            diagnostics = predict_observation(
                directory, cloud, projector, model, config
            )
            pending.append(
                {
                    "directory": directory.relative_to(output).as_posix(),
                    "workpiece_id": workpiece,
                    "condition": condition,
                    "diagnostics": diagnostics,
                    "normal_sigma_mm": NORMAL_SIGMA_MM,
                    "sigma_is_assumed_not_calibrated": True,
                }
            )
    return pending


def _aggregate(rows):
    result = []
    for condition in CONDITIONS:
        for method in ("geometry", "learning"):
            selected = [
                row[method] for row in rows if row["condition"] == condition
            ]
            station_rows = [
                station for row in selected for station in row["stations"]
            ]
            lateral = [
                row["lateral_error_mm"]
                for row in station_rows
                if row["matched"]
            ]
            normal = [
                row["normal_error_mm"] for row in station_rows if row["matched"]
            ]
            total = sum(row["reference_stations"] for row in selected)
            matched = sum(row["matched_stations"] for row in selected)
            good = sum(row["within_0_5mm"] for row in selected)

            def errors(values):
                if not values:
                    return None
                values = np.asarray(values)
                return {
                    "rmse_mm": float(np.sqrt(np.mean(values**2))),
                    "mae_mm": float(np.abs(values).mean()),
                    "p95_mm": float(np.quantile(np.abs(values), 0.95)),
                    "max_mm": float(np.abs(values).max()),
                }

            predicted = sum(row["predicted_points"] for row in selected)
            false = sum(
                row["false_positive_points_3d_0_5mm"] for row in selected
            )
            result.append(
                {
                    "condition": condition,
                    "method": method,
                    "reference_stations": total,
                    "matched_stations": matched,
                    "missing_stations": total - matched,
                    "within_0_5mm": good,
                    "within_0_5mm_fraction": good / total,
                    "conditional_within_0_5mm_fraction": good / matched
                    if matched
                    else None,
                    "lateral_error": errors(lateral),
                    "normal_error": errors(normal),
                    "predicted_points": predicted,
                    "false_positive_points_3d_0_5mm": false,
                    "prediction_precision_3d_0_5mm": 1 - false / predicted
                    if predicted
                    else None,
                }
            )
    return result


def _metric_controls(output):
    points = np.array([[0, 0, 0], [0.008, 0, 0]], dtype=float)
    root = PartingLine(points, np.tile([0, 0, 1], (2, 1)))
    rows = {}
    for name, cloud in (
        ("identical", points),
        ("lateral_1mm", points + [0, 0.001, 0]),
        ("unmatched_20mm", points + [0, 0.020, 0]),
        ("missing_half", points * [0.5, 1, 1]),
    ):
        rows[name] = score_root_predictions(
            RootPrediction(cloud, [0, 0]), [root]
        )
    expected = {
        "identical": 5,
        "lateral_1mm": 0,
        "unmatched_20mm": 0,
        "missing_half": 3,
    }
    if any(
        rows[key]["within_0_5mm"] != count for key, count in expected.items()
    ):
        raise AssertionError(
            "Known root metric controls did not match independent values"
        )
    _json(output / "metric_controls.json", rows)


def _plots(output, summary, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(CONDITIONS))
    for method, offset, color in (
        ("geometry", -0.18, "#456c90"),
        ("learning", 0.18, "#be6c36"),
    ):
        values = [
            row for row in summary["aggregate"] if row["method"] == method
        ]
        axes[0].bar(
            x + offset,
            [row["within_0_5mm_fraction"] for row in values],
            width=0.36,
            label=method,
            color=color,
        )
        axes[1].bar(
            x + offset,
            [
                row["matched_stations"] / row["reference_stations"]
                for row in values
            ],
            width=0.36,
            label=method,
            color=color,
        )
    for axis, title in zip(
        axes,
        (
            "Transverse error <= 0.5 mm / all stations",
            "Associated / all reference stations",
        ),
    ):
        axis.set_xticks(x, ("full", "2 mm centroid", "2 mm + gap"))
        axis.set_ylim(0, 1.05)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.2)
        axis.legend()
    figure.tight_layout()
    figure.savefig(output / "root_metrics.png", dpi=170)
    plt.close(figure)
    chosen = [row for row in rows if row["condition"] == "voxel_2mm"]
    figure, axes = plt.subplots(2, 3, figsize=(12, 6), sharey=True)
    for axis, row in zip(axes.flat, chosen):
        for method, color in (("geometry", "#456c90"), ("learning", "#be6c36")):
            stations = row[method]["stations"]
            axis.plot(
                [station["arc_mm"] for station in stations],
                [
                    np.nan
                    if not station["matched"]
                    else station["lateral_error_mm"]
                    for station in stations
                ],
                ".-",
                label=method,
                color=color,
                linewidth=0.8,
            )
        axis.axhline(0.5, color="#777777", linestyle="--", linewidth=0.7)
        axis.axhline(-0.5, color="#777777", linestyle="--", linewidth=0.7)
        # NaN observations do not contribute to Matplotlib's automatic bounds.
        # Keep the entire reference arc visible, including an all-missing root.
        axis.set_xlim(
            0,
            max(station["arc_mm"] for station in row["geometry"]["stations"]),
        )
        axis.text(
            0.02,
            0.04,
            f"missing G/L: {row['geometry']['missing_stations']}/"
            f"{row['learning']['missing_stations']} of "
            f"{row['geometry']['reference_stations']}",
            transform=axis.transAxes,
            fontsize=8,
        )
        axis.set_title(row["sample_id"].replace("021_test_overview_", ""))
        axis.set_xlabel("Reference arc (mm)")
        axis.grid(alpha=0.2)
    axes[0, 0].set_ylabel("Transverse error (mm)")
    axes[1, 0].set_ylabel("Transverse error (mm)")
    axes[0, 0].legend()
    figure.suptitle(
        "021 held-out CAD: 2 mm input; breaks are missing associations"
    )
    figure.tight_layout()
    figure.savefig(output / "root_sections.png", dpi=170)
    plt.close(figure)


def _report(output, summary, rows, normal_rows):
    def number(value):
        return "未定义" if value is None else f"{value:.6f}"

    lines = [
        "# 2 mm 下采样后的根线定位：独立 CPU 对照",
        "",
        "2026-12-02。本轮复用已有 097/021 合成点云，以 097 母件训练、021 母件评估。"
        "几何截面中心与学习横向修正使用同一输入及同一 CAD 投影，保留不利结果和缺段。",
        "",
        "11 月 26 日组会 §2.3、§3.3 报告 EC06/EC01A 合成飞边的 2 mm 对照："
        "几何 165/262（62.977099%），学习 226/262（86.259542%），横向误差 ≤0.5 mm。"
        "原始密度下几何定位更准，学习输出会把起伏画直。"
        "来源保存在 source_snapshot；未取得原对照输入、分组、简化模型和参数，不能声称独立复现这两个数字。",
        "",
        "本地仓库的《工件 CAD 路径接入与点云下采样验证》记录 2 mm 条件的"
        "人工凸起峰值 0.753 mm、路径高度最大偏差 0.3901 mm；这是一般采样/规划实验。"
        "《铸件飞边打磨几何方法复现实现》第 8 步给出局部 PCA 截面质心方法，"
        "其 S 型理想合成结果为 0.051 mm。现有 perception_stress 的根线量只是区域质心代理。"
        "这些均不能替代本次点级几何/学习对照，仓库未找到组会 165/262 与 226/262 的可运行入口。",
        "",
        "## 输入、分组和预测边界",
        "",
        f"每个母件固定取 manifest 中按 seed 排序的前 {summary['samples_per_mother']} 个"
        f"有点云的 overview flash 样本；097 的 {summary['samples_per_mother'] * 2} 个"
        "训练输入条件由完整与 2 mm 质心组成，"
        f"021 的完整、2 mm、人工缺段共用同一 {summary['samples_per_mother']} 条参考根线。"
        "样本与 CAD 哈希见 selected_sources.json。"
        "本实验没有在同根形态间随机分组，也没有使用 097 val 或 021 做选参。",
        "",
        "源文件为既有生成器围绕缺陷采样的局部可见点云，含传感器噪声与自然缺失。"
        "这一源数据采样范围本身带有局部任务先验，不能用来证明整件自动发现能力。"
        "脚本读取全部 points_m，未按真实根线或点标签裁剪。保存的 normals、semantic、"
        "residual_mm、root_distance_mm、root_tangent 均未作为特征；CAD 面法向及距离由观测重新计算。",
        "",
        "正高度 >1 mm 的点投影到 CAD 后按 3.5 mm 连通；至少 5 点、跨度至少 8 mm、"
        "PCA 长宽比至少 2.5 的组件进入 2 mm 局部截面中心提取。空截面与长于 4 mm 的连接断开。"
        "学习器共 11 个系数，以 10 个可观测截面特征拟合横向修正，标准化只取 097 训练统计。"
        "训练根线仅用于提取特征后的监督目标；预测不使用监督筛选掩码。"
        "它是共享几何候选上的轻量修正模型，不能与专利的完整学习模型等同。",
        "",
        "2 mm 采样对所有观测坐标按固定原点取体素质心，再重新计算特征。"
        "它与本目录形态评价中保留体素原始点的采样口径不同。"
        "人工缺段按输入点云 PCA 坐标的 40%—60% 分位范围删除，掩码不读取参考根线。"
        "所有 021 预测和独立 model.json 先落盘，再写 prediction_stage_complete.json，"
        "最后才解析 021 roots.npz 评分；没有修改冻结权重和默认配置。",
        "",
        "## 021 母件评估",
        "",
        "沿每条参考根线以 2 mm 等弧长取站并保留末端。"
        "同站关联容差为沿切向 1 mm、三维 5 mm；横向误差 ≤0.5 mm 为通过。"
        "缺测计入完整分母的未通过项，高度和横向误差统计只使用已关联站，单列覆盖与缺失。"
        "参考根线为名义完整根线，因此源合成间断及不可见段仍在完整分母内。"
        "另报预测点到参考根线 ≤0.5 mm 的三维精确率，不能与横向站通过率混用。",
        "",
        "|输入|方法|≤0.5 mm / 全部站|关联站|缺失站|横向 RMSE mm|横向 P95 mm|预测点三维精确率|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["aggregate"]:
        error = row["lateral_error"]
        lines.append(
            f"|{row['condition']}|{row['method']}|"
            f"{row['within_0_5mm']}/{row['reference_stations']} "
            f"({row['within_0_5mm_fraction'] * 100:.6f}%)|"
            f"{row['matched_stations']}|{row['missing_stations']}|"
            f"{number(None if error is None else error['rmse_mm'])}|"
            f"{number(None if error is None else error['p95_mm'])}|"
            f"{number(row['prediction_precision_3d_0_5mm'])}|"
        )
    lines += [
        "",
        "![根线通过与覆盖](root_metrics.png)",
        "![逐根线误差与缺段](root_sections.png)",
        "",
        "|021 根线 / 形态|2 mm 输入点|几何通过 / 全部站|学习通过 / 全部站|几何缺失|学习缺失|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row["condition"] != "voxel_2mm":
            continue
        geometry, learning = row["geometry"], row["learning"]
        lines.append(
            f"|{row['sample_id']} / {row['defect_style']}|"
            f"{row['diagnostics']['observation_points']}|"
            f"{geometry['within_0_5mm']}/{geometry['reference_stations']}|"
            f"{learning['within_0_5mm']}/{learning['reference_stations']}|"
            f"{geometry['missing_stations']}|{learning['missing_stations']}|"
        )
    lines += [
        "",
        "## 正常与已知错误对照",
        "",
        "正常对照从同一局部观测采样位置投影回 CAD，使用固定 4096 个点。"
        "干净 CAD、σ0.12 mm 各向同性噪声、噪声加沿 CAD 法向 1.2 mm 的受控错位分别运行。"
        "噪声幅度只是本轮已声明的先验，没有实采标定。正常件没有参考根线，预测数量即假根线输出，"
        "recall 不定义；这些点级数不等同于 C2M 误报率。",
        "",
        "|母件|正常条件|输入点|C2M >1 mm 点|几何假根线点 / 段|学习假根线点 / 段|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in normal_rows:
        geometry, learning = row["geometry"], row["learning"]
        lines.append(
            f"|{row['workpiece_id']}|{row['condition']}|"
            f"{row['diagnostics']['observation_points']}|"
            f"{row['diagnostics']['positive_points']}|"
            f"{geometry['predicted_points']} / {geometry['predicted_tracks']}|"
            f"{learning['predicted_points']} / {learning['predicted_tracks']}|"
        )
    lines += [
        "",
        "固定 8 mm 已知根线共有 5 个评价站：相同预测 5/5；横向偏移 1 mm 为 0/5，"
        "已关联横向 RMSE 为 1 mm；错线 20 mm 为 0/5 且没有关联；只保留前半段为 3/5，"
        "其余 2 站缺失。metric_controls.json 保存全部原值，证明评价会响应偏差与缺失。",
        "",
        "## 可复现与限制",
        "",
        f"墙钟 {summary['elapsed_seconds']:.6f} s，CPU {summary['cpu_seconds']:.6f} s，"
        f"训练含特征提取 {summary['training_seconds']:.6f} s，"
        f"峰值 RSS {summary['peak_rss_kib']} KiB。"
        "不创建、渲染或积分 MuJoCo 模型；不使用 GPU。"
        "protocol.json 保存固定参数、命令、线程设置和阶段边界；source_bindings.json 及源码快照"
        "保存输入来源，源文件运行前后哈希相同。",
        "",
        "```bash",
        "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl \\",
        ".venv/bin/python -m daiyi_grinding.root_sampling \\",
        "  --output runs/enterprise_offline_20261123/shape_sampling_20261202/root_localization_REPLAY",
        "```",
        "",
        "本地结果是两个 CAD 的合成局部根线对照，评估母件仅 021，不能称为企业真实性、"
        "实采根线精度或总体泛化。两 CAD 外形相关，独立母件分组也不能代替多类独立实物。"
        "拟合器在共享候选之外不恢复根线；受控正常错位、自然间断、低密度漏检均保留。"
        "组会 EC06/EC01A 数字只作来源报告，与本地 097/021 的分母、输入和模型分别列示。"
        "没有同件实采带飞边及独立毫米根线测量，企业实测缺口保持未完成。",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run_experiment(
    output=DEFAULT_OUTPUT, *, dataset=DEFAULT_DATASET, sample_count=6
):
    """Create one new run, with fixed mother separation and sealed predictions."""
    output, dataset = Path(output).resolve(), Path(dataset).resolve()
    if output.parent != EXPERIMENT_ROOT.resolve():
        raise ValueError(
            "Output must be a new child of the experiment directory"
        )
    if output.exists():
        raise FileExistsError(output)
    if type(sample_count) is not int or not 1 <= sample_count <= 6:
        raise ValueError(
            "Samples per mother must be an integer from one to six"
        )
    if any(os.environ.get(key) != "1" for key in THREAD_VARIABLES):
        raise ValueError(
            "Set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1"
        )
    training, held_out = _select_sources(dataset, sample_count)
    split = validate_mother_split(training, held_out)
    start, cpu_start = time.perf_counter(), time.process_time()
    output.mkdir(parents=True, exist_ok=False)
    config = RootConfig()
    protocol = {
        "schema": "daiyi-independent-root-localization-v1",
        "split": split,
        "samples_per_mother": sample_count,
        "root_config": asdict(config),
        "feature_names": list(FEATURE_NAMES),
        "ridge": 1.0,
        "training_conditions": ["full", "voxel_2mm"],
        "held_out_conditions": list(CONDITIONS),
        "voxel_policy": "2 mm centroid of observed XYZ; fixed origin [0,0,0]",
        "predictor_inputs": ["observed points_m", "nominal CAD"],
        "ignored_supervision_fields": [
            "normals",
            "semantic",
            "instance",
            "residual_mm",
            "root_distance_mm",
            "root_tangent",
            "protection",
            "sigma_mm",
        ],
        "held_out_truth_parse_stage": "after all predictions are persisted and sealed",
        "root_scoring": {
            "station_spacing_mm": 2.0,
            "transverse_acceptance_mm": 0.5,
            "association_mm": 5.0,
            "longitudinal_mm": 1.0,
            "missing_stations_count_as_failures": True,
        },
        "shared_projector": {"candidate_faces": 32, "batch_size": 256},
        "normal_controls": {
            "sigma_mm": NORMAL_SIGMA_MM,
            "outward_drift_mm": 1.2,
        },
        "meeting_source": {
            "date": "2026-11-26",
            "sections": ["2.3", "3.3"],
            "workpieces": ["EC06", "EC01A"],
            "geometry": [165, 262],
            "learning": [226, 262],
            "independently_reproduced": False,
        },
        "scope": {
            "offline_only": True,
            "mujoco_used": False,
            "GPU_used": False,
            "real_scans_used": False,
            "enterprise_authenticity_validated": False,
            "end_to_end_full_part_discovery": False,
        },
        "thread_settings": {
            key: os.environ.get(key) for key in THREAD_VARIABLES
        },
        "MUJOCO_GL": os.environ.get("MUJOCO_GL"),
        "python": sys.version,
        "command": [
            ".venv/bin/python",
            "-m",
            "daiyi_grinding.root_sampling",
            "--output",
            str(output),
            "--dataset",
            str(dataset),
            "--samples-per-mother",
            str(sample_count),
        ],
    }
    _json(output / "protocol.json", protocol)
    _json(
        output / "selected_sources.json",
        {"training": training, "held_out": held_out},
    )
    stage = "source_binding"
    try:
        bindings = _bind_sources(output, dataset, training + held_out)
        projectors = _projectors(training + held_out)
        stage = "training_097"
        model, training_rows, training_seconds = _train(
            output, training, projectors, config
        )
        stage = "held_out_predictions"
        pending = _predict_held_out(output, held_out, projectors, model, config)
        normal_pending = _normal_controls(
            output, training + held_out, projectors, model, config
        )
        sealed = {
            "stage": "all predictions saved before any held-out root parse",
            "model_sha256": _sha256(output / "model.json"),
            "prediction_files": [
                {
                    "path": (
                        Path(row["directory"]) / f"{method}.npz"
                    ).as_posix(),
                    "sha256": _sha256(
                        output / row["directory"] / f"{method}.npz"
                    ),
                }
                for row in pending + normal_pending
                for method in ("geometry", "learning")
            ],
        }
        _json(output / "prediction_stage_complete.json", sealed)
        stage = "held_out_reference_scoring"
        rows = []
        for row in pending:
            scores = score_prediction_directory(
                output / row["directory"],
                lambda row=row: load_references(
                    row["reference_path"], row["instance"]
                ),
            )
            rows.append({**row, **scores})
        normal_rows = []
        for row in normal_pending:
            scores = score_prediction_directory(
                output / row["directory"], lambda: []
            )
            normal_rows.append({**row, **scores})
        _json(output / "case_metrics.json", rows)
        _json(output / "normal_metrics.json", normal_rows)
        _metric_controls(output)
        stage = "source_integrity"
        changed = [
            row["path"]
            for row in bindings
            if _sha256(row["path"]) != row["sha256"]
        ]
        if changed:
            raise ValueError(
                f"Input sources changed during the experiment: {changed}"
            )
        summary = {
            "schema": protocol["schema"],
            "samples_per_mother": sample_count,
            "split": split,
            "aggregate": _aggregate(rows),
            "training_candidate_count": sum(
                row["candidate_count"] for row in training_rows
            ),
            "training_supervised_count": sum(
                row["supervised_count"] for row in training_rows
            ),
            "training_seconds": training_seconds,
            "elapsed_seconds": time.perf_counter() - start,
            "cpu_seconds": time.process_time() - cpu_start,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "source_files": len(bindings),
            "source_hashes_unchanged": True,
            "model_coefficients": len(model.weights),
            "scope": protocol["scope"],
        }
        _json(output / "summary.json", summary)
        stage = "reporting"
        _plots(output, summary, rows)
        _report(output, summary, rows, normal_rows)
        return summary
    except Exception as error:
        _json(output / "failure.json", {"stage": stage, "error": str(error)})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--samples-per-mother", type=int, default=6)
    args = parser.parse_args(argv)
    summary = run_experiment(
        args.output, dataset=args.dataset, sample_count=args.samples_per_mother
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
