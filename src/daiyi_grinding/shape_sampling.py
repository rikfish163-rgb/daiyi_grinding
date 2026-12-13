"""Reproduce CPU-only, same-CAD/root casting-shape comparison controls.

Run with ``python -m daiyi_grinding.shape_sampling --output NEW_DIRECTORY``.
This uses the existing rooted-ridge generator, never a simulator or hardware.
The documented Yang forty-sample dataset has not been obtained; the generated
forty variants are an explicitly separate CAD-based experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import resource
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import trimesh

from . import project
from .cad_defects import DEFAULT_MESH
from .casting_defects import _ridge, _top_patch
from .casting_profiles import TEAM_PROFILE, load_profile
from .shape_similarity import (
    PartingLine,
    compare_sections,
    detection_counts,
    point_cloud_fscore,
    section_profiles,
    voxel_sample,
)

EXPERIMENT_ROOT = (
    project.RUNS / "enterprise_offline_20261123/shape_sampling_20261202"
)
DEFAULT_OUTPUT = EXPERIMENT_ROOT / "evaluation_01"
THRESHOLDS_MM = (0.1, 0.25, 0.5, 1.0, 2.0)
EXTERNAL_ROOT = project.RUNS / "defect_study_20261118/external_samples/ssal"
PROJECTION_DIAGNOSTIC = EXPERIMENT_ROOT / "projection_regression_01"
METRIC_DIAGNOSTIC = EXPERIMENT_ROOT / "metric_roundoff_regression_01"


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _source_files():
    files = [
        DEFAULT_MESH,
        project.ROOT / "config/casting_team_prior_20261121.json",
        project.ROOT / "config/casting_synthesis.json",
        project.ROOT / "scripts/benchmark_external_flash.py",
        project.SOURCE / "casting_defects.py",
        project.SOURCE / "casting_profiles.py",
        project.SOURCE / "cad_defects.py",
        project.SOURCE / "registration_stress.py",
        project.SOURCE / "casting_scan_calibration.py",
        project.SOURCE / "shape_similarity.py",
        Path(__file__),
        project.ROOT / "tests/test_shape_similarity.py",
        project.ROOT / "tests/test_shape_sampling.py",
        project.ROOT / "tests/test_registration_stress.py",
        project.ROOT / "docs/team_data_reuse_20261121.md",
        project.ROOT / "runs/data_reuse_20261121/source_audit.json",
        project.RUNS
        / "enterprise_offline_20261123/dataset_scale_20261124"
        / "real_normal_demo/example_01/summary.json",
    ]
    files += sorted((EXPERIMENT_ROOT / "sources").glob("*.json"))
    files += sorted((EXPERIMENT_ROOT / "sources").glob("*.xml"))
    files += sorted(PROJECTION_DIAGNOSTIC.glob("*.json"))
    files += sorted(PROJECTION_DIAGNOSTIC.glob("*.py"))
    files += sorted(METRIC_DIAGNOSTIC.glob("*.json"))
    files += sorted(METRIC_DIAGNOSTIC.glob("*.py"))
    files += sorted(EXPERIMENT_ROOT.glob("validation_*/checks.json"))
    files += [
        EXPERIMENT_ROOT / "registration_replay_01/summary.json",
        EXPERIMENT_ROOT / "registration_replay_01/evidence.json",
        EXPERIMENT_ROOT / "evaluation_01/failure.json",
    ]
    return files


def _bind_sources(output):
    snapshot = output / "source_snapshot"
    snapshot.mkdir()
    rows = []
    for index, path in enumerate(_source_files()):
        if not path.is_file():
            raise ValueError(f"Required experiment source is missing: {path}")
        relative = path.relative_to(project.ROOT).as_posix()
        target = snapshot / f"{index:02d}_{path.name}"
        shutil.copyfile(path, target)
        rows.append(
            {
                "path": relative,
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
                "snapshot": target.relative_to(output).as_posix(),
            }
        )
    _json(output / "source_bindings.json", rows)
    return rows


def _surface_points(mesh, count, rng):
    """Area-uniform samples with the selected source face's normal."""
    faces = rng.choice(
        len(mesh.faces), count, p=mesh.area_faces / mesh.area_faces.sum()
    )
    triangles = mesh.triangles[faces]
    uv = rng.random((count, 2))
    uv[:, 0] = np.sqrt(uv[:, 0])
    weights = np.column_stack(
        [1 - uv[:, 0], uv[:, 0] * (1 - uv[:, 1]), uv[:, 0] * uv[:, 1]]
    )
    return np.sum(triangles * weights[..., None], axis=1), mesh.face_normals[
        faces
    ]


def _make_samples(output, settings, count):
    rng = np.random.default_rng(9301)
    patch = _top_patch(DEFAULT_MESH, rng, 0.080, [], settings)
    root = PartingLine(patch.root, patch.normals)
    np.savez_compressed(
        output / "parting_line.npz",
        points_m=root.points_m,
        normals=root.normals,
        arc_m=root.arc_m,
    )
    folder = output / "samples"
    folder.mkdir()
    samples, summaries = [], []
    for index in range(count):
        seed, interrupted = 100 + index, index % 2 == 1
        mesh, metadata = _ridge(
            patch, np.random.default_rng(seed), settings, interrupted
        )
        vertices = np.asarray(metadata["original_vertices"], float)
        bases = np.asarray(metadata["base_vertices"], float)
        normals = np.asarray(metadata["vertex_normals"], float)
        heights = np.sum((vertices - bases) * normals, axis=1)
        # The buried lower grid is a volume-construction aid. Including it
        # would add shared, nonobservable geometry to the shape F-score.
        exposed = heights > 0
        points = vertices[exposed]
        profiles = section_profiles(points, root)
        sample = {
            "sample_id": f"cad097_root9301_seed{seed}",
            "seed": seed,
            "interrupted": interrupted,
            "points_m": points,
            "profiles": profiles,
        }
        samples.append(sample)
        np.savez_compressed(
            folder / f"seed{seed}.npz",
            points_m=points,
            mesh_vertices_m=vertices,
            mesh_faces=mesh.faces,
            base_vertices_m=bases,
            vertex_normals=normals,
            exposed_vertex_indices=np.flatnonzero(exposed),
            fragment_root_points_m=np.vstack(metadata["root_curves_m"]),
            fragment_root_lengths=np.array(
                [len(curve) for curve in metadata["root_curves_m"]], dtype=int
            ),
        )
        summary = {
            "sample_id": sample["sample_id"],
            "seed": seed,
            "morphology": metadata["morphology"],
            "exposed_points": len(points),
            "mesh_vertices": len(vertices),
            "mesh_faces": len(mesh.faces),
            "height_peak_mm": metadata["height_peak_mm"],
            "root_length_mm": float(root.arc_m[-1] * 1000),
            "parameters": metadata["parameters"],
            "geometry_validation": metadata["geometry_validation"],
            "same_root_sha256": hashlib.sha256(
                root.points_m.tobytes()
            ).hexdigest(),
            "source_kind": "synthetic_on_supplied_097_CAD",
            "real_normal_scan": False,
            "real_defect_scan": False,
        }
        summaries.append(summary)
        _json(folder / f"seed{seed}_sections.json", profiles)
    _json(output / "sample_manifest.json", summaries)
    return root, samples, summaries


def _comparison(identity, points, reference, root):
    return {
        "case": identity,
        "fscore": point_cloud_fscore(
            points, reference["points_m"], THRESHOLDS_MM
        ),
        "sections": compare_sections(
            section_profiles(points, root), reference["profiles"]
        ),
    }


def _controls(output, root, samples, sigma_mm):
    reference = samples[0]
    points = reference["points_m"]
    coords = root.coordinates(points)
    scaled = points + root.normals[0] * (coords[:, 2] * 0.4)[:, None]
    normal_strip = points - root.normals[0] * coords[:, 2, None]
    noisy = points + np.random.default_rng(61202).normal(
        0, sigma_mm / 1000, points.shape
    )
    lateral = np.cross(root.normals[0], root.points_m[1] - root.points_m[0])
    lateral /= np.linalg.norm(lateral)
    cases = {
        "identical": points.copy(),
        f"noise_sigma_{sigma_mm:.6f}mm": noisy,
        "height_x1_4": scaled,
        "axial_shift_1mm": points + root.normals[0] * 0.001,
        "mismatched_shape_seed101": samples[1]["points_m"],
        "wrong_root_20mm": points + lateral * 0.020,
        "normal_strip_without_flash": normal_strip,
    }
    rows = [
        _comparison(name, cloud, reference, root)
        for name, cloud in cases.items()
    ]
    for name, cloud in cases.items():
        np.savez_compressed(output / f"control_{name}.npz", points_m=cloud)
    _json(output / "controls.json", rows)
    same, scaled_result, wrong = rows[0], rows[2], rows[5]
    if (
        any(row["fscore"] != 1 for row in same["fscore"])
        or same["sections"]["height_mm"]["rmse"] != 0
        or scaled_result["sections"]["height_mm"]["rmse"] <= 0.2
        or scaled_result["sections"]["normalized_contour_dtw"]["mean"] > 1e-6
        or any(row["fscore"] != 0 for row in wrong["fscore"])
    ):
        raise AssertionError("Known shape sensitivity controls failed")
    return rows, cases


def _observations(output, root, reference):
    points = reference["points_m"]
    coordinates = root.coordinates(points)
    first = points[coordinates[:, 1] < 0]
    second = points[coordinates[:, 1] >= 0]
    sparse_first = voxel_sample(first, 0.5)
    sparse_second = voxel_sample(second, 0.5)
    normal = root.normals[0]
    tangent = root.points_m[1] - root.points_m[0]
    lateral = np.cross(normal, tangent)
    lateral /= np.linalg.norm(lateral)
    cases = {
        "complete": points,
        "single_flank_A": first,
        "single_flank_B": second,
        "voxel_0_5mm": voxel_sample(points, 0.5),
        "voxel_2mm": voxel_sample(points, 2.0),
        "opposite_fusion_known_frame": np.vstack([first, second]),
        "opposite_fusion_sparse_known_frame": np.vstack(
            [sparse_first, sparse_second]
        ),
        "opposite_fusion_wrong_frame": np.vstack(
            [first, second + lateral * 0.0005 + normal * 0.0004]
        ),
        "missing_middle_20percent": points[
            (coordinates[:, 0] < root.arc_m[-1] * 0.4)
            | (coordinates[:, 0] > root.arc_m[-1] * 0.6)
        ],
    }
    rows = [
        _comparison(name, cloud, reference, root)
        for name, cloud in cases.items()
    ]
    for name, cloud in cases.items():
        np.savez_compressed(output / f"observation_{name}.npz", points_m=cloud)
    _json(output / "observations.json", rows)
    return rows, cases


def _shape_matrix(output, root, samples):
    reference = samples[0]
    rows = []
    for sample in samples:
        rows.append(
            {
                "sample_id": sample["sample_id"],
                "seed": sample["seed"],
                "morphology": "interrupted"
                if sample["interrupted"]
                else "continuous",
                **_comparison(
                    sample["sample_id"], sample["points_m"], reference, root
                ),
            }
        )
    matrix = np.eye(len(samples))
    for first in range(len(samples)):
        for second in range(first):
            value = point_cloud_fscore(
                samples[first]["points_m"],
                samples[second]["points_m"],
                (0.5,),
            )[0]["fscore"]
            matrix[first, second] = matrix[second, first] = value
    np.savetxt(
        output / "pairwise_fscore_0_5mm.csv",
        matrix,
        delimiter=",",
        header="column/row seeds: "
        + ",".join(str(row["seed"]) for row in samples),
        comments="# ",
    )
    _json(output / "comparisons_to_seed100.json", rows)
    return rows, matrix


def _c2m(output, mesh, reference, sigma_mm):
    # Reuse the repository's conservative, exact-to-mesh projector. Its
    # centroid-sphere fallback retains large triangles missed by a KD query.
    from .registration_stress import SurfaceProjector

    projector = SurfaceProjector(mesh)
    rng = np.random.default_rng(20261202)
    calibration, calibration_normals = _surface_points(mesh, 4096, rng)
    normal, normals = _surface_points(mesh, 4096, rng)
    noise_calibration = calibration + calibration_normals * rng.normal(
        0, sigma_mm / 1000, (len(calibration), 1)
    )
    noise_normal = normal + normals * rng.normal(
        0, sigma_mm / 1000, (len(normal), 1)
    )
    defect = reference["points_m"]
    defect_observed = defect + rng.normal(
        0, sigma_mm / 1000, (len(defect), 1)
    ) * [0, 0, 1]
    sparse = defect_observed[
        np.sort(rng.choice(len(defect_observed), 16, replace=False))
    ]
    sets = {
        "normal_clean": (normal, np.zeros(len(normal), bool)),
        "normal_synthetic_noise": (noise_normal, np.zeros(len(normal), bool)),
        "normal_noise_plus_0_3mm_registration_error": (
            noise_normal + [0, 0, 0.0003],
            np.zeros(len(normal), bool),
        ),
        "same_normal_plus_16_defect_points": (
            np.vstack([noise_normal, sparse]),
            np.r_[np.zeros(len(normal), bool), np.ones(len(sparse), bool)],
        ),
        "same_normal_plus_all_defect_points": (
            np.vstack([noise_normal, defect_observed]),
            np.r_[
                np.zeros(len(normal), bool), np.ones(len(defect_observed), bool)
            ],
        ),
    }
    calibrations = {
        "clean_nominal_CAD": calibration,
        "synthetic_normal_noise": noise_calibration,
    }
    calibration_distances = {}
    for name, points in calibrations.items():
        values = projector.project(points)[1] * 1000
        calibration_distances[name] = values
        np.savez_compressed(
            output / f"c2m_calibration_{name}.npz",
            points_m=points,
            distances_mm=values,
        )
    distances = {}
    for name, (points, labels) in sets.items():
        distances[name] = projector.project(points)[1] * 1000
        np.savez_compressed(
            output / f"c2m_{name}.npz",
            points_m=points,
            labels=labels,
            distances_mm=distances[name],
        )
    rows = []
    for calibration_name, values in calibration_distances.items():
        for quantile in (0.99, 0.999):
            threshold = float(np.quantile(values, quantile))
            for name, (_, labels) in sets.items():
                rows.append(
                    {
                        "calibration": calibration_name,
                        "normal_quantile": quantile,
                        "threshold_mm": threshold,
                        "case": name,
                        **detection_counts(distances[name] > threshold, labels),
                    }
                )
    _json(
        output / "c2m.json",
        {
            "projector": "registration_stress.SurfaceProjector",
            "calibration_and_check_points_disjoint": True,
            "calibration_points": 4096,
            "normal_check_points": 4096,
            "sigma_mm": sigma_mm,
            "noise_model": "normal-direction Gaussian proxy; not a measured camera model",
            "thresholds_selected_before_defect_labels": True,
            "positive_distance": "unsigned point-to-CAD triangle distance",
            "scope": "offline nominal CAD and injected/noise controls; not Xue's original data or enterprise metrology",
            "rows": rows,
        },
    )
    return rows


def _external_validation(output):
    """Re-evaluate a saved RGB baseline without writing its historical folder."""
    acquisition = json.loads((EXTERNAL_ROOT / "acquisition.json").read_text())
    verified = []
    for item in acquisition["files"]:
        path = Path(item["file"])
        digest = _sha256(path)
        if digest != item["sha256"] or path.stat().st_size != item["bytes"]:
            raise ValueError(f"Public flash source hash mismatch: {path}")
        verified.append({**item, "verified_sha256": digest})
    historical = json.loads(
        (EXTERNAL_ROOT / "benchmark_results.json").read_text()
    )
    protocol = historical["protocol"]
    script = project.ROOT / "scripts/benchmark_external_flash.py"
    spec = importlib.util.spec_from_file_location(
        "saved_flash_baseline", script
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows, panels = [], []
    from PIL import Image, ImageDraw

    for sample_id in protocol["holdout"]:
        rgb, labels = module.read_sample(EXTERNAL_ROOT, sample_id)
        for method in protocol["methods"]:
            parameters = historical["selected_from_development"][method]
            prediction = module.predict(
                rgb, method, parameters["radius_px"], parameters["threshold"]
            )
            rows.append(
                {
                    "sample_id": sample_id,
                    "method": method,
                    **module.score(prediction, labels),
                }
            )
            if method == "silhouette_opening":
                image = rgb.copy()
                image[prediction & labels] = [65, 185, 125]
                image[prediction & ~labels] = [80, 130, 235]
                image[~prediction & labels] = [240, 110, 65]
                panel = Image.fromarray(image)
                draw = ImageDraw.Draw(panel)
                draw.rectangle((0, 0, panel.width, 28), fill="#17232d")
                draw.text((8, 8), sample_id, fill="white")
                panels.append(panel)
    summary = {
        method: module.aggregate(
            [row for row in rows if row["method"] == method]
        )
        for method in protocol["methods"]
    }
    canvas = Image.new("RGB", (1600, 1200), "white")
    for index, panel in enumerate(panels):
        canvas.paste(panel, ((index % 2) * 800, (index // 2) * 600))
    canvas.save(output / "public_rgb_flash.png")
    result = {
        "dataset": protocol["dataset"],
        "source_url": protocol["source_url"],
        "source_kind": "public real RGB injection-molded plastic flash",
        "source_files": verified,
        "heldout_ids": protocol["holdout"],
        "historically_evaluated_holdout": True,
        "parameters": historical["selected_from_development"],
        "baseline_code_sha256": _sha256(script),
        "historical_protocol_sha256": _sha256(
            EXTERNAL_ROOT / "benchmark_results.json"
        ),
        "rows": rows,
        "summary": summary,
        "three_dimensional_or_metric_reference": False,
        "synthetic_training_real_testing_performed": False,
        "scope": "independent source for a frozen 2D baseline; no metal, same-part 3D similarity, new holdout, or generalization claim",
    }
    _json(output / "public_rgb_validation.json", result)
    return result


def _fscore(row, threshold=0.5):
    return next(
        item["fscore"]
        for item in row["fscore"]
        if item["threshold_mm"] == threshold
    )


def _plots(output, comparisons, matrix, controls, observations, root, cases):
    os.environ.setdefault("MPLCONFIGDIR", str(output / "matplotlib_cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "figure.dpi": 160})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    image = axes[0, 0].imshow(matrix, vmin=0, vmax=1, cmap="viridis")
    axes[0, 0].set(
        title="Same CAD/root: pairwise defect-only F-score at 0.5 mm",
        xlabel="Shape index (seed 100 + index)",
        ylabel="Shape index",
    )
    fig.colorbar(image, ax=axes[0, 0], label="F-score")
    axes[0, 1].bar(
        np.arange(len(controls)),
        [_fscore(row) for row in controls],
        color=[
            "#365f78",
            "#819aa8",
            "#bb7a49",
            "#8a5b47",
            "#6e8a65",
            "#ac4d4d",
            "#8d8991",
        ],
    )
    axes[0, 1].set(
        title="Known comparison controls",
        ylim=(0, 1.06),
        ylabel="Defect-only F-score at 0.5 mm",
    )
    axes[0, 1].set_xticks(
        np.arange(len(controls)),
        [
            "same",
            "noise",
            "height x1.4",
            "shift 1mm",
            "other shape",
            "wrong root",
            "no flash",
        ],
        rotation=25,
        ha="right",
    )
    indices = np.arange(len(observations))
    total = observations[0]["sections"]["station_count"]
    axes[1, 0].bar(
        indices - 0.18,
        [row["sections"]["joint_supported_fraction"] for row in observations],
        width=0.36,
        label="Supported slab",
        color="#647f91",
    )
    axes[1, 0].bar(
        indices + 0.18,
        [
            row["sections"]["joint_two_flank_sections"] / total
            for row in observations
        ],
        width=0.36,
        label="Both flanks",
        color="#b48d68",
    )
    axes[1, 0].set(
        title="Observation usability includes missing sections",
        ylabel="Fraction of all configured root stations",
        ylim=(0, 1.08),
    )
    axes[1, 0].set_xticks(
        indices,
        [
            "full",
            "side A",
            "side B",
            "0.5mm",
            "2mm",
            "fused",
            "fused sparse",
            "bad fusion",
            "gap 20%",
        ],
        rotation=30,
        ha="right",
    )
    axes[1, 0].legend(frameon=False)
    varying = comparisons[1:]
    points = axes[1, 1].scatter(
        [_fscore(row) for row in varying],
        [row["sections"]["height_mm"]["rmse"] for row in varying],
        c=[
            row["sections"]["normalized_contour_dtw"]["mean"] for row in varying
        ],
        cmap="cividis",
        s=28,
    )
    axes[1, 1].set(
        title="Each new shape against seed 100",
        xlabel="Defect-only F-score at 0.5 mm",
        ylabel="Height RMSE on jointly supported slabs (mm)",
    )
    fig.colorbar(points, ax=axes[1, 1], label="Normalized contour DTW")
    fig.savefig(output / "metrics.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    reference = root.coordinates(cases["identical"]) * 1000
    for axis, name, horizontal in zip(
        axes,
        ("height_x1_4", "mismatched_shape_seed101", "wrong_root_20mm"),
        (0, 0, 1),
    ):
        coordinates = root.coordinates(cases[name]) * 1000
        axis.scatter(
            reference[:, horizontal],
            reference[:, 2],
            s=2,
            alpha=0.4,
            label="reference",
        )
        axis.scatter(
            coordinates[:, horizontal],
            coordinates[:, 2],
            s=2,
            alpha=0.4,
            label="comparison",
        )
        axis.set(
            title=name,
            xlabel="Root arc (mm)"
            if horizontal == 0
            else "Lateral offset (mm)",
            ylabel="Outward height (mm)",
        )
        axis.legend(markerscale=3, frameon=False)
    fig.savefig(output / "shape_controls.png")
    plt.close(fig)


def _number(value):
    return "未定义" if value is None else f"{value:.6f}"


def _report(output, summary, controls, observations, c2m_rows, external):
    source = EXPERIMENT_ROOT / "sources"
    lines = [
        "# 同工件、同候选分型线的飞边形态量化",
        "",
        "日期：2026-12-02。本轮只运行 CPU 点云几何与保存数据的评价。",
        f"已有 097 CAD、团队先验和已有 `_ridge` 生成器产生 {summary['sample_count']} 个新样本。"
        "它们属于同一 CAD、同一候选根线；本轮并未取得或运行杨的原始 40 样本，"
        "也没有企业真实正常件或带飞边件的毫米点云。",
        "",
        "## 输入、来源和可复现边界",
        "",
        f"- 候选根线长 {_number(summary['root_length_mm'])} mm，"
        "固定选线种子 9301、目标长度 80 mm；形态种子从 100 开始。"
        "交替生成连续、两处断口的飞边，仅复用现有余弦平方核，未复现杨的多核函数生成器。",
        "- 参数来自 `config/casting_team_prior_20261121.json`，保留其版本、尺寸关联和根部嵌入。"
        "默认 CAD、配置、历史结果和冻结权重均未改写。",
        "- `source_bindings.json` 保存 CAD、配置、代码、回归与原文哈希；"
        "`source_snapshot/` 保留实际输入与源码；`samples/` 保存完整网格数组、正余料点云和逐截面原始量。",
        f"- [11 月 26 日会议原文]({source / 'meeting_20261126.xml'}) §2.2、§3.2"
        "要求点云 F-score、等距截面高度/厚度误差、轮廓 DTW，以及合成训练/真实测试。",
        f"- [杨的工作页]({source / 'yang_shape_progress_20261126.xml'})"
        "记录真实正常扫描 142,559 点、人工 24 点选线、重采样 1,196 点、长度 119.47 mm、"
        "seed 100–139、飞边 4,869–10,640 点。本页及已知子节点检查没有可下载的原始点云、代码或 ZIP。",
        "- 云空间文件搜索被 `missing required scope(s): search:docs:read` 拒绝，"
        "有失败回执；已知三个 Wiki 节点均无子节点。不能据此断言所有云空间均无数据。",
        "- 历史 `real_normal_demo` 的来源回执标为 `saved_offline_simulation`、"
        "`enterprise_real_scan=false`；三个现存 sflash PCD 是文档明确说明的理想合成数据。"
        "未知样件 `originPointCloud.pcd` 原文件仍未取得，且未确认属于 097。",
        "",
        "## 指标口径",
        "",
        "- 点云保持原工件米坐标；阈值用毫米。精确率的分母是生成点数、召回率分母是参考点数，"
        "对两个方向最近点距离取阈值，再取调和平均。主阈值 0.5、1、2 mm，另输出 0.1、0.25 mm 的细尺度诊断。",
        "- 主比较只包含实际几何上法向为正的余料顶点，不含共用本体或嵌入 CAD 的封闭底面；"
        "同源顶点采样只是本轮几何离散化，点密度会影响分数。",
        "- 按已知根线弧长约 2 mm 切固定站位的局部横截面，至少 6 点才量测。高度为截面最大法向外伸，"
        "厚度字段是正余料的可见横向跨度。它不是薄片背面或卷曲薄片的材料壁厚，"
        "且不等于配置里包含嵌入根部的全宽。",
        "- 厚度可用性另检查根线两侧是否均有采样；单侧观测不补齐隐面。"
        "轮廓由 0.04 mm 横向分箱的上包络构成，在已观测横向范围内重采样 32 点。"
        "DTW 固定端点、带宽 8，欧氏代价沿最小累计代价路径求和并除以路径长度。",
        "- 归一化轮廓分别消除各自横向宽度和峰高；同时保存未归一化毫米 DTW。"
        "高度、跨度 RMSE/MAE 仅用共同可测截面，缺测截面不填零；共同覆盖率及缺失数一起报告。",
        "- 坐标舍入容差由输入米坐标量级和浮点 ULP 计算，弧长累加容差随根线点数累计。"
        "只在这个数值尺度上固定分箱/截面边界归属，并令零高正常条带不定义归一化飞边轮廓；"
        "它不是相机噪声容差或毫米验收阈值。每份截面记录保存这两个实际容差。",
        "",
        "## 已知相同、扰动和非匹配对照",
        "",
        "| 对照 | F@0.5 mm | F@1 mm | F@2 mm | 高度 RMSE mm | 可见跨度 RMSE mm | 归一化 DTW | 共同截面比例 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in controls:
        section = row["sections"]
        lines.append(
            f"| {row['case']} | {_number(_fscore(row))} | {_number(_fscore(row, 1))} |"
            f" {_number(_fscore(row, 2))} | {_number(section['height_mm']['rmse'])} |"
            f" {_number(section['observed_thickness_mm']['rmse'])} |"
            f" {_number(section['normalized_contour_dtw']['mean'])} |"
            f" {_number(section['joint_supported_fraction'])} |"
        )
    dominance = summary["common_body_control"]
    lines += [
        "",
        "高度乘 1.4 的归一化轮廓近乎不变，但毫米高度误差增大，"
        "说明归一化 DTW 只能描述轮廓形状；轴向 1 mm 位姿偏差不会被自动配准消除。",
        f"错误根线的余料单独 F@0.5 mm={_number(dominance['defect_only_fscore'])}，"
        f"加入同一个 {dominance['common_body_points']} 点本体后整件 F-score="
        f"{_number(dominance['whole_cloud_fscore'])}。共用正常本体会掩盖余料的完全非匹配。",
        "",
        "40 个新样本的完整原始对照在 `comparisons_to_seed100.json`，"
        "两两 F@0.5 mm 在 CSV；它们共享工件和根线，属于一个实体组。"
        "这些统计不能当成独立测试集、企业真实性、模型提升或跨件泛化。",
        "",
        "## 稀疏与对侧观测可用性",
        "",
        "| 观测条件 | 点数 | F@0.5 mm | 共同可测截面 | 参考截面召回 | 两侧可测截面 | 高度 RMSE mm | 两侧跨度 RMSE mm |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in observations:
        section = row["sections"]
        lines.append(
            f"| {row['case']} | {row['fscore'][0]['generated_points']} | {_number(_fscore(row))} |"
            f" {section['joint_supported_sections']}/{section['station_count']} |"
            f" {_number(section['reference_section_recall'])} | {section['joint_two_flank_sections']} |"
            f" {_number(section['height_mm']['rmse'])} |"
            f" {_number(section['two_flank_thickness_mm']['rmse'])} |"
        )
    lines += [
        "",
        "单侧、对侧是对本轮合成表面施加的局部横向掩码，不是实际相机遮挡重建。"
        "已知共坐标融合用集合合并；错误融合对第二侧增加横向 0.5 mm 和法向 0.4 mm。"
        "这验证了融合误差的指标响应，不证明杨的实采点云配准问题已解决。",
        "2 mm 体素只保留原点，不生成体素质心或上采样补点。"
        "没有可测截面时，RMSE 与 DTW 保持未定义；相同部分的低误差不能替代完整覆盖。",
        "",
        "## C2M 正常误报与采样比例",
        "",
        "本次实验发现并修复了共享投影器的数值问题："
        "`trimesh.triangles.closest_point` 对点积及四次量使用绝对容差，"
        "直接计算米制小三角面时会将面内点误判为边上点。"
        "修复在每个面内减局部原点并除以最长边，调用同一三角面算法后恢复米坐标；"
        "候选及质心球补查两条路径共用该实现，保留零面积面和大面补查。",
        f"修复前后诊断保存在 `../{PROJECTION_DIAGNOSTIC.name}/`："
        "种子 1 的 256 个严格位于 CAD 面上的重心采样点，"
        "距离大于 1e-8 mm 的假异常由 2/256 降到 0/256；"
        "最大距离由 0.027083925160391775 mm 降到 3.5876540210090016e-11 mm。"
        "原注册回归与新增小面内点、法向距离、尺度、补查及退化面用例共 9 项通过。"
        "这是数值正确性修复，不代表真实件误报率得到同等改善。",
        "",
        f"[薛的原始工作页]({source / 'xue_anomaly_shape_generation.xml'})"
        "当前修订采用正常 C2M 距离 99.9% 分位数，约 0.000015 mm；"
        "会议纪要采用 99%，两者不同。本轮分别报告两个分位数。",
        "原页均匀采样的凸起 7/7 检出、7 TP/94 FP，精确率 6.93%；"
        "披缝 16/16、精确率 15.69%；环状残留 34/34、精确率 25.76%。"
        "局部加密后凸起 2,998/3,007、披缝 3,016/3,016、环状 3,034/3,034，"
        "精确率约 97%，正常点误报率分别为 0.0938%、0.0876%、0.1000%。"
        "作者明确指出误报数量变化很小，精确率提高主要由于缺陷采样比例增大。"
        "本轮未取得这些原始网格、标签与代码，不把原报告数字算作本轮复现结果。",
        "",
    ]
    if c2m_rows:
        lines += [
            "本轮复用 `registration_stress.SurfaceProjector` 的三角面距离入口。"
            "4,096 正常校准点和 4,096 独立正常检查点不重叠；"
            "只用正常距离锁定阈值后才读取合成缺陷标签。"
            "正常方向噪声标准差复用曹合成先验；它是压力代理，不是实际相机噪声标定。",
            "",
            "| 校准条件 | 分位 | 阈值 mm | 检查条件 | TP | FP | FN | 正常误报率 | 精确率 |",
            "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in c2m_rows:
            lines.append(
                f"| {row['calibration']} | {row['normal_quantile']} |"
                f" {row['threshold_mm']:.12g} | {row['case']} | {row['tp']} |"
                f" {row['fp']} | {row['fn']} | {_number(row['normal_false_positive_rate'])} |"
                f" {_number(row['precision'])} |"
            )
        lines += [
            "",
            "干净 CAD 的阈值处在浮点离散误差尺度；将它用于带噪正常件会误报。"
            "正常噪声校准不自动抵消 0.3 mm 位姿偏差。"
            "同一正常点集加 16 个或全部缺陷点时，正常误报数不变，"
            "精确率的变化包含正类采样比例变化。正常件召回率与 F1 不定义。",
        ]
    else:
        lines.append("本次命令跳过了 C2M，不能当作本轮验证通过。")
    lines += ["", "## 可追溯公开参考和实测缺失", ""]
    if external:
        lines += [
            "现有 SSAL 作者标注的注塑塑料飞边 RGB 图像通过 18 个原文件的 SHA256 和字节数核对，"
            "复用历史开发集选出的固定二维形态基线，在原 4 张留出图上重算：",
            "",
            "| 固定方法 | TP | FP | FN | Precision | Recall | F1 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for method, row in external["summary"].items():
            lines.append(
                f"| {method} | {row['tp']} | {row['fp']} | {row['fn']} |"
                f" {_number(row['precision'])} | {_number(row['recall'])} | {_number(row['f1'])} |"
            )
        lines.append(
            "这是独立来源的真实二维飞边与固定基线复核，留出图已被历史实验使用过，"
            "没有重新选参，也不是新增未见测试集。它不提供毫米尺度、三维飞边点云、"
            "同一金属铸件或对应正常参考；不能验证本轮 097 合成的三维相似度，"
            "也没有进行合成训练/真实测试。原始 URL、许可、文件哈希和逐图结果在 `public_rgb_validation.json`。"
        )
    else:
        lines.append("本次命令跳过公开 RGB 基线，未作为本轮证据。")
    lines += [
        "",
        "企业同件实采飞边、正常参考、经确认根线及标定尚缺。"
        "合成训练/真实测试的点级 AUROC、IoU、F1 留空，"
        "仿真运动通过、磨后观测放行与企业实测三项在本实验均未执行。",
        "",
        "## 运行与图表",
        "",
        "首次完整尝试 `../evaluation_01/` 在已知高度缩放对照处停止："
        "横向中心点约 1e-14 mm 舍入误差跨越分箱边界，归一化 DTW 由此错误改变；"
        "近零高度正常条带也错误定义了归一化轮廓。失败回执、40 个样本、原始对照均保留，"
        f"修复前后比较在 `../{METRIC_DIAGNOSTIC.name}/comparison.json`。"
        "新增 3 个修前失败用例覆盖分箱边界、零高轮廓及已知刚体变换下的截面数，"
        "本轮形态/脚本与共享注册器相关回归共 33 项通过。",
        "共享投影器修改后的独立注册套件在 `../registration_replay_01/`："
        "4 个正例、3 个预期拒绝、0 个意外失败。其误差预算 P95 仍为约 0.399752 mm，"
        "不支持 0.1 mm 目标。相关 Ruff 检查与格式检查通过；全仓 `scripts/verify.sh` 由主任务统一验证。",
        "",
        f"- 墙钟 {summary['wall_time_s']:.3f} s；CPU {summary['cpu_time_s']:.3f} s；"
        f"峰值 RSS {summary['peak_rss_kib']} KiB。没有创建、渲染或积分 MuJoCo 模型。",
        "- `metrics.png`：形态矩阵、已知对照与稀疏覆盖；"
        "`shape_controls.png`：沿线外伸和错误根线横向偏移；`public_rgb_flash.png`："
        "绿色为 TP、蓝色为 FP、橙色为 FN（若运行了公开基线）。",
        "",
        "```bash",
        "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl \\",
        ".venv/bin/python -m daiyi_grinding.shape_sampling \\",
        "  --output runs/enterprise_offline_20261123/shape_sampling_20261202/evaluation_reproduced",
        "```",
        "",
        "输出目录必须是该实验目录下新的子目录，已存在时拒绝覆盖。",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_experiment(
    output, *, sample_count=40, include_c2m=True, include_external=True
):
    """Save new geometry controls and audits without changing shared defaults."""
    if type(sample_count) is not int or not 2 <= sample_count <= 40:
        raise ValueError("Shape count must be an integer from 2 through 40")
    output = Path(output).resolve()
    if output == EXPERIMENT_ROOT.resolve() or not output.is_relative_to(
        EXPERIMENT_ROOT.resolve()
    ):
        raise ValueError(f"Output must be a new child of {EXPERIMENT_ROOT}")
    output.mkdir(parents=True, exist_ok=False)
    wall, cpu = time.perf_counter(), time.process_time()
    settings = load_profile(TEAM_PROFILE)
    bindings = _bind_sources(output)
    sigma_mm = settings["sensor_prior"]["depth_noise_sigma_mm"]
    protocol = {
        "schema": "daiyi-casting-shape-comparison-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "workpiece_id": "097",
        "source_kind": "supplied_nominal_CAD_and_existing_synthetic_generator",
        "normal_real_scan_obtained": False,
        "real_flash_reference_obtained": False,
        "yang_40_original_samples_obtained": False,
        "new_shape_count": sample_count,
        "shape_seeds": list(range(100, 100 + sample_count)),
        "fixed_root_seed": 9301,
        "requested_root_length_mm": 80.0,
        "parting_line_confirmed": False,
        "profile": TEAM_PROFILE,
        "inference_or_training_performed": False,
        "c2m_evaluated": include_c2m,
        "public_rgb_evaluated": include_external,
        "synthetic_normal_noise_sigma_mm": sigma_mm,
        "shared_entity_group": "097_CAD_root9301",
        "split_scope": "same-part same-root shape controls; no train/test split",
        "coordinates": "original workpiece frame, metres",
        "fscore_thresholds_mm": THRESHOLDS_MM,
        "section_spacing_mm": 2.0,
        "minimum_section_points": 6,
        "thickness_definition": "observed positive-excess lateral span; not plate wall thickness",
        "observation_masks": "synthetic lateral flanks; known common frame",
        "mujoCo_models_created": 0,
        "gpu_used": False,
        "command": [
            sys.executable,
            "-m",
            "daiyi_grinding.shape_sampling",
            *sys.argv[1:],
        ],
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "trimesh_version": trimesh.__version__,
        "thread_environment": {
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MUJOCO_GL",
            )
        },
    }
    _json(output / "protocol.json", protocol)
    root, samples, manifest = _make_samples(output, settings, sample_count)
    print(f"Saved {len(samples)} new CAD/root shapes", flush=True)
    controls, control_clouds = _controls(output, root, samples, sigma_mm)
    observations, _ = _observations(output, root, samples[0])
    comparisons, matrix = _shape_matrix(output, root, samples)
    print("Finished dimensional, DTW and density controls", flush=True)
    mesh = trimesh.load_mesh(DEFAULT_MESH, process=True)
    body, _ = _surface_points(mesh, 10000, np.random.default_rng(71102))
    np.savez_compressed(output / "nominal_CAD_cloud.npz", points_m=body)
    whole = point_cloud_fscore(
        np.vstack([body, control_clouds["wrong_root_20mm"]]),
        np.vstack([body, samples[0]["points_m"]]),
        (0.5,),
    )[0]
    c2m_rows = _c2m(output, mesh, samples[0], sigma_mm) if include_c2m else []
    print("Finished C2M normal controls", flush=True)
    external = _external_validation(output) if include_external else None
    _plots(
        output,
        comparisons,
        matrix,
        controls,
        observations,
        root,
        control_clouds,
    )
    changed = [
        row["path"]
        for row in bindings
        if _sha256(project.ROOT / row["path"]) != row["sha256"]
    ]
    if changed:
        raise RuntimeError(
            f"Experiment inputs changed during this run: {changed}"
        )
    summary = {
        "schema": protocol["schema"],
        "status": "complete",
        "sample_count": len(samples),
        "c2m_evaluated": include_c2m,
        "public_rgb_evaluated": include_external,
        "continuous_samples": sum(not row["interrupted"] for row in samples),
        "interrupted_samples": sum(row["interrupted"] for row in samples),
        "root_length_mm": float(root.arc_m[-1] * 1000),
        "exposed_point_count_min": min(
            row["exposed_points"] for row in manifest
        ),
        "exposed_point_count_max": max(
            row["exposed_points"] for row in manifest
        ),
        "wall_time_s": time.perf_counter() - wall,
        "cpu_time_s": time.process_time() - cpu,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "source_hashes_unchanged": True,
        "common_body_control": {
            "common_body_points": len(body),
            "defect_only_fscore": _fscore(controls[5]),
            "whole_cloud_fscore": whole["fscore"],
        },
        "enterprise_realism_validated": False,
        "generalization_validated": False,
        "synthetic_training_real_testing": "not performed; matching real 3D reference absent",
        "motion_acceptance": "not performed",
        "post_grind_observation_acceptance": "not performed",
        "enterprise_measured_acceptance": "not performed",
    }
    _json(output / "summary.json", summary)
    _report(output, summary, controls, observations, c2m_rows, external)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sample-count", type=int, default=40)
    parser.add_argument("--skip-c2m", action="store_true")
    parser.add_argument("--skip-external", action="store_true")
    args = parser.parse_args(argv)
    run_experiment(
        args.output,
        sample_count=args.sample_count,
        include_c2m=not args.skip_c2m,
        include_external=not args.skip_external,
    )


if __name__ == "__main__":
    main()
