"""Integrate 021 CAD motion and verify fresh signed depths at unchanged points.

Run with EGL and single CPU threads. This runner holds the existing MuJoCo lock
internally; do not wrap the command in another flock of that same lock.
The declared nominal chart retains the earlier 021 preflight's three CAD points.
Synthetic stock parameters are inputs to the plant, never to path selection.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import importlib.metadata
import json
import os
import shlex
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .perception import project
from .project import ROOT
from .thin_reference import detect_thin_reference
from .workstation_inspection import (
    CELL_DETECTOR_CONFIG,
    MAX_REINSPECTION_DEPTH_FRAMES,
    Inspection,
    observed_normal_height_mm,
    sample_depth,
    surface_normals,
)
from .workstation_model import Workstation, source_hashes, write_json
from .workstation_motion import GeometricRemoval, execute
from .workstation_planning import build_plan
from .workstation_quality import Reinspection
from .workstation_receipts import check_station_motion
from .workstation_regrind import regrind_paths

RUN_ROOT = ROOT / "runs/enterprise_offline_20261123/cad021_20261202"
LOCK_PATH = ROOT / "runs/enterprise_offline_20261123/mujoco.lock"
LEGACY_VALIDATION = (
    ROOT / "runs/enterprise_offline_20261123/p0b_planning_03/validate.py"
)
CPU_ENVIRONMENT = {
    "MUJOCO_GL": "egl",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}


def _save(path, value):
    write_json(
        path,
        json.loads(
            json.dumps(
                value, default=lambda item: item.tolist(), allow_nan=False
            )
        ),
    )


def _reference(path):
    path = Path(path).resolve()
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


@contextmanager
def mujoco_lock():
    """Serialize model creation, rendering and integration in this runner."""
    with LOCK_PATH.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def nominal_chart():
    """Return the reproducible CAD input, independently of any added stock."""
    return {
        "workpiece_id": "021",
        "coordinate_frame": "workpiece_021",
        "units": "m",
        "source": "declared 361 mm top-flange CAD chart from 021 preflight",
        "source_reference": _reference(LEGACY_VALIDATION),
        "paths": [
            {
                "segment_id": 1,
                "detection_id": 1,
                "kind": "burr",
                "coordinate_frame": "workpiece_021",
                "nominal_xyz": [
                    [-0.205, 0.089, 0.361],
                    [-0.204, 0.089, 0.361],
                    [-0.203, 0.089, 0.361],
                ],
                "normal": [0, 0, 1],
                "recipe": {"feed_mm_s": 7},
                "root_source": (
                    "declared reproducible nominal CAD chart; "
                    "machining requires fresh signed depth confirmation"
                ),
            }
        ],
    }


def process_input(chart):
    """Declare plant stock separately from the controller's nominal chart."""
    path = chart["paths"][0]
    return {
        "workpiece_id": chart["workpiece_id"],
        "coordinate_frame": chart["coordinate_frame"],
        "units": chart["units"],
        "nominal_xyz": copy.deepcopy(path["nominal_xyz"]),
        "normal": copy.deepcopy(path["normal"]),
        "peak_height_mm": 1.5,
        "height_variation_mm": 0.05,
        "footprint_radius_mm": 3.5,
        "scope": "explicit_synthetic_process",
    }


def registered_targets(chart):
    """Freeze the original three points and bilateral normal-control points."""
    points = np.asarray(chart["paths"][0]["nominal_xyz"], float)
    center = points.mean(axis=0)
    guard_points = center + [[0, -0.009, 0], [0, 0.009, 0]]
    return [
        {
            "id": 1,
            "kind": "burr",
            "points": points.tolist(),
            "normals": [[0, 0, 1]] * len(points),
        },
        {
            "id": 2,
            "kind": "normal",
            "points": guard_points.tolist(),
            "normals": [[0, 0, 1]] * len(guard_points),
        },
    ]


def audit_021(sim, chart):
    """Reject frame/geometry inconsistency; describe unmeasured payload limits."""
    import trimesh

    package = sim.workpiece_package
    if (
        package.workpiece_id != "021"
        or chart["workpiece_id"] != "021"
        or chart["coordinate_frame"] != package.coordinate_frame
        or chart["units"] != "m"
        or any(
            path["coordinate_frame"] != package.coordinate_frame
            for path in chart["paths"]
        )
    ):
        raise ValueError("021 CAD 名义图身份、坐标或单位不一致")
    mesh = trimesh.load_mesh(package.mesh_path, process=True)
    if not np.allclose(mesh.bounds, package.bounds_m, atol=1e-8, rtol=0):
        raise ValueError("021 STL 与声明坐标边界不一致")
    points = np.vstack(
        [target["points"] for target in registered_targets(chart)]
    )
    _, distances, faces = trimesh.proximity.closest_point_naive(mesh, points)
    if np.any(distances > 1e-7) or np.any(
        mesh.face_normals[faces] @ [0, 0, 1] < 0.99
    ):
        raise ValueError("021 名义加工/复检点未落在实际 CAD 顶面上")
    geom = sim.model.geom("wp_0").id
    mesh_id = sim.model.geom_dataid[geom]
    start = sim.model.mesh_vertadr[mesh_id]
    count = sim.model.mesh_vertnum[mesh_id]
    rotation = Rotation.from_quat(
        sim.model.geom_quat[geom][[1, 2, 3, 0]]
    ).as_matrix()
    compiled = (
        sim.model.mesh_vert[start : start + count] @ rotation.T
        + sim.model.geom_pos[geom]
    )
    compiled_bounds = np.array([compiled.min(axis=0), compiled.max(axis=0)])
    if not np.allclose(compiled_bounds, mesh.bounds, atol=2e-7, rtol=0):
        raise ValueError("021 编译网格经过了未声明的缩放或局部坐标变换")
    pose = sim.body_transform(sim.workpiece)
    if not (
        np.allclose(pose[:3, :3], sim.loading_rotation, atol=1e-10)
        and np.allclose(pose[:3, 3], package.loading_position, atol=1e-10)
    ):
        raise ValueError("021 初始实体位姿与工件包装载坐标不一致")
    mass = float(sim.model.body_mass[sim.workpiece])
    moments = sim.model.body_inertia[sim.workpiece]
    center = sim.model.body_ipos[sim.workpiece]
    extent = np.maximum(
        np.abs(mesh.bounds[0] - center), np.abs(mesh.bounds[1] - center)
    )
    bounds = mass * np.array(
        [
            extent[1] ** 2 + extent[2] ** 2,
            extent[0] ** 2 + extent[2] ** 2,
            extent[0] ** 2 + extent[1] ** 2,
        ]
    )
    inertial_rotation = Rotation.from_quat(
        sim.model.body_iquat[sim.workpiece][[1, 2, 3, 0]]
    ).as_matrix()
    body_tensor = inertial_rotation @ np.diag(moments) @ inertial_rotation.T
    if (
        not np.isfinite(np.r_[mass, moments, center]).all()
        or mass <= 0
        or np.any(moments <= 0)
        or moments.max() > moments.sum() - moments.max() + 1e-9
        or np.any(center < mesh.bounds[0])
        or np.any(center > mesh.bounds[1])
        or np.any(np.diag(body_tensor) > bounds + 1e-9)
    ):
        raise ValueError("021 质量、质心或惯量违反有限正值/几何适用边界")
    return {
        "package": package.summary(),
        "actual_stl_bounds_m": mesh.bounds.tolist(),
        "compiled_visual_bounds_m": compiled_bounds.tolist(),
        "nominal_point_distance_mm": (distances * 1000).tolist(),
        "nominal_normals": mesh.face_normals[faces].tolist(),
        "cad_watertight": bool(mesh.is_watertight),
        "cad_volume_used_for_payload_inference": False,
        "mass_kg": mass,
        "center_of_mass_workpiece_m": center.tolist(),
        "principal_inertia_kg_m2": moments.tolist(),
        "body_frame_inertia_kg_m2": body_tensor.tolist(),
        "aabb_inertia_upper_bounds_kg_m2": bounds.tolist(),
        "finite_positive_geometric_checks_passed": True,
        "payload_source": "unchanged supplied 021 scene assumptions",
        "payload_measured": False,
        "physical_grasp_validated": False,
        "datum_marker_z_m": float(sim.model.site("workpiece_datum").pos[2]),
        "datum_marker_below_stl_mm": float(
            (mesh.bounds[0, 2] - sim.model.site("workpiece_datum").pos[2])
            * 1000
        ),
        "datum_marker_used_as_material_surface": False,
    }


def scan_021(sim, targets, *, seed, prefix):
    """Acquire six new sensor views without reading private stock metadata."""
    rotation = Inspection(sim, seed)
    tracker = Reinspection(
        targets,
        protected_zones=sim.workpiece_package.protected_zones,
        coordinate_frame=sim.workpiece_package.coordinate_frame,
        exclusion_radius_m=max(sim.tool.footprint_radius + 0.008, 0.015),
    )
    sensor = sim.cell_config["camera"]
    width, height = sensor["width"], sensor["height"]
    frame_count = MAX_REINSPECTION_DEPTH_FRAMES
    tolerance = sim.cell_config["planning"]["target_remaining_height_mm"]
    points = np.vstack([target["points"] for target in targets])
    signals, views = [], []
    for index, angle in enumerate(sim.cell_config["turntable"]["angles_deg"]):
        rotation.rotate(angle)
        rgb = sim.render(width=width, height=height)
        ideal = sim.render(width=width, height=height, mode="depth")
        reference = sim.render(
            width=width, height=height, mode="depth", reference=True
        )
        labels = sim.render(
            width=width, height=height, mode="segmentation", reference=True
        )
        intrinsics, camera = sim.camera_info(width=width, height=height)
        acquisition_seed = seed + 15191 + index * 991
        depth, frames, counts = sample_depth(
            ideal,
            np.random.default_rng(acquisition_seed),
            sensor["depth_noise_sigma_mm"] / 1000,
            sensor["dropout_probability"],
            frame_count,
        )
        detections, observation = detect_thin_reference(
            rgb,
            depth,
            reference,
            intrinsics,
            camera,
            inspection_bounds=rotation.inspection_bounds,
            reference_object_mask=labels[..., 0] == sim.model.geom("wp_0").id,
            allow_sloped_surface=True,
            config=CELL_DETECTOR_CONFIG,
        )
        observation["normals"] = surface_normals(
            observation["reference_xyz"], camera
        )
        valid_counts = counts[observation["surface"]]
        if len(valid_counts):
            observation["noise_sigma_mm"] *= np.sqrt(
                frame_count / valid_counts.min()
            )
        observation["depth_sample_counts"] = counts
        observation["depth_frame_count"] = frame_count
        excluded = np.zeros(depth.shape, dtype=bool)
        for detection in detections:
            excluded[tuple(detection.pixels.T)] = True
            measured = observed_normal_height_mm(detection, observation)
            if measured is not None and measured > tolerance:
                signals.append(
                    {
                        "view": index,
                        "kind": detection.kind,
                        "normal_height_mm": measured,
                    }
                )
        tracker.observe(observation, index, excluded_mask=excluded)
        uv = project(points, intrinsics, camera)
        inside = (
            np.isfinite(uv).all(axis=1)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < width - 0.5)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < height - 0.5)
        )
        pixels = np.full((len(points), 2), -1, dtype=int)
        pixels[inside] = np.rint(uv[inside]).astype(int)
        raw_anchor_samples = np.full((frame_count, len(points)), np.nan)
        u, v = pixels[inside].T
        raw_anchor_samples[:, inside] = frames[:, v, u]
        name = f"{prefix}view_{index:02d}"
        Image.fromarray(rgb).save(sim.output / f"{name}_rgb.png")
        observation_path = sim.output / f"{name}_observation.npz"
        np.savez_compressed(
            observation_path,
            rgb=rgb,
            depth=depth.astype(np.float32),
            rendered_depth=ideal,
            reference_depth=reference,
            K=intrinsics,
            T_workpiece_camera=camera,
            T_world_workpiece=sim.body_transform(sim.workpiece),
            surface=observation["surface"],
            selection=observation["selection"],
            depth_sample_counts=counts.astype(np.uint8),
            depth_frame_count=frame_count,
            measured_noise_sigma_mm=observation["noise_sigma_mm"],
            acquisition_seed=acquisition_seed,
            registered_points_m=points,
            raw_anchor_pixels=pixels,
            raw_anchor_depth_samples_m=raw_anchor_samples.astype(np.float32),
        )
        views.append(
            {
                "index": index,
                "encoder_angle_deg": float(
                    np.rad2deg(sim.data.qpos[sim.table_qadr])
                ),
                "simulation_time_s": float(sim.data.time),
                "acquisition_seed": acquisition_seed,
                "depth_frame_count": frame_count,
                "observation": _reference(observation_path),
            }
        )
    rotation.rotate(360)
    quality = tracker.report(tolerance, whole_workpiece_scan=True)
    quality["independent_geometric_signals"] = signals
    quality["observational_release"] &= not signals
    quality["source"] = "fresh RGB-D samples at unchanged registered CAD points"
    quality["coordinate_frame"] = sim.workpiece_package.coordinate_frame
    quality["enterprise_acceptance_passed"] = False
    _save(sim.output / f"{prefix}quality.json", quality)
    _save(sim.output / f"{prefix}views.json", views)
    return quality, views


def observed_change(before, after):
    """Compare identical registered points using independent signed intervals."""
    previous = {row["id"]: row for row in before["regions"]}
    differences, lower_bounds = [], []
    for row in after["regions"]:
        initial = previous[row["id"]]
        if initial["points_m"] != row["points_m"]:
            raise ValueError("021 复检更换了登记测点")
        for first, last, first_interval, last_interval in zip(
            initial["anchor_estimates_mm"],
            row["anchor_estimates_mm"],
            initial["anchor_bounds_mm"],
            row["anchor_bounds_mm"],
            strict=True,
        ):
            if first is None or last is None:
                continue
            differences.append(first - last)
            lower_bounds.append(first_interval[0] - last_interval[1])
    return {
        "paired_anchors": len(differences),
        "same_points": True,
        "mean_removed_mm": float(np.mean(differences)) if differences else None,
        "largest_confirmed_removed_lower_mm": max(lower_bounds)
        if lower_bounds
        else None,
        "truth_used_for_measurement": False,
    }


class RecordedRemoval(GeometricRemoval):
    """Record actual-pose stock engagement separately from collision forces."""

    def __init__(self, sim, rate_mm_s):
        super().__init__(sim, rate_mm_s=rate_mm_s)
        self.engagement_seconds = 0.0
        self.engagements = []

    def cut(self, duration_s=0.0):
        before = [part["vertices"].copy() for part in self.parts]
        active = super().cut(duration_s)
        modified = sum(
            int(np.count_nonzero(np.any(old != part["vertices"], axis=1)))
            for old, part in zip(before, self.parts, strict=True)
        )
        if modified:
            self.engagement_seconds += duration_s
            self.engagements.append(
                {
                    "simulation_time_s": float(self.sim.data.time),
                    "duration_s": duration_s,
                    "modified_vertices": modified,
                    "T_world_workpiece": self.sim.body_transform(
                        self.sim.workpiece
                    ).tolist(),
                }
            )
        return active

    def summary(self):
        return {
            **super().summary(),
            "actual_pose_engagement_seconds": self.engagement_seconds,
            "engagement_intervals": len(self.engagements),
            "engagement_source": (
                "positive stock inside actual integrated belt footprint; "
                "independent of collision-force contact counts"
            ),
        }


def _run_case(output, *, case, seed, chart, rate_mm_s):
    """Run the same observation-driven policy for normal and synthetic input."""
    sim = None
    stage = "model_creation"
    result = {
        "case": case,
        "scope": "offline_simulation",
        "physical_controller_used": False,
        "truth_used_for_control": False,
        "enterprise_acceptance_passed": False,
        "executions": [],
    }
    try:
        sim = Workstation(
            output,
            seed=seed,
            case=case,
            workpiece_id="021",
            casting_profile=process_input(chart),
        )
        stage = "cad_payload_audit"
        audit = audit_021(sim, chart)
        _save(sim.output / "cad_payload_audit.json", audit)
        targets = registered_targets(chart)
        _save(sim.output / "registered_targets.json", targets)
        sources = copy.deepcopy(chart["paths"])
        allowance = sim.cell_config["planning"]["material_allowance_mm"]
        for path in sources:
            path["material_allowance_mm"] = allowance
        stage = "initial_observation"
        before, before_views = scan_021(
            sim, targets, seed=seed, prefix="before_"
        )
        _save(sim.output / "initial_quality.json", before)
        result["initial_quality"] = before
        result["initial_views"] = before_views
        quality = before
        removal = None
        max_regrinds = sim.cell_config["planning"]["max_reinspection_passes"]
        result["maximum_regrinds"] = max_regrinds
        for round_index in range(max_regrinds + 1):
            if quality["observational_release"]:
                result["stop_reason"] = (
                    "normal_control_no_machining"
                    if not result["executions"]
                    else "observed_regions_verified"
                )
                break
            paths, selection = regrind_paths(
                targets,
                quality,
                sources,
                start_segment_id=1 + round_index * 10,
                rate_mm_s=rate_mm_s if round_index else None,
            )
            _save(
                sim.output / f"round_{round_index:02d}_selection.json",
                selection,
            )
            _save(
                sim.output / f"round_{round_index:02d}_selected_paths.json",
                paths,
            )
            if not paths or selection["unmapped_anchors"]:
                result["stop_reason"] = selection["reason"]
                break
            stage = f"round_{round_index:02d}_planning"
            state = sim.data.qpos.copy()
            commands, admitted, checked = build_plan(sim, paths)
            if not np.array_equal(state, sim.data.qpos):
                raise RuntimeError("021 规划改变了积分状态")
            _save(
                sim.output / f"round_{round_index:02d}_preflight.json",
                checked,
            )
            _save(
                sim.output / f"round_{round_index:02d}_commands.json",
                commands,
            )
            _save(
                sim.output / f"round_{round_index:02d}_admitted_paths.json",
                admitted,
            )
            if (
                not admitted
                or not checked["all_paths_passed"]
                or checked["contact_count"]
            ):
                result["stop_reason"] = "motion_preflight_blocked"
                result["blocked_preflight"] = checked
                break
            stage = f"round_{round_index:02d}_integration"
            if removal is None:
                removal = RecordedRemoval(sim, rate_mm_s)
            feedback, removal = execute(
                sim,
                commands,
                "removal",
                lambda state: None,
                realtime_factor=0,
                removal=removal,
                prefix=f"round_{round_index:02d}_",
            )
            execution = {
                "round_index": round_index,
                "path_count": len(admitted),
                "preflight": checked,
                "execution": feedback,
            }
            result["executions"].append(execution)
            _save(sim.output / "engagements.json", removal.engagements)
            execution["motion_verification"] = check_station_motion(
                sim, feedback
            )
            if not execution["motion_verification"]["passed"]:
                result["stop_reason"] = "integrated_motion_gate_failed"
                break
            stage = f"round_{round_index:02d}_independent_reinspection"
            quality, views = scan_021(
                sim,
                targets,
                seed=seed + (round_index + 1) * 100003,
                prefix=f"after_{round_index:02d}_",
            )
            execution["reinspection"] = quality
            execution["reinspection_views"] = views
            execution["observed_change"] = observed_change(before, quality)
            print(
                json.dumps(
                    {
                        "case": case,
                        "round_index": round_index,
                        "steps": feedback["simulation_steps"],
                        "unexpected_contacts": feedback[
                            "unexpected_contact_count"
                        ],
                        "surface_tracking_p95_mm": feedback[
                            "surface_tracking_p95_mm"
                        ],
                        "verified": quality["verified"],
                        "needs_rework": quality["needs_rework"],
                    }
                ),
                flush=True,
            )
            _save(sim.output / "result.json", result)
        else:
            result["stop_reason"] = (
                "observed_regions_verified"
                if quality["observational_release"]
                else "bounded_regrind_budget_exhausted"
            )
        result["final_quality"] = quality
        result["simulation_steps"] = sum(
            row["execution"]["simulation_steps"] for row in result["executions"]
        )
        result["robot_grinding_motion_executed"] = bool(result["executions"])
        result["observational_release"] = quality["observational_release"]
        result["same_registered_points"] = True
        result["nominal_cad_modified"] = False
        result["payload_audit"] = audit
        result["removal"] = removal.summary() if removal is not None else None
        result["normal_control_passed"] = (
            not result["executions"] and quality["observational_release"]
            if case == "normal"
            else None
        )
        result["simulation_validation_passed"] = (
            result["normal_control_passed"]
            if case == "normal"
            else bool(result["executions"])
            and all(
                row["motion_verification"]["passed"]
                for row in result["executions"]
            )
            and quality["observational_release"]
            and result["removal"]["modified_vertices"] > 0
            and result["executions"][-1]["observed_change"][
                "largest_confirmed_removed_lower_mm"
            ]
            > 0
        )
        _save(sim.output / "result.json", result)
        return result
    except BaseException as error:
        result["stop_reason"] = (
            "user_cancelled" if isinstance(error, KeyboardInterrupt) else stage
        )
        result["error"] = {"type": type(error).__name__, "message": str(error)}
        if sim is not None:
            _save(
                sim.output / "integrated_state_at_stop.json",
                {
                    "time_s": float(sim.data.time),
                    "qpos": sim.data.qpos,
                    "qvel": sim.data.qvel,
                    "eq_active": sim.data.eq_active,
                },
            )
        Path(output).mkdir(parents=True, exist_ok=True)
        _save(Path(output) / "result.json", result)
        raise
    finally:
        if sim is not None:
            sim.close()


def _report(output, summary):
    normal = summary["cases"]["normal"]
    process = summary["cases"]["cad021_process"]
    audit = process["payload_audit"]
    rows = []
    for row in process["executions"]:
        feedback = row["execution"]
        quality = row.get("reinspection", {})
        rows.append(
            f"| {row['round_index']} | {feedback['simulation_steps']} | "
            f"{feedback['simulated_seconds']:.3f} | "
            f"{feedback['unexpected_contact_count']} | "
            f"{feedback['surface_tracking_p95_mm']:.6f} | "
            f"{quality.get('verified', 0)} / "
            f"{len(quality.get('regions', []))} |"
        )
    command = shlex.join(summary["command"])
    removal = process.get("removal") or {}
    final = process.get("final_quality") or {}
    observed = [
        f"| {label} | {region['observed_anchors']} / {region['anchors']} | "
        f"{region['lower_peak_mm']:.4f} | {region['upper_peak_mm']:.4f} |"
        for label, region in zip(
            ("加工区", "两侧对照区"), final.get("regions", [])
        )
        if region["lower_peak_mm"] is not None
        and region["upper_peak_mm"] is not None
    ]
    text = f"""# 021 底座磨削与同点复检

正常件下发 {len(normal["executions"])} 轮磨削。模拟凸起执行 {len(process["executions"])} 轮，终检合格 {final.get("verified", 0)}/{len(final.get("regions", []))} 区。

## 实验输入

工件采用企业 021 STL。轨迹取自顶面的三个名义点，x 为 −205、−204、−203 mm，y 为 89 mm，z 为 361 mm，法向 +Z。首磨进给为 7 mm/s。
仿真凸起半径为 3.5 mm，峰高设定为 1.5±0.05 mm。本次假设的去除率为 {summary["command"][-1]} mm/s。每轮根据新深度图确认正余量，再在许可的名义轨迹上规划。最多回磨 {process["maximum_regrinds"]} 次。

## 运动与复检

| 轮次（0 为首磨） | 积分步数 | 仿真时长 s | 非预期接触 | 跟踪 P95 mm | 合格区域 |
| --- | ---: | ---: | ---: | ---: | --- |
{chr(10).join(rows)}

砂带在实际积分位姿下切到模拟余料 {removal.get("actual_pose_engagement_seconds", 0):.3f} s。六个编码器视角分别取 {MAX_REINSPECTION_DEPTH_FRAMES} 帧深度，在磨前登记的三个加工点和两个对照点计算双边区间。仿真判据为 ±0.30 mm。

| 终检位置 | 已测点 / 登记点 | 最低下界 mm | 最高上界 mm |
| --- | ---: | ---: | ---: |
{chr(10).join(observed)}

## 适用范围与复现

STL 为开口网格。动力学采用来源场景的 {audit["mass_kg"]:.1f} kg 负载及 {audit["principal_inertia_kg_m2"]} kg·m² 惯量。现场仍需测量实际负载、夹持、相机标定和材料去除率。仿真只更新添加的余料网格，实物型面、过磨和粗糙度待测。

在项目根目录执行下面的命令，复跑时给 `--output` 指定新目录。

```bash
{command}
```

正常件结束于 `{normal["stop_reason"]}`，模拟凸起结束于 `{process["stop_reason"]}`。原始深度、同点记录、完整命令和积分回执保存在各工况目录。
"""
    (output / "report.md").write_text(text, encoding="utf-8")


def run(output, *, seed=20261202, rate_mm_s=0.5):
    """Persist new reproducible 021 cases under the permitted experiment root."""
    output = Path(output).resolve()
    if output == RUN_ROOT or not output.is_relative_to(RUN_ROOT.resolve()):
        raise ValueError("021 运行须使用 cad021_20261202 下的新子目录")
    if not np.isfinite(rate_mm_s) or rate_mm_s <= 0:
        raise ValueError("模拟去除率须为正有限 mm/s")
    for name, expected in CPU_ENVIRONMENT.items():
        if os.environ.get(name) != expected:
            raise RuntimeError(f"Expected {name}={expected}")
    output.mkdir(parents=True, exist_ok=False)
    chart = nominal_chart()
    command = [
        "env",
        *(f"{key}={value}" for key, value in CPU_ENVIRONMENT.items()),
        str(ROOT / ".venv/bin/python"),
        "-m",
        "daiyi_grinding.cad021_validation",
        "--output",
        str(output),
        "--seed",
        str(seed),
        "--rate-mm-s",
        str(rate_mm_s),
    ]
    _save(
        output / "inputs.json",
        {
            "nominal_chart": chart,
            "synthetic_process_input": process_input(chart),
            "seed": seed,
            "synthetic_removal_rate_mm_s": rate_mm_s,
            "environment": CPU_ENVIRONMENT,
            "lock_path": str(LOCK_PATH),
            "lock_owner": "this runner; no additional outer flock",
            "command": command,
        },
    )
    hashes = source_hashes("021")
    hashes[Path(__file__).name] = _reference(__file__)["sha256"]
    hashes["workstation_receipts.py"] = _reference(
        Path(__file__).with_name("workstation_receipts.py")
    )["sha256"]
    _save(output / "source_hashes.json", hashes)
    snapshots = output / "source_snapshot"
    snapshots.mkdir()
    for name in hashes:
        path = ROOT / "src/daiyi_grinding" / name
        if path.is_file():
            (snapshots / name).write_bytes(path.read_bytes())
    start = time.monotonic()
    cases = {}
    with mujoco_lock():
        for case in ("normal", "cad021_process"):
            cases[case] = _run_case(
                output / case,
                case=case,
                seed=seed,
                chart=chart,
                rate_mm_s=rate_mm_s,
            )
            print(
                json.dumps(
                    {
                        "case": case,
                        "passed": cases[case]["simulation_validation_passed"],
                        "stop_reason": cases[case]["stop_reason"],
                    }
                ),
                flush=True,
            )
    summary = {
        "cases": cases,
        "command": command,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("mujoco", "numpy", "scipy", "trimesh")
        },
        "seconds": time.monotonic() - start,
        "simulation_validation_passed": all(
            case["simulation_validation_passed"] for case in cases.values()
        ),
        "physical_controller_used": False,
        "truth_used_for_control": False,
        "enterprise_acceptance_passed": False,
    }
    _save(output / "summary.json", summary)
    _report(output, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--rate-mm-s", type=float, default=0.5)
    args = parser.parse_args()
    summary = run(args.output, seed=args.seed, rate_mm_s=args.rate_mm_s)
    if not summary["simulation_validation_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
