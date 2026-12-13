"""Run explicitly selected photo-approximation packages in the ESTUN cell.

This runner owns the shared MuJoCo lock for every model, FK, render and step.
Research geometry, side jaws, loading supports and payloads are independent
assumptions. Production defaults and original CAD are never rewritten.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shlex
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .cad021_validation import (
    CPU_ENVIRONMENT,
    LOCK_PATH,
    RecordedRemoval,
    _reference,
    _save,
    mujoco_lock,
    observed_change,
)
from .cad021_validation import scan_021 as scan_registered_cad
from .company_station_packages import (
    RESEARCH_IDS,
    RUN_ROOT,
    SAMPLE_DIRECTORY,
    prepare_package,
)
from .company_station_process import (
    cad_surface_distance,
    nominal_chart,
    process_input,
    registered_targets,
    surface_basis,
    surface_heights,
)
from .project import ROOT
from .workpiece_packages import load_workpiece_package
from .workstation_model import Workstation, source_hashes
from .workstation_motion import execute, unexpected_contacts
from .workstation_planning import build_plan
from .workstation_receipts import check_station_motion
from .workstation_regrind import regrind_paths

STATION_ROOT = RUN_ROOT / "station"


def audit_grasp_pairing(sim):
    """Query actual grasp CAD distances despite the intentional body exclusion."""
    import mujoco

    state = sim.data.qpos.copy()
    loading = np.eye(4)
    loading[:3, :3] = sim.loading_rotation
    loading[:3, 3] = sim.loading_position
    q, position_error, angle_error = sim.ik(
        loading @ sim.workpiece_from_gripper, sim.home
    )
    sim.set_scratch_pose(q, attached=False)
    workpiece = [
        index
        for index in range(sim.model.ngeom)
        if sim.model.geom(index).name.startswith("wp_proxy_")
    ]
    rows = []
    for index in range(
        len(
            sim.workpiece_package.declaration[
                "research_gripper_collision_meshes"
            ]
        )
    ):
        gripper = sim.model.geom(f"gripper_proxy_{index}").id
        distance, other = min(
            (
                mujoco.mj_geomDistance(
                    sim.model, sim.scratch, gripper, part, 1.0, None
                ),
                part,
            )
            for part in workpiece
        )
        rows.append(
            {
                "gripper_geom": sim.model.geom(gripper).name,
                "workpiece_geom": sim.model.geom(other).name,
                "minimum_signed_distance_mm": distance * 1000,
                "is_intended_jaw": index in {3, 4},
            }
        )
    if not np.array_equal(state, sim.data.qpos):
        raise RuntimeError("研究夹持几何审计改变了积分状态")
    if any(
        row["minimum_signed_distance_mm"] < -0.4
        for row in rows
        if not row["is_intended_jaw"]
    ):
        raise ValueError(f"研究夹架与正常 CAD 实体干涉：{rows}")
    if any(
        not -0.4 <= row["minimum_signed_distance_mm"] <= 0.2
        for row in rows
        if row["is_intended_jaw"]
    ):
        raise ValueError(f"研究夹爪未与实际 CAD 配对接触：{rows}")
    return {
        "source": "direct signed MuJoCo geometry distances, bypassing only the intentional body exclusion for audit",
        "rows": rows,
        "collision_pieces": len(workpiece),
        "fk_position_error_mm": position_error * 1000,
        "fk_orientation_error_deg": np.rad2deg(angle_error),
        "integrated_state_unchanged": True,
        "paired_jaws": True,
        "nonjaw_clear": True,
        "physical_holding_force_measured": False,
    }


def audit_geometry(sim, chart):
    """Check source, compiled CAD, chart, payload and initial obstacle state."""
    import trimesh

    package = sim.workpiece_package
    mesh = trimesh.load_mesh(package.mesh_path, process=True)
    points = np.vstack(
        [target["points"] for target in registered_targets(chart)]
    )
    normal = chart["paths"][0]["normal"]
    projected = points @ surface_basis(normal)
    if not np.allclose(
        surface_heights(mesh, projected[:, :2], normal),
        projected[:, 2],
        atol=1e-7,
        rtol=0,
    ):
        raise ValueError("研究加工/对照点没有完整落在同一 CAD 平面")
    visual = sim.model.geom("wp_0").id
    mesh_id = sim.model.geom_dataid[visual]
    start, count = (
        sim.model.mesh_vertadr[mesh_id],
        sim.model.mesh_vertnum[mesh_id],
    )
    rotation = Rotation.from_quat(
        sim.model.geom_quat[visual][[1, 2, 3, 0]]
    ).as_matrix()
    compiled = (
        sim.model.mesh_vert[start : start + count] @ rotation.T
        + sim.model.geom_pos[visual]
    )
    compiled_bounds = np.array([compiled.min(axis=0), compiled.max(axis=0)])
    if not np.allclose(
        mesh.bounds, package.bounds_m, atol=1e-8, rtol=0
    ) or not np.allclose(compiled_bounds, mesh.bounds, atol=2e-7, rtol=0):
        raise ValueError("研究网格、声明和编译后的米制边界不一致")
    mass = float(sim.model.body_mass[sim.workpiece])
    moments = sim.model.body_inertia[sim.workpiece]
    if (
        not np.isfinite(np.r_[mass, moments]).all()
        or mass <= 0
        or np.any(moments <= 0)
        or moments.max() > moments.sum() - moments.max() + 1e-9
    ):
        raise ValueError("研究负载质量或惯量无效")
    contacts = unexpected_contacts(sim, sim.data, "home")
    if contacts:
        raise ValueError(f"研究装载初始障碍碰撞：{contacts}")
    jaw_points = package.declaration["research_tooling"][
        "contact_points_workpiece_m"
    ]
    jaw_distances, jaw_normals = cad_surface_distance(mesh, jaw_points)
    if np.any(jaw_distances > 1e-7) or np.any(np.abs(jaw_normals[:, 1]) < 0.8):
        raise ValueError("研究夹爪未与实际 CAD 外侧建立成对几何接触")
    return {
        "package": package.summary(),
        "mapping": package.declaration["research_mapping"],
        "actual_stl_bounds_m": mesh.bounds.tolist(),
        "compiled_visual_bounds_m": compiled_bounds.tolist(),
        "cad_watertight": bool(mesh.is_watertight),
        "cad_sha256": _reference(package.mesh_path)["sha256"],
        "payload_assumption": package.declaration["payload_assumption"],
        "tooling_assumption": package.declaration["research_tooling"],
        "mass_kg": mass,
        "principal_inertia_kg_m2": moments.tolist(),
        "initial_unexpected_contacts": contacts,
        "jaw_contact_distance_mm": (jaw_distances * 1000).tolist(),
        "jaw_contact_normals": jaw_normals.tolist(),
        "actual_grasp_pairing": audit_grasp_pairing(sim),
        "physical_grasp_validated": False,
        "nominal_cad_removal_authorized": False,
    }


def run_case(output, package, *, case, seed, rate_mm_s):
    """Integrate only freshly confirmed positive stock and preserve all holds.

    Callers must own mujoco_lock. Neither truth labels nor generated stock
    dimensions select paths, feed, release, or the number of regrinds.
    """
    package = load_workpiece_package(package)
    sim = None
    stage = "nominal_chart"
    result = {
        "case": case,
        "scope": "photo_approximation_research_simulation",
        "physical_controller_used": False,
        "truth_used_for_control": False,
        "enterprise_acceptance_passed": False,
        "executions": [],
    }
    try:
        chart = nominal_chart(package)
        plant = process_input(package, chart)
        stage = "model_creation"
        started = time.perf_counter()
        sim = Workstation(
            output,
            seed=seed,
            case="normal" if case == "normal" else "company_station_process",
            workpiece_package=package,
            casting_profile=plant,
        )
        result["model_load_seconds"] = time.perf_counter() - started
        stage = "cad_tooling_audit"
        audit = audit_geometry(sim, chart)
        _save(sim.output / "cad_tooling_audit.json", audit)
        targets = registered_targets(chart)
        _save(sim.output / "registered_targets.json", targets)
        _save(sim.output / "nominal_chart.json", chart)
        _save(sim.output / "synthetic_process_input.json", plant)
        stage = "initial_observation"
        before, views = scan_registered_cad(
            sim, targets, seed=seed, prefix="before_"
        )
        result["initial_quality"], result["initial_views"] = before, views
        _save(sim.output / "result.json", result)
        quality, removal = before, None
        sources = copy.deepcopy(chart["paths"])
        max_regrinds = sim.cell_config["planning"]["max_reinspection_passes"]
        result["maximum_regrinds"] = max_regrinds
        for index in range(max_regrinds + 1):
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
                start_segment_id=1 + index * 10,
                rate_mm_s=rate_mm_s if index else None,
            )
            _save(sim.output / f"round_{index:02d}_selection.json", selection)
            _save(sim.output / f"round_{index:02d}_selected_paths.json", paths)
            if not paths or selection["unmapped_anchors"]:
                result["stop_reason"] = selection["reason"]
                break
            stage = f"round_{index:02d}_planning"
            state = sim.data.qpos.copy()
            commands, admitted, checked = build_plan(sim, paths)
            if not np.array_equal(state, sim.data.qpos):
                raise RuntimeError("研究工件规划改变了积分状态")
            _save(sim.output / f"round_{index:02d}_preflight.json", checked)
            _save(sim.output / f"round_{index:02d}_commands.json", commands)
            _save(
                sim.output / f"round_{index:02d}_admitted_paths.json", admitted
            )
            if (
                not admitted
                or not checked["all_paths_passed"]
                or checked["contact_count"]
            ):
                result["stop_reason"] = "motion_preflight_blocked"
                result["blocked_preflight"] = checked
                break
            stage = f"round_{index:02d}_integration"
            if removal is None:
                removal = RecordedRemoval(sim, rate_mm_s)
            sweep = []

            def record_sweep(segment_id, phase, pose, duration_s):
                sweep.append(
                    (
                        float(sim.data.time),
                        segment_id,
                        phase,
                        pose.copy(),
                        duration_s,
                    )
                )

            feedback, removal = execute(
                sim,
                commands,
                "removal",
                lambda state: None,
                realtime_factor=0,
                removal=removal,
                prefix=f"round_{index:02d}_",
                record_sweep=record_sweep,
            )
            sweep_path = sim.output / f"round_{index:02d}_record_sweep.npz"
            np.savez_compressed(
                sweep_path,
                simulation_time_s=np.array([row[0] for row in sweep]),
                segment_id=np.array([row[1] for row in sweep], dtype=np.int32),
                phase=np.array([row[2] for row in sweep]),
                T_world_workpiece=np.array([row[3] for row in sweep]).reshape(
                    -1, 4, 4
                ),
                duration_s=np.array([row[4] for row in sweep]),
                coordinate_frame=package.coordinate_frame,
                actual_integrated_poses=True,
            )
            execution = {
                "round_index": index,
                "path_count": len(admitted),
                "preflight": checked,
                "execution": feedback,
                "record_sweep": _reference(sweep_path),
                "record_sweep_samples": len(sweep),
            }
            result["executions"].append(execution)
            _save(sim.output / "engagements.json", removal.engagements)
            execution["motion_verification"] = check_station_motion(
                sim, feedback
            )
            if not execution["motion_verification"]["passed"]:
                result["stop_reason"] = "integrated_motion_gate_failed"
                break
            stage = f"round_{index:02d}_independent_reinspection"
            quality, views = scan_registered_cad(
                sim,
                targets,
                seed=seed + (index + 1) * 100003,
                prefix=f"after_{index:02d}_",
            )
            execution.update(
                reinspection=quality,
                reinspection_views=views,
                observed_change=observed_change(before, quality),
            )
            print(
                json.dumps(
                    {
                        "workpiece_id": package.workpiece_id,
                        "case": case,
                        "round": index,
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
        result.update(
            final_quality=quality,
            simulation_steps=sum(
                row["execution"]["simulation_steps"]
                for row in result["executions"]
            ),
            robot_grinding_motion_executed=bool(result["executions"]),
            observational_release=quality["observational_release"],
            same_registered_points=True,
            nominal_cad_modified=False,
            geometry_audit=audit,
            removal=removal.summary() if removal else None,
        )
        result["normal_control_passed"] = (
            (not result["executions"] and quality["observational_release"])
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
            and result["executions"][-1]
            .get("observed_change", {})
            .get("largest_confirmed_removed_lower_mm", 0)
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
    lines = [
        "# 公司照片近似工件整站仿真",
        "",
        f"本次研究包 {summary['package']['workpiece_id']} 对应照片近似 {summary['sample_id']}，不是企业料号。CAD、质量、夹持、相机和材料去除率均未实测。",
        "",
        f"软件声明加载 {summary['declaration_load_seconds']:.6f} s；独立工装与源场景生成 {summary['package_preparation_seconds']:.6f} s。模型创建与碰撞网格准备时间另见各工况。此时间不代表现场换型。",
        "",
        "| 工况 | 积分磨削轮数 | 积分步数 | 观测放行 | 结束原因 |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for case, result in summary["cases"].items():
        lines.append(
            f"| {case} | {len(result['executions'])} | {result['simulation_steps']} | {result['observational_release']} | {result['stop_reason']} |"
        )
    lines += [
        "",
        "正常 CAD 的唇缘、凸耳、孔和薄边完整保留。只更新另外添加的模拟余料网格。控制仅取新 RGB-D 的同点双边区间，采用当前 ±0.30 mm 观测门限、1.0 mm 跟踪 P95 门限，最多两次回磨。每轮使用同一组三个加工点及两个正常对照点的六视角新采样。",
        "",
        f"模拟法向去除率 {summary['rate_mm_s']} mm/s。研究包使用独立侧夹叉架和开放托座，所有碰撞片保留真实几何配对；理想刚性夹持与近似惯量不构成实机验证。",
        "",
        "首磨与回磨的积分回执、碰撞、逐轮规划、同点复检、原始 RGB-D、随机种子和来源摘要见本目录 JSON/NPZ。照片未确认薄片及企业实际保留/去除边界不参与自动磨削。",
        "",
        "复现时改用新的输出子目录：",
        "",
        "```bash",
        shlex.join(summary["command"]),
        "```",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run(
    output,
    *,
    sample_id="s01",
    case="both",
    seed=20261202,
    rate_mm_s=0.009,
    sample_directory=SAMPLE_DIRECTORY,
    package_path=None,
):
    """Persist isolated geometry switching and integrated normal/process cases."""
    output = Path(output).resolve()
    if output == STATION_ROOT or not output.is_relative_to(
        STATION_ROOT.resolve()
    ):
        raise ValueError("整站研究运行须使用本轮 station 下的新子目录")
    if (
        case not in {"normal", "process", "both"}
        or sample_id not in RESEARCH_IDS
    ):
        raise ValueError("未登记的研究工件或工况")
    if not np.isfinite(rate_mm_s) or rate_mm_s <= 0:
        raise ValueError("模拟去除率须为正有限 mm/s")
    for name, expected in CPU_ENVIRONMENT.items():
        if os.environ.get(name) != expected:
            raise RuntimeError(f"Expected {name}={expected}")
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    package = (
        prepare_package(
            sample_id, output / "package", sample_directory=sample_directory
        )
        if package_path is None
        else load_workpiece_package(
            RESEARCH_IDS[sample_id], package_path=package_path
        )
    )
    preparation_seconds = time.perf_counter() - started
    if (
        package.declaration.get("research_mapping", {}).get("sample_id")
        != sample_id
    ):
        raise ValueError("研究包与显式照片样件选择不符")
    started = time.perf_counter()
    load_workpiece_package(package.workpiece_id, package_path=package.path)
    declaration_seconds = time.perf_counter() - started
    command = [
        "env",
        *(f"{key}={value}" for key, value in CPU_ENVIRONMENT.items()),
        str(ROOT / ".venv/bin/python"),
        "-m",
        "daiyi_grinding.company_station",
        "--output",
        str(output),
        "--workpiece",
        sample_id,
        "--case",
        case,
        "--seed",
        str(seed),
        "--rate-mm-s",
        str(rate_mm_s),
        "--sample-directory",
        str(sample_directory),
    ]
    if package_path is not None:
        command += ["--package-path", str(package_path)]
    summary = {
        "sample_id": sample_id,
        "package": package.summary(),
        "package_preparation_seconds": preparation_seconds,
        "declaration_load_seconds": declaration_seconds,
        "rate_mm_s": rate_mm_s,
        "command": command,
        "environment": CPU_ENVIRONMENT,
        "lock_path": str(LOCK_PATH),
        "lock_owner": "this runner; no outer flock",
        "cases": {},
        "source_hashes": source_hashes(package),
        "station_sources": [
            _reference(Path(__file__)),
            _reference(ROOT / "src/daiyi_grinding/company_station_packages.py"),
            _reference(ROOT / "src/daiyi_grinding/company_station_process.py"),
            _reference(ROOT / "src/daiyi_grinding/workstation_receipts.py"),
        ],
        "enterprise_acceptance_passed": False,
    }
    _save(output / "inputs.json", summary)
    with mujoco_lock():
        for name in ("normal", "process") if case == "both" else (case,):
            summary["cases"][name] = run_case(
                output / name,
                package,
                case=name,
                seed=seed,
                rate_mm_s=rate_mm_s,
            )
            _save(output / "summary.json", summary)
    summary["simulation_validation_passed"] = all(
        row["simulation_validation_passed"] for row in summary["cases"].values()
    )
    _save(output / "summary.json", summary)
    _report(output, summary)
    return summary


def main(argv=None):
    """Choose a research geometry and plant case without production changes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--workpiece", choices=tuple(RESEARCH_IDS), default="s01"
    )
    parser.add_argument(
        "--case", choices=("normal", "process", "both"), default="both"
    )
    parser.add_argument(
        "--sample-directory", type=Path, default=SAMPLE_DIRECTORY
    )
    parser.add_argument("--package-path", type=Path)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--rate-mm-s", type=float, default=0.009)
    args = parser.parse_args(argv)
    summary = run(
        args.output,
        sample_id=args.workpiece,
        case=args.case,
        seed=args.seed,
        rate_mm_s=args.rate_mm_s,
        sample_directory=args.sample_directory,
        package_path=args.package_path,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "simulation_validation_passed": summary[
                    "simulation_validation_passed"
                ],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
