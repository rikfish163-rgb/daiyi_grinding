"""Run the side-camera ESTUN simulation with a fixture-held workpiece."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from . import project
from .file_io import sha256_file, write_json
from .fixed_station import CLEARANCE_MM, SOURCE_FILES
from .fixed_station.inspection import (
    PlaneInspection,
    SideInspection,
    covered_fragments,
)
from .fixed_station.model import HeadRemoval, TurntableStation
from .fixed_station.planning import (
    head_lift_mm,
    local_normals,
    plan_group,
    table_groups,
)
from .fixed_station.precision import refine_normals
from .workstation_jobs import station_parser
from .workstation_model import CELL_CONFIG, CELL_PACKAGE, source_hashes
from .workstation_motion import execute
from .workstation_quality import register_scan_paths
from .workstation_receipts import check_station_motion
from .workstation_runtime import RUN_ROOT, simulation_lock

LIMITS = CELL_CONFIG["planning"]


def execute_group(sim, paths, mode, removal, prefix):
    """Execute only a checked group at the current encoder position."""
    commands, checks = plan_group(sim, paths, mode)
    write_json(sim.output / f"{prefix}preflight.json", checks)
    write_json(sim.output / f"{prefix}commands.json", commands)
    result = {"preflight": checks, "motion_passed": False, "executed": False}
    if not checks["passed"]:
        return result
    captured = False

    def publish(state):
        nonlocal captured
        if not captured and state["phase"] == "trace":
            for camera in ("cell_overview", "process_closeup"):
                Image.fromarray(sim.render(camera=camera)).save(
                    sim.output / f"{prefix}{camera}.png"
                )
            captured = True

    feedback, _ = execute(
        sim,
        commands,
        mode,
        publish,
        realtime_factor=0,
        removal=removal,
        prefix=prefix,
    )
    receipt = check_station_motion(sim, feedback, mode=mode)
    result.update(
        executed=True,
        execution=feedback,
        motion_passed=receipt["passed"],
        motion_receipt=receipt,
    )
    return result


def inspection_hold(detections, paths, metrics):
    """Reject unsupported candidates and ambiguous signed observations."""
    if any(row["kind"] in {"review", "preserve"} for row in detections):
        return "review_required"
    if metrics["review_path_guard"]["blocked_paths_count"]:
        return "protected_footprint"
    covered = {path["detection_id"] for path in paths if "regrind" not in path}
    if any(
        row["machining_required"] and row["id"] not in covered
        for row in detections
    ):
        return "missing_supported_trace"
    quality = metrics.get("region_reinspection")
    if quality:
        if not quality["automatic_regrind_allowed"] or quality["overgrind"]:
            return "unsafe_reinspection"
        if quality["uncertain"] or any(
            row["observed_anchors"] != row["anchors"]
            for row in quality["regions"]
        ):
            return "incomplete_reinspection"
        if quality["local_regrind"]["unmapped_anchors"]:
            return "unmapped_positive_excess"
    return None


def grade_clearance(removal, samples):
    """Grade measured tip coverage after the cycle, using withheld geometry."""
    if not samples:
        return []
    tree = cKDTree(np.vstack(samples))
    rows = []
    for part in removal.parts:
        normals = part["normals"]
        height = np.einsum("ij,ij->i", part["initial"] - part["base"], normals)
        active = height * 1000 > LIMITS["target_remaining_height_mm"]
        expected = part["base"][active] + normals[active] * CLEARANCE_MM / 1000
        if not len(expected):
            continue
        distances = tree.query(expected)[0]
        rows.append(
            {
                "geom": part["name"],
                "kind": part["kind"],
                "above_limit": len(expected),
                "covered": int(
                    np.count_nonzero(
                        distances <= removal.sim.tool.footprint_radius
                    )
                ),
                "max_distance_mm": float(distances.max() * 1000),
            }
        )
    return rows


def cycle(sim, mode, max_passes, rate, angles, *, detector="cad"):
    """Rescan the same fixture after every removal pass and replan from RGB-D."""
    if detector == "plane" and mode != "clearance":
        raise ValueError("无数模模式只允许观测与空走")
    inspection_type = PlaneInspection if detector == "plane" else SideInspection
    if angles is None:
        angles = CELL_CONFIG["turntable"]["angles_deg"]
    complete_scan = set(CELL_CONFIG["turntable"]["angles_deg"]).issubset(angles)
    removal = HeadRemoval(sim, rate_mm_s=rate)
    passes = []
    samples = []
    scans = []
    targets = None
    permitted = []
    revision = 0
    released = False
    while True:
        index = len(passes)
        inspection = inspection_type(
            sim,
            sim.seed,
            revision=revision,
            prefix=f"scan_{index:02d}_",
            targets=targets,
            permitted_paths=permitted,
        )
        detections, paths, metrics = inspection.scan(angles)
        revision = inspection.revision
        scans.append(
            {"detections": detections, "metrics": metrics, "paths": len(paths)}
        )
        reason = inspection_hold(detections, paths, metrics)
        if reason:
            break
        if detector == "plane":
            duplicates = covered_fragments(paths, sim.tool.footprint_radius)
            scans[-1]["overlapping_burr_ids_on_seam"] = sorted(duplicates)
            paths = [
                path for path in paths if path["detection_id"] not in duplicates
            ]
        quality = metrics.get("region_reinspection")
        if quality and quality["observational_release"] and not paths:
            released = True
            reason = "observed_regions_verified"
            break
        if not paths:
            reason = (
                "no_actionable_detection"
                if not index
                else "reinspection_requires_review"
            )
            break
        if index >= max_passes:
            reason = "pass_budget_exhausted"
            break
        targets, paths, association = register_scan_paths(
            targets or [], inspection.registered_targets(), paths
        )
        if association["scan_ids_without_anchors"]:
            reason = "missing_anchors"
            break
        for path in paths:
            if "regrind" not in path:
                permitted.append({**path, "segment_id": len(permitted) + 1})
        write_json(sim.output / f"pass_{index:02d}_targets.json", targets)
        by_id = {target["id"]: target for target in targets}
        confirmed = {
            region["id"]: region["upper_peak_mm"]
            for region in (quality or {}).get("regions", [])
            if region.get("status_reason") == "positive_excess"
        }
        for path in paths:
            path["followup"] = index > 0
            try:
                axes = local_normals(path, by_id[path["detection_id"]])
                if getattr(sim, "precision", False):
                    axes = refine_normals(path["nominal_xyz"], axes)
                    if mode == "removal":
                        path["footprint_lift_mm"] = head_lift_mm(
                            sim,
                            path["nominal_xyz"],
                            axes,
                            by_id[path["detection_id"]],
                        )
                    if path["detection_id"] in confirmed:
                        path["confirmed_peak_upper_mm"] = confirmed[
                            path["detection_id"]
                        ]
                path["tip_normals"] = axes
            except ValueError as error:
                path["normal_rejection"] = str(error)
        write_json(sim.output / f"pass_{index:02d}_paths.json", paths)
        groups = []
        passes.append(groups)
        for angle, group in table_groups(paths):
            inspection.rotate(angle)
            prefix = f"pass_{index:02d}_angle_{angle:03d}_"
            record = execute_group(sim, group, mode, removal, prefix)
            if mode == "clearance" and record["motion_passed"]:
                samples.append(
                    np.load(sim.output / f"{prefix}trace_tcp_workpiece_m.npy")
                )
            groups.append({"angle_deg": angle, **record})
            if record["executed"] and not record["motion_passed"]:
                break
        if not all(
            group["motion_passed"]
            and all(row["admitted"] for row in group["preflight"]["rows"])
            for group in groups
        ):
            reason = "motion_or_coverage_rejected"
            break
        if mode == "clearance":
            reason = "clearance_pass_complete"
            break
    stock = removal.summary()
    initial = scans[0]["metrics"]
    matched = initial["metrics"]["matched_defect_count"]
    detected_all = matched == initial["generated_defects"] and matched > 0
    coverage = grade_clearance(removal, samples)
    return {
        "scene": "turntable",
        "robot": "ESTUN iER220-2700",
        "workpiece_id": sim.workpiece_id,
        "seed": sim.seed,
        "case": sim.case,
        "mode": mode,
        "max_passes": max_passes,
        "tool": sim.tool.summary(),
        "detector": detector,
        "precision": getattr(sim, "precision", False),
        "sensor_stress": getattr(sim, "sensor_stress", False),
        "scan_angles_deg": list(angles),
        "reference_source": inspection_type.reference_source,
        "camera": sim.camera_config,
        "real_calibration_verified": False,
        "scans": scans,
        "passes": passes,
        "stop_reason": reason,
        "truth_used_for_control": False,
        "evaluation_stock": stock,
        "motion_gate_passed": bool(passes)
        and reason != "motion_or_coverage_rejected",
        "observational_release": released,
        "enterprise_validated": False,
        "clearance_evaluation": coverage,
        "stage_one_passed": reason == "clearance_pass_complete"
        and detected_all
        and complete_scan
        and initial["view_count"] >= len(angles)
        and bool(coverage)
        and all(row["covered"] == row["above_limit"] for row in coverage),
        "goal_complete": released
        and detected_all
        and stock["remaining_peak_mm"] <= LIMITS["target_remaining_height_mm"],
    }


def parser():
    arguments = station_parser(
        __doc__, mode="clearance", max_passes=3, removal_rate=2.0
    )
    arguments.add_argument(
        "--workpiece-id", choices=("097", "021"), default="097"
    )
    arguments.add_argument(
        "--detector", choices=("cad", "plane"), default="cad"
    )
    arguments.add_argument(
        "--precision",
        action="store_true",
        help="精细轨迹、粘连缺陷分离及局部速度去除模型",
    )
    arguments.add_argument(
        "--sensor-stress",
        action="store_true",
        help="距离、入射角、边缘缺测与逐帧偏差压力测试",
    )
    arguments.add_argument(
        "--dense-scan", action="store_true", help="每 30° 扫描，保留原六个机位"
    )
    arguments.add_argument(
        "--camera-height-m",
        type=float,
        choices=(1.12, 1.16, 1.20, 1.28, 1.40),
        default=1.20,
        help="固定侧相机世界坐标高度，瞄准点不变",
    )
    arguments.add_argument("--output", type=Path, required=True)
    return arguments


def main(argv=None):
    args = parser().parse_args(argv)
    if args.seed < 0 or (
        args.workpiece_id == "021" and args.case.startswith("casting_")
    ):
        raise ValueError("种子须非负，研究合成 casting 工况仅支持 097")
    if args.detector == "plane" and args.mode != "clearance":
        raise ValueError("无数模模式只允许观测与空走")
    if args.dense_scan and args.views == "single":
        raise ValueError("单视角与加密扫描不能同时启用")
    angles = [0] if args.views == "single" else None
    if args.dense_scan:
        angles = list(range(0, 360, 30))
    output = args.output.resolve()
    if RUN_ROOT.resolve() not in output.parents:
        raise ValueError(f"新实验须在 {RUN_ROOT} 下")
    output.mkdir(parents=True)
    write_json(output / "config.json", vars(args))
    camera = {
        **CELL_CONFIG["camera"],
        "position_world_m": [
            *CELL_CONFIG["camera"]["position_world_m"][:2],
            args.camera_height_m,
        ],
    }
    cell = replace(CELL_PACKAGE, config={**CELL_CONFIG, "camera": camera})
    with simulation_lock(wait=True):
        sim = TurntableStation(
            output,
            args.seed,
            args.case,
            workpiece_id=args.workpiece_id,
            camera_setup="low_side_simulation"
            if args.camera_height_m == 1.2
            else "original",
            cell_package=cell,
        )
        try:
            sim.precision = args.precision
            sim.sensor_stress = args.sensor_stress
            hashes = source_hashes(args.workpiece_id)
            for name in SOURCE_FILES:
                hashes[name] = sha256_file(project.SOURCE / name)
            write_json(output / "source_hashes.json", hashes)
            result = cycle(
                sim,
                args.mode,
                args.max_passes,
                args.removal_rate_mm_s,
                angles,
                detector=args.detector,
            )
            write_json(output / "result.json", result)
            write_json(
                output / "replay.json",
                sim.replay_recording.document(
                    source="integrated ESTUN TCP and fixture feedback"
                ),
            )
            print(output, result["stop_reason"], flush=True)
        finally:
            sim.close()


if __name__ == "__main__":
    main()
