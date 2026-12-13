"""Run the side-camera ESTUN simulation with a fixture-held workpiece."""

import argparse
import hashlib
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import project
from .perception import unproject
from .taught_scan.capture import simulation_lock, write_json
from .turntable_model import HeadRemoval, TurntableStation
from .workstation_defects import WORKSTATION_CASES
from .workstation_inspection import CELL_DETECTOR_CONFIG, Inspection
from .workstation_model import CELL_CONFIG, source_hashes
from .workstation_motion import bind_commands, execute, preflight, transform
from .workstation_planning import Commands, _path_rejection
from .workstation_quality import register_scan_paths
from .workstation_run import positive_removal_rate

LIMITS = CELL_CONFIG["planning"]
RUN_ROOT = project.RUNS / "enterprise_offline_20261123"
CLEARANCE_MM = 7.0


def interrupted_seams(detections):
    """Recognize aligned, separated ridge fragments without filling the gaps."""
    fragments = {}
    result = list(detections)
    for index, item in enumerate(detections):
        if (
            item.kind != "burr"
            or item.width_mm > CELL_DETECTOR_CONFIG.seam_max_width_mm
            or item.length_mm
            < CELL_DETECTOR_CONFIG.seam_min_aspect * item.width_mm
        ):
            continue
        center = item.xyz.mean(axis=0)
        _, _, axes = np.linalg.svd(item.xyz - center, full_matrices=False)
        fragments[index] = center, axes[0]
    for first, second in combinations(fragments, 2):
        start, tangent = fragments[first]
        end, other = fragments[second]
        span = np.linalg.norm(end - start)
        half_lengths = (
            detections[first].length_mm + detections[second].length_mm
        ) / 2
        if not 0 < span * 1000 - half_lengths <= 10:
            continue
        direction = (end - start) / span
        if (
            span * 1000 + half_lengths < CELL_DETECTOR_CONFIG.seam_min_length_mm
            or min(abs(direction @ tangent), abs(direction @ other)) < 0.94
        ):
            continue
        for index in (first, second):
            result[index] = replace(
                detections[index],
                kind="seam",
                reason="separate aligned fragments of an interrupted ridge",
            )
    return result


class SideInspection(Inspection):
    """Classify oblique views by normal height and retain averaged depths."""

    normal_height = True
    save_depth_frames = False
    anchor_limit = None
    seam_height_quantile = 0.95
    classify_components = staticmethod(interrupted_seams)

    def _merge(self, detection, paths, observation, view_index):
        for path in paths:
            path["root_source"] = self.reference_source
            path["clearance_mm"] = CLEARANCE_MM
        super()._merge(detection, paths, observation, view_index)

    def capture(self, index):
        observation = super().capture(index)
        if self.reinspection is not None:
            isolated = sparse_excess(observation)
            if isolated:
                self.geometric_review.append(
                    {"view": index, "isolated_positive_pixels": isolated}
                )
        return observation


class PlaneInspection(SideInspection):
    """Infer a level flange from depth alone inside a fixed fixture volume."""

    reference_source = "dominant observed horizontal plane, no CAD depth"

    def reference_view(self, depth, intrinsics, camera):
        return measured_plane(depth, intrinsics, camera)


def measured_plane(depth, intrinsics, camera):
    """Keep bounded deviations surrounded by observed coplanar support."""
    points = unproject(depth, intrinsics, camera)
    height = points[..., 2]
    inside = (
        (np.abs(points[..., 0]) < 0.27)
        & (np.abs(points[..., 1]) < 0.23)
        & (height > 0.15)
        & (height < 0.41)
    )
    bins, counts = np.unique(np.round(height[inside], 4), return_counts=True)
    if not len(counts) or counts.max() < 1000:
        raise ValueError("可见水平面支持不足，拒绝推断未知件轨迹")
    plane = bins[counts.argmax()]
    support = inside & (np.abs(height - plane) < 0.00015)
    plane = np.median(height[support])
    filled = ndimage.binary_fill_holes(
        ndimage.binary_closing(support, iterations=1)
    )
    rays = (
        unproject(np.ones_like(depth), intrinsics, camera)[..., 2]
        - camera[2, 3]
    )
    reference = np.full_like(depth, np.nan, dtype=float)
    np.divide(plane - camera[2, 3], rays, out=reference, where=rays < -0.01)
    return reference, filled & inside & (np.abs(height - plane) < 0.015)


def covered_fragments(paths, radius):
    """Find short, differently classified views already inside a seam sweep."""
    seams = [path["nominal_xyz"] for path in paths if path["kind"] == "seam"]
    if not seams:
        return set()
    tree = cKDTree(np.vstack(seams))
    burrs = {}
    for path in paths:
        if path["kind"] == "burr":
            burrs.setdefault(path["detection_id"], []).extend(
                path["nominal_xyz"]
            )
    return {
        identity
        for identity, points in burrs.items()
        if tree.query(points)[0].max() < radius
    }


def sparse_excess(observation):
    """Check repeated, above-tolerance pixels below the component size gate."""
    selected = (
        observation["surface"]
        & ~observation["mask"]
        & (observation["depth_sample_counts"] >= 2)
    )
    displacement = (
        observation["xyz"][selected] - observation["reference_xyz"][selected]
    )
    height = np.einsum(
        "ij,ij->i", displacement, observation["normals"][selected]
    )
    return int(
        np.count_nonzero(
            height * 1000 - 2 * observation["noise_sigma_mm"]
            > LIMITS["target_remaining_height_mm"]
        )
    )


def local_normals(path, target):
    """Estimate tip axes from nearby observed reference pixels on the same face."""
    points = np.asarray(path["nominal_xyz"])
    normals = np.asarray(target["normals"])
    same_face = normals @ path["normal"] > 0.9
    if not same_face.any():
        raise ValueError("无同面法向支持")
    tree = cKDTree(np.asarray(target["points"])[same_face])
    distances, indices = tree.query(points, k=min(9, tree.n))
    if tree.n == 1:
        distances, indices = distances[:, None], indices[:, None]
    if np.any(distances[:, 0] > 0.005):
        raise ValueError("轨迹偏离登记表面")
    axes = np.median(normals[same_face][indices], axis=1)
    return axes / np.linalg.norm(axes, axis=1, keepdims=True)


def recipe(path, mode):
    """Size a simulated pass from observed stock, independent of plant wear."""
    height = path["normal_height_mm"]
    if not np.isfinite(height) or not 0 < height <= 5:
        raise ValueError("观测高度不在自动加工范围内")
    if mode == "clearance":
        return {
            "offset_mm": CLEARANCE_MM,
            "feed_mm_s": 24.0,
            "spindle_rad_s": 0.0,
        }
    speed = 210.0 if height > 1 else 150.0
    capacity = path["tool_diameter_mm"] / 2 * 2.0 * speed / 180
    feed = min(path["recipe"]["feed_mm_s"], capacity / height)
    if path.get("followup"):
        feed = min(feed, 0.5 * path["recipe"]["feed_mm_s"])
    return {
        "offset_mm": LIMITS["material_allowance_mm"],
        "feed_mm_s": feed,
        "spindle_rad_s": speed,
    }


def table_groups(paths):
    """Index outer walls toward the robot and keep the top at zero yaw."""
    groups = {}
    for path in paths:
        normal = np.asarray(path["normal"])
        angle = 0
        if normal[2] < 0.8:
            yaw = np.rad2deg(np.arctan2(normal[1], normal[0])) + 180
            angle = int(round((135 - yaw) / 30) * 30) % 360
        groups.setdefault(angle, []).append(path)
    return sorted(groups.items())


def append_trace(builder, path, parameters, roll):
    """Build checked transfers and normal approaches around one observed line."""
    sim = builder.sim
    fixture = sim.body_transform(sim.workpiece)
    normals = path["tip_normals"]
    base_rotation = (
        np.diag([1, -1, -1])
        @ Rotation.from_euler("z", roll, degrees=True).as_matrix()
    )
    offset = parameters["offset_mm"] / 1000
    points = np.asarray(path["nominal_xyz"]) + offset * normals
    approach = points[0] + normals[0] * 0.06
    retract = points[-1] + normals[-1] * 0.06

    def move(point, phase, speed=0.12, index=0):
        outward = fixture[:3, :3] @ normals[index]
        rotation = (
            Rotation.align_vectors([-outward], [[0, 0, -1]])[0].as_matrix()
            @ base_rotation
        )
        position = fixture[:3, :3] @ point + fixture[:3, 3]
        before = len(builder.items)
        builder.end_effector_leg(
            transform(rotation, position),
            phase,
            speed,
            point=point,
            detection_id=path["detection_id"],
            segment_id=path["segment_id"],
        )
        if phase == "trace":
            count = len(builder.items) - before
            for step, command in enumerate(builder.items[before:], 1):
                start = points[index - 1]
                command["point"] = start + (point - start) * step / count

    first = len(builder.items)
    if normals[0, 2] < 0.8:
        outside = approach.copy()
        outside[:2] += normals[0, :2] * 0.13
        above = outside.copy()
        above[2] = 0.57
        move(above, "transfer")
        move(outside, "transfer")
    move(approach, "transfer")
    move(points[0], "approach", 0.035)
    for index, point in enumerate(points[1:], 1):
        move(point, "trace", parameters["feed_mm_s"] / 1000, index)
    move(retract, "retract", 0.04, -1)
    if normals[-1, 2] < 0.8:
        outside = retract.copy()
        outside[:2] += normals[-1, :2] * 0.13
        move(outside, "transfer", index=-1)
        above = outside.copy()
        above[2] = 0.57
        move(above, "transfer", index=-1)
    for command in builder.items[first:]:
        if command["phase"] in {"approach", "trace"}:
            command["spindle_rad_s"] = parameters["spindle_rad_s"]


def plan_group(sim, paths, mode):
    """Try bounded spindle rolls and check the actual continuous return route."""
    builder = Commands(sim)
    rows = []
    for path in paths:
        reason, length = _path_rejection(path, sim.workpiece_package, sim.tool)
        row = {
            "segment_id": path["segment_id"],
            "length_mm": length,
            "detection_id": path["detection_id"],
            "admitted": False,
        }
        rows.append(row)
        if reason:
            row["reason"] = reason
            continue
        if "tip_normals" not in path:
            row["reason"] = path.get("normal_rejection", "缺少局部法向支持")
            continue
        try:
            parameters = recipe(path, mode)
        except ValueError as error:
            row["reason"] = str(error)
            continue
        row["recipe"] = parameters
        saved = builder.saved()
        failures = []
        for roll in (0, 90, -90, 180):
            try:
                append_trace(builder, path, parameters, roll)
            except ValueError as error:
                builder.restore(saved)
                failures.append(str(error))
            else:
                row.update(admitted=True, roll_deg=roll)
                break
        if failures:
            row["rejections"] = failures
    if not builder.items or not all(row["admitted"] for row in rows):
        return [], {"passed": False, "rows": rows}
    try:
        builder.end_effector_leg(sim.initial_pose(), "home")
    except ValueError as error:
        return [], {"passed": False, "rows": rows, "reason": str(error)}
    commands = bind_commands(sim, builder.items)
    return commands, {**preflight(sim, commands), "rows": rows}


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
    result.update(executed=True, execution=feedback)
    limit = LIMITS["tracking_p95_limit_mm"]
    result["motion_passed"] = (
        not feedback["unexpected_contact_count"]
        and not feedback["interrupted"]
        and all(
            feedback[key] is not None and feedback[key] < limit
            for key in ("tracking_trace_p95_mm", "surface_tracking_p95_mm")
        )
        and bool(sim.data.eq_active[sim.fixture_weld])
        and (mode != "clearance" or feedback["tool_contact_steps"] == 0)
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
        for path in paths:
            path["followup"] = index > 0
            try:
                path["tip_normals"] = local_normals(
                    path, by_id[path["detection_id"]]
                )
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
        and initial["view_count"] == 6
        and bool(coverage)
        and all(row["covered"] == row["above_limit"] for row in coverage),
        "goal_complete": released
        and detected_all
        and stock["remaining_peak_mm"] <= LIMITS["target_remaining_height_mm"],
    }


def parser():
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument(
        "--workpiece-id", choices=("097", "021"), default="097"
    )
    arguments.add_argument("--case", choices=WORKSTATION_CASES, default="mixed")
    arguments.add_argument("--seed", type=int, default=7007)
    arguments.add_argument(
        "--mode", choices=("clearance", "removal"), default="clearance"
    )
    arguments.add_argument(
        "--views", choices=("single", "multi"), default="multi"
    )
    arguments.add_argument(
        "--detector", choices=("cad", "plane"), default="cad"
    )
    arguments.add_argument(
        "--max-passes", type=int, choices=(1, 2, 3), default=3
    )
    arguments.add_argument(
        "--removal-rate-mm-s", type=positive_removal_rate, default=2.0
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
    output = args.output.resolve()
    if RUN_ROOT.resolve() not in output.parents:
        raise ValueError(f"新实验须在 {RUN_ROOT} 下")
    output.mkdir(parents=True)
    write_json(output / "config.json", vars(args))
    with simulation_lock(wait=True):
        sim = TurntableStation(
            output,
            args.seed,
            args.case,
            workpiece_id=args.workpiece_id,
            camera_setup="low_side_simulation",
        )
        try:
            hashes = source_hashes(args.workpiece_id)
            for name in ("turntable.py", "turntable_model.py"):
                hashes[name] = hashlib.sha256(
                    (project.SOURCE / name).read_bytes()
                ).hexdigest()
            write_json(output / "source_hashes.json", hashes)
            result = cycle(
                sim,
                args.mode,
                args.max_passes,
                args.removal_rate_mm_s,
                [0] if args.views == "single" else None,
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
