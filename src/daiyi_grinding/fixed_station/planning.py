"""Compute fixture angles, tool offsets and checked paths from measured stock."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..workstation_model import CELL_CONFIG
from ..workstation_motion import bind_commands, preflight, transform
from ..workstation_planning import Commands, _path_rejection
from . import CLEARANCE_MM
from .precision import collision_lift, footprint_lift

LIMITS = CELL_CONFIG["planning"]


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


def head_lift_mm(sim, points, axes, target):
    """Preserve the planned allowance above observed and rigid support."""
    allowance = LIMITS["material_allowance_mm"] / 1000
    limit = LIMITS["target_remaining_height_mm"] / 1000
    lift = footprint_lift(
        points, axes, target, sim.tool.footprint_radius, limit - allowance
    )
    fixture = sim.body_transform(sim.workpiece)
    sim.set_scratch_pose(sim.data.qpos[sim.q_index])
    return 1000 * collision_lift(
        sim.model,
        sim.scratch,
        sim.tool.geom,
        np.asarray(points) @ fixture[:3, :3].T + fixture[:3, 3],
        axes @ fixture[:3, :3].T,
        lift,
        allowance,
        limit,
    )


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
    if path.get("kind") == "burr" and "sweep_length_mm" in path:
        length = path["sweep_length_mm"]
        radius = path["tool_diameter_mm"] / 2
        if not np.isfinite(length) or length <= 0:
            raise ValueError("毛刺扫掠长度无效")
        half_chord = min(length / 2, radius)
        capacity *= min(1.0, 1.5 * (half_chord / radius) ** 2)
    feed = min(path["recipe"]["feed_mm_s"], capacity / height)
    if path.get("followup"):
        feed = min(feed, 0.5 * path["recipe"]["feed_mm_s"])
        if "confirmed_peak_upper_mm" in path:
            peak = path["confirmed_peak_upper_mm"]
            if not np.isfinite(peak) or not 0 < peak <= 5:
                raise ValueError("复检上界超出自动加工范围")
            feed *= max(0.4, min(1.0, height / peak))
    result = {
        "offset_mm": LIMITS["material_allowance_mm"],
        "feed_mm_s": feed,
        "spindle_rad_s": speed,
    }
    if "footprint_lift_mm" in path:
        result["offset_profile_mm"] = (
            result["offset_mm"] + np.asarray(path["footprint_lift_mm"])
        ).tolist()
    return result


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
    if "offset_profile_mm" in parameters:
        offset = np.asarray(parameters["offset_profile_mm"])[:, None] / 1000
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
            if getattr(sim, "precision", False):
                path = {**path, "sweep_length_mm": length}
            parameters = recipe(path, mode)
        except ValueError as error:
            row["reason"] = str(error)
            continue
        row["recipe"] = parameters
        saved = builder.saved()
        failures = []
        for roll in (0, 90, -90, 180):
            builder.blocking_contact = None
            try:
                append_trace(builder, path, parameters, roll)
            except ValueError as error:
                builder.restore(saved)
                failures.append(str(error))
                if builder.blocking_contact is not None:
                    row.setdefault("blocking_contacts", []).append(
                        {"roll_deg": roll, **builder.blocking_contact}
                    )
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
