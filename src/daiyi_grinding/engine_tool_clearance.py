"""EC06/ED01A local proxy geometry and bounded clearance experiments."""

from dataclasses import replace
from math import ceil, hypot, pi

import numpy as np

from .tool_clearance import (
    EC06_PRECONTACT_MM,
    MOTION_GAP_MM,
    SURFACE_STEP_MM,
    ClearanceScene,
    Pose,
    Solid,
)

FLASH_HEIGHT_MM = 4.0
FLASH_INSET_MM = 0.8
PROFILE_LENGTH_MM = 20.0
PROCESS_RUNOUT_MM = 30.0
PROXY_DETOUR_MM = (10, 30, 45, 60)
PATCH_CENTRES_MM = (-54, -18, 18, 54)
BODY = Solid.box("casting_surface", (-170, 0, -90), (160, 150, 0))


def flash(name, u_mm, thickness_mm):
    """Put the intact stock envelope 0.8 mm inside the local edge."""
    half_length = PROFILE_LENGTH_MM / 2
    return Solid.box(
        name,
        (u_mm - half_length, FLASH_INSET_MM, 0),
        (u_mm + half_length, FLASH_INSET_MM + thickness_mm, FLASH_HEIGHT_MM),
    )


def rotary_tool(diameter_mm, thickness_mm):
    """The cutter cylinder and assumed mounting envelope, along local +u."""
    radius = diameter_mm / 2
    half = thickness_mm / 2
    hub = min(18.0, 0.45 * radius)
    motor = min(24.0, 0.80 * radius)
    return (
        Solid.cylinder("disc", (0, 0, 0), radius, thickness_mm),
        Solid.cylinder("locknut", (half + 2, 0, 0), hub, 4),
        Solid.cylinder("flange", (-half - 4, 0, 0), hub, 8),
        Solid.cylinder("arbor", (-half - 24, 0, 0), 9, 32),
        Solid.cylinder("motor", (-half - 72, 0, 0), motor, 64),
        Solid.box(
            "guard",
            (-half - 6, -0.625 * radius, radius - 4),
            (half + 6, 0.625 * radius, radius + 6),
        ),
    )


def lifted_transfer(start, end, offset_mm):
    """Translate off the nominal route, transfer, then approach the endpoint."""
    offset = np.asarray(offset_mm)
    return (
        start,
        replace(start, xyz_mm=tuple(np.asarray(start.xyz_mm) + offset)),
        replace(end, xyz_mm=tuple(np.asarray(end.xyz_mm) + offset)),
        end,
    )


def repair_transfer(scene, start, end, outward):
    """Take the shortest tested transfer whose complete sweep passes 8 mm.

    If neither the direct path nor a detour passes, return no selected path.
    An under-gate fixed endpoint rules out every candidate immediately.
    """
    audit = scene.audit((start, end), keep_samples=True)
    direct = (start, end)
    if audit["gate_passed"]:
        return direct, audit, direct, []
    if audit["samples"][0]["under_gate"] or audit["samples"][-1]["under_gate"]:
        return direct, audit, None, []

    offsets = [(0, 0, outward * value) for value in PROXY_DETOUR_MM] + [
        (-60, 0, 0),
        (60, 0, 0),
        (-110, 0, 0),
        (110, 0, 0),
    ]
    attempts = []
    for offset in sorted(offsets, key=np.linalg.norm):
        poses = lifted_transfer(start, end, offset)
        candidate = scene.audit(poses)
        attempts.append(
            {
                "offset_mm": offset,
                "length_mm": candidate["translation_length_mm"],
                "sample_minimum_mm": candidate["minimum_signed_gap_mm"],
                "collision_samples": candidate["collision_samples"],
                "under_gate_samples": candidate["under_gate_samples"],
                "intervals_without_gate_proof": candidate[
                    "intervals_without_gate_proof"
                ],
                "gate_passed": candidate["gate_passed"],
            }
        )
        if candidate["gate_passed"]:
            return direct, audit, poses, attempts
    return direct, audit, None, attempts


def _tool_worksteps(route):
    if route == "A2":
        # The six A2 cutter sizes are missing from the EC06 report. D50 is
        # the available EC06 local-cutting size and is an explicit assumption.
        return [(f"proxy_{i:02}", 50, 3) for i in range(1, 7)]
    return [
        ("ROB1_06", 400, 40),
        ("ROB1_08", 400, 18),
        ("ROB1_10", 50, 3),
        ("ROB1_12", 50, 3),
        ("proxy_05", 50, 3),
        ("proxy_06", 50, 3),
    ]


def ec06_worksteps():
    """Create six workstep cases per route and four distinct strokes per case."""
    for route in ("A2", "A1"):
        for index, (step_id, diameter, thickness) in enumerate(
            _tool_worksteps(route)
        ):
            radius = diameter / 2
            ready_z = radius + EC06_PRECONTACT_MM + PROCESS_RUNOUT_MM
            z = index * 2
            stock = (
                BODY,
                *(
                    flash(f"flash_{i + 1}", u, (1, 2)[i % 2])
                    for i, u in enumerate(PATCH_CENTRES_MM)
                ),
            )
            tool = rotary_tool(diameter, thickness)
            if route == "A2":
                obstacle = Solid.box(
                    "fixture_post",
                    (-109, -83, ready_z - 20),
                    (-69, -59, ready_z + z + 14),
                )
                scene = ClearanceScene(tool, (*stock, obstacle))
                precontact_pairs = [(m.name, BODY.name) for m in tool]
                direction, park_v = 1, -140
            else:
                gripper = Solid.box("gripper", (-45, 147, -67), (45, 188, -27))
                obstacle = Solid.box(
                    "transfer_rail",
                    (-6, 207, -ready_z - z - 26),
                    (32, 226, -ready_z - 8),
                )
                scene = ClearanceScene((*stock, gripper), (*tool, obstacle))
                precontact_pairs = [(BODY.name, f.name) for f in tool]
                # The cutter is fixed. Invert the same relative cutter pose
                # to move the part and its gripper in the tool-station frame.
                direction, park_v = -1, -260
            strokes = []
            for i, u in enumerate(PATCH_CENTRES_MM):
                near_u, far_u = (
                    u - PROFILE_LENGTH_MM / 2,
                    u + PROFILE_LENGTH_MM / 2,
                )
                v = FLASH_INSET_MM + (1, 2)[i % 2] / 2
                trace_z = ready_z - PROCESS_RUNOUT_MM
                park, near, trace_a, trace_b, far = [
                    Pose((x * direction, y * direction, w * direction))
                    for x, y, w in (
                        (near_u, park_v, ready_z),
                        (near_u, v, ready_z),
                        (near_u, v, trace_z),
                        (far_u, v, trace_z),
                        (far_u, v, ready_z),
                    )
                ]
                strokes.append(
                    {
                        "region": i + 1,
                        "entry": (park, near),
                        "process": (near, trace_a, trace_b, far),
                        "exit": (far, park),
                    }
                )
            yield {
                "route": route,
                "step": step_id,
                "scene": scene,
                "disc_diameter_mm": diameter,
                "disc_thickness_mm": thickness,
                "outward": direction,
                "precontact_pairs": precontact_pairs,
                "strokes": strokes,
            }


def ec06_rack(loaded, *, replan_rack=False):
    """Keep the docking seat fixed while optionally moving the two waypoints."""
    wrist = Solid.box("adapter", (-18, -19, -8), (18, 19, 32))
    gripper = Solid.box("detachable_gripper", (-24, -34, -45), (24, 34, -8))
    # The loaded gripper is 7 mm from the beam at both original waypoints.
    # Move each waypoint 2 mm away from the beam; the transfer still needs
    # a separate lift over it and a full swept clearance check in each direction.
    offset = 2 if replan_rack else 0
    route = (
        Pose((0, -260 - offset, 66), (0, 0, pi / 2)),
        Pose((0, -180 + offset, 66), (0, 0, pi / 2)),
        Pose((0, 0, 66), (0, 0, pi / 2)),
    )
    fixed = (
        Solid.box("rack_port_side", (47, -30, 13), (66, 10, 89)),
        Solid.box("rack_cross_member", (-18, -229, 22), (18, -211, 50)),
    )
    return ClearanceScene(
        (wrist, gripper) if loaded else (wrist,), fixed
    ), route


def ec06_indexing():
    """Turn the proxy about its centre while the tool stays parked."""
    pivot = np.array([0, 75, 0])
    stock = (BODY, flash("flash", 0, 2))
    moving = tuple(
        replace(s, centre_mm=tuple(np.asarray(s.centre_mm) - pivot))
        for s in stock
    )
    parked = np.array([-390, -50, 100])
    fixed = tuple(
        replace(s, centre_mm=tuple(np.asarray(s.centre_mm) + parked))
        for s in rotary_tool(50, 3)
    ) + (Solid.box("table_side_post", (-25, -145, -95), (25, -132, 20)),)
    # +y is the assumed direction toward the robot in this proxy station.
    poses = tuple(Pose((0, 100, 0), (0, 0, i * pi / 3)) for i in range(6))
    return ClearanceScene(moving, fixed), poses


def ed01a_scene(*, ribs):
    """Add intact 2.6 mm stock and optional nearby casting ribs to both routes."""
    obstacle_ribs = (
        Solid.box("near_rib", (-2, 25, 0), (2, 42, 21)),
        Solid.box("side_boss", (-68, 27, 0), (-54, 47, 25)),
    )
    fixed = (BODY, flash("flash", 0, 2.6)) + (obstacle_ribs if ribs else ())
    return ClearanceScene(rotary_tool(80, 3), fixed)


def ed01a_endpoints(nominal_gap_mm, half_span_mm=14):
    v = FLASH_INSET_MM + 2.6 / 2
    return (
        Pose((-half_span_mm, v, 40 + nominal_gap_mm)),
        Pose((half_span_mm, v, 40 + nominal_gap_mm)),
    )


def initial_spiral(start, end):
    """One-turn CN122723512A initial curve with identical endpoint poses.

    The public rule a=(R-r)+clearance gives a=48 mm for a sharp D80 rim.
    A shared +u ray binds both endpoints. The outward pitch is determined by
    their +u separation, and axial rise is zero at the shared nominal gap.
    """
    u0, v, w = start.xyz_mm
    u1, v1, w1 = end.xyz_mm
    if u1 <= u0 or (v, w, start.rotvec_rad) != (v1, w1, end.rotvec_rad):
        raise ValueError("Spiral endpoints must lie on the same +u ray")
    a = 40 + MOTION_GAP_MM
    b = (u1 - u0) / (2 * pi)
    intervals = ceil(2 * pi * hypot(a + u1 - u0, b) / SURFACE_STEP_MM)
    theta = np.linspace(0, 2 * pi, intervals + 1)[1:-1]
    radius = a + b * theta
    coordinates = np.c_[
        u0 - a + radius * np.cos(theta),
        v + radius * np.sin(theta),
        np.full(len(theta), w),
    ]
    poses = (
        start,
        *(Pose(tuple(p), start.rotvec_rad) for p in coordinates),
        end,
    )
    return poses, {
        "a_mm": a,
        "b_mm_per_rad": b,
        "theta_range_rad": [0, 2 * pi],
        "centre_uv_mm": [u0 - a, v],
        "axial_rise_mm": 0,
    }
