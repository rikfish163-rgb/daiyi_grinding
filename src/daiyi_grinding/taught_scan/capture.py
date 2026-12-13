"""Simulated taught joint motion with a rigid camera and measured pose capture."""

from __future__ import annotations

import fcntl
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import project
from .cloud import CapturedView, rigid_transform

RUN_ROOT = project.RUNS / "enterprise_offline_20261123/taught_scan_20261202"
MUJOCO_LOCK = project.RUNS / "enterprise_offline_20261123/mujoco.lock"


def write_json(path, value):
    """Publish reproducible JSON without nonfinite measurements."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda item: (
                str(item) if isinstance(item, Path) else item.tolist()
            ),
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


@contextmanager
def simulation_lock(*, already_held=False, wait=False):
    """Use the shared lock once, optionally joining its explicit run queue."""
    for name, value in {
        "MUJOCO_GL": "egl",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }.items():
        os.environ[name] = value
    if already_held:
        yield
        return
    MUJOCO_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with MUJOCO_LOCK.open("a+") as stream:
        mode = fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB
        fcntl.flock(stream, mode)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def optical_pose(position, target):
    """Orient optical +Z at a CAD target; all positions are world meters."""
    position, target = np.asarray(position, float), np.asarray(target, float)
    forward = target - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    if np.linalg.norm(right) < 1e-8:
        right = np.array([1, 0, 0], float)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    result = np.eye(4)
    result[:3, :3] = np.column_stack([right, down, forward])
    result[:3, 3] = position
    return result


def simulation_camera_mount():
    """Declare a virtual 0.25 kg camera mount, independently of any defect.

    The calibration is a simulation assumption. Neither this rigid transform
    nor the housing dimensions certify a real hand-eye calibration.
    """
    from ..workpiece_packages import load_workpiece_package

    package = load_workpiece_package("097")
    grip, rotation = package.grasp_frames("original")
    home_wp = np.eye(4)
    home_wp[:3, :3] = rotation
    home_wp[:3, 3] = package.loading_position + [0, 0, 0.35]
    home_grip = home_wp @ np.linalg.inv(grip)
    # Keep the housing outside the wrist capsule and beside the CAD gripper.
    # Negative gripper Z points back into the robot's forearm.
    offset = np.array([-0.22, -0.03, 0.08])
    position = home_grip[:3, :3] @ offset + home_grip[:3, 3]
    target = np.asarray(package.cell.config["camera"]["target_world_m"])
    return rigid_transform(
        np.linalg.inv(home_grip) @ optical_pose(position, target),
        "T_gripper_camera",
    )


@dataclass(frozen=True)
class TaughtPose:
    """A recorded six-axis joint target; order is the list order."""

    view_id: str
    q: np.ndarray

    def __post_init__(self):
        joints = np.asarray(self.q, float)
        if (
            not isinstance(self.view_id, str)
            or not self.view_id
            or joints.shape != (6,)
            or not np.isfinite(joints).all()
        ):
            raise ValueError("示教位须有视角身份和六个有限弧度关节值")
        object.__setattr__(self, "q", joints.copy())


def teach_simulated_views(sim, count=6):
    """Record candidate camera poses against the nominal CAD, retaining failures."""
    from ..workstation_planning import Commands, PlanningBudget

    target = np.asarray(sim.camera_config["target_world_m"])
    candidates = [
        ("front_upper", [-0.40, -1.25, 1.40]),
        ("front_lower", [-0.42, -1.38, 1.07]),
        ("front_left", [-0.78, -1.47, 1.17]),
        ("front_right", [-0.07, -1.47, 1.17]),
        ("top", [-0.42, -1.72, 1.52]),
        ("rear", [-0.42, -2.38, 1.17]),
    ]
    program, records = [], []
    for name, position in candidates[:count]:
        requested = optical_pose(position, target)
        row = {
            "view_id": name,
            "requested_T_world_camera": requested.tolist(),
            "source": "virtual teaching against nominal CAD; no defect roots",
        }
        try:
            goal = requested @ np.linalg.inv(sim.camera_mount)
            q, position_error, angle_error = sim.ik(goal, sim.home)
            planner = Commands(
                sim, PlanningBudget(seconds=5, max_collision_checks=1500)
            )
            contacts = planner.collision(q, "home")
            row.update(
                taught_q=q.tolist(),
                ik_position_error_mm=position_error * 1000,
                ik_orientation_error_deg=float(np.rad2deg(angle_error)),
                endpoint_contacts=contacts,
                teachable=not contacts,
            )
            if not contacts:
                program.append(TaughtPose(name, q))
        except (ValueError, RuntimeError) as error:
            row.update(teachable=False, reason=str(error))
        records.append(row)
    return program, records


def move_to_taught_pose(sim, pose, *, removal=None, publish=None):
    """Run the existing bound C1 servo curve, then inspect actual feedback."""
    from scipy.spatial.transform import Rotation

    from ..workstation_motion import bind_commands, execute, preflight
    from ..workstation_planning import Commands, PlanningBudget

    if np.any(pose.q < sim.lower) or np.any(pose.q > sim.upper):
        raise ValueError("示教关节位超出已发布限位")
    planner = Commands(
        sim, PlanningBudget(seconds=8, max_collision_checks=2500)
    )
    route = planner.joint_route(pose.q, "home")
    commands, clock = [], 0.0
    for first, last in zip(route[:-1], route[1:]):
        clock += max(0.35, np.max(np.abs(last - first)) / 0.22 * 1.875)
        commands.append(
            {
                "t": float(clock),
                "q": last.copy(),
                "pose": sim.desired_gripper_pose(last),
                "phase": "home",
                "attached": False,
                "point": None,
                "detection_id": 0,
                "segment_id": 0,
                "grasp_setup": sim.grasp_setup,
            }
        )
    # A dwell is part of the integrated curve; the sensor is read afterwards.
    clock += 0.8
    commands.append({**commands[-1], "t": float(clock)})
    commands = bind_commands(sim, commands)
    check = preflight(sim, commands, budget=planner.budget)
    if not check["passed"]:
        return {"reached": False, "preflight": check}, removal

    def measured_publish(state):
        state.update(
            camera_transform_world=sim.camera_info(
                camera="taught_scan", frame="world"
            )[1].tolist(),
            camera_fixed=False,
            camera_pose_source="actual integrated cam_xpos/cam_xmat",
        )
        if publish is not None:
            publish(state)

    result, removal = execute(
        sim,
        commands,
        "clearance",
        measured_publish,
        removal=removal,
        realtime_factor=0,
        prefix=pose.view_id + "_",
    )
    actual = sim.body_transform(sim.gripper) @ sim.camera_mount
    requested = sim.desired_gripper_pose(pose.q) @ sim.camera_mount
    position_error = float(np.linalg.norm(actual[:3, 3] - requested[:3, 3]))
    angle_error = float(
        np.linalg.norm(
            Rotation.from_matrix(
                requested[:3, :3] @ actual[:3, :3].T
            ).as_rotvec()
        )
    )
    reached = (
        result["unexpected_contact_count"] == 0
        and position_error <= 0.0004
        and angle_error <= np.deg2rad(0.6)
        and bool(sim.data.eq_active[sim.fixture_weld])
        and not bool(sim.data.eq_active[sim.gripper_weld])
    )
    return {
        "reached": reached,
        "preflight": check,
        "execution": result,
        "camera_position_error_mm": position_error * 1000,
        "camera_orientation_error_deg": float(np.rad2deg(angle_error)),
        "actual_q": sim.data.qpos[sim.q_index].tolist(),
        "requested_q": pose.q.tolist(),
        "joint_positions_teleported": False,
        "workpiece_pose_teleported": False,
    }, removal


def acquire_views(
    sim,
    program,
    output,
    *,
    width=1024,
    height=768,
    seed=120483,
    removal=None,
    publish=None,
):
    """Capture only reached poses under the caller's existing MuJoCo lock."""
    from ..workstation_inspection import sample_depth

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    views, records = [], []
    previous_output = sim.output
    try:
        for index, pose in enumerate(program):
            folder = output / f"pose_{index:02d}_{pose.view_id}"
            folder.mkdir()
            sim.output = folder
            try:
                motion, removal = move_to_taught_pose(
                    sim, pose, removal=removal, publish=publish
                )
            except (ValueError, RuntimeError) as error:
                motion = {"reached": False, "reason": str(error)}
            record = {"view_id": pose.view_id, **motion}
            if motion["reached"]:
                arguments = {
                    "camera": "taught_scan",
                    "width": width,
                    "height": height,
                }
                rgb = sim.render(**arguments)
                ideal = sim.render(mode="depth", **arguments)
                reference = sim.render(
                    mode="depth", reference=True, **arguments
                )
                segmentation = sim.render(
                    mode="segmentation", reference=True, **arguments
                )
                nominal_geoms = [
                    identity
                    for identity in range(sim.model.ngeom)
                    if sim.model.geom(identity).name.startswith("wp_")
                ]
                mask = np.isin(segmentation[..., 0], nominal_geoms)
                sensor = sim.sensor_prior or sim.cell_config["camera"]
                depth, _, counts = sample_depth(
                    ideal,
                    np.random.default_rng(seed + 15191 + index * 33),
                    sensor["depth_noise_sigma_mm"] / 1000,
                    sensor["dropout_probability"],
                    1,
                )
                intrinsics, camera = sim.camera_info(**arguments)
                world_camera = sim.camera_info(frame="world", **arguments)[1]
                view = CapturedView(
                    pose.view_id,
                    rgb,
                    depth.astype(np.float32),
                    reference.astype(np.float32),
                    mask,
                    intrinsics,
                    camera,
                    world_camera,
                    sim.data.qpos[sim.q_index].copy(),
                    pose.q,
                    float(sim.data.time),
                )
                view.save(folder / "observation.npz")
                record.update(
                    observation=str(
                        (folder / "observation.npz").relative_to(output)
                    ),
                    valid_workpiece_points=int(view.valid.sum()),
                    nominal_visible_pixels=int(mask.sum()),
                    sensor_depth_sample_count=int(counts.sum()),
                    T_workpiece_camera=camera.tolist(),
                    T_world_camera=world_camera.tolist(),
                    simulation_time_s=float(sim.data.time),
                )
                views.append(view)
            write_json(folder / "motion.json", record)
            records.append(record)
            write_json(output / "acquisition.json", records)
        sim.output = output
        try:
            home, removal = move_to_taught_pose(
                sim,
                TaughtPose("return_home", sim.home),
                removal=removal,
                publish=publish,
            )
        except (ValueError, RuntimeError) as error:
            home = {"reached": False, "reason": str(error)}
        write_json(output / "return_home.json", home)
    finally:
        sim.output = previous_output
    return views, records, removal


def save_state(sim, path):
    """Save the integrated state for continuing this same virtual workpiece."""
    import mujoco

    state = np.empty(
        mujoco.mj_stateSize(sim.model, mujoco.mjtState.mjSTATE_INTEGRATION)
    )
    mujoco.mj_getState(
        sim.model, sim.data, state, mujoco.mjtState.mjSTATE_INTEGRATION
    )
    np.savez_compressed(
        path,
        mj_state=state,
        mesh_vert=sim.model.mesh_vert,
        camera_mount=sim.camera_mount,
    )
