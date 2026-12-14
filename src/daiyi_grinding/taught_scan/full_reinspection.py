"""Standard six-view final inspection of one durable taught-session stock state."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from ..workstation_session import SessionSafetyError
from .capture import save_state, simulation_lock, write_json
from .session import TaughtScanBackend


def completed_source(session_dir):
    """Require a finished machining checkpoint; never substitute a new casting."""
    directory = Path(session_dir).resolve()
    state_file = directory / "session_state.json"
    state = json.loads(state_file.read_text(encoding="utf-8"))
    if (
        state["stage"] != "DONE"
        or not state["safe_retracted"]
        or state["motion_gate_passed"] is not True
        or state["config"]["mode"] != "removal"
        or not state["executed_segments"]
        or not state["material_checkpoint"]
    ):
        raise SessionSafetyError(
            "整件终检须从已完成实际加工且安全返回的材料检查点接续"
        )
    checkpoint = directory / state["material_checkpoint"]
    if not checkpoint.is_file():
        raise FileNotFoundError("磨后材料检查点缺失，不能初始化新工件代替")
    source = json.loads(
        (directory / "taught_scan_input.json").read_text(encoding="utf-8")
    )
    return directory, state, checkpoint, source


def restored_state(backend, checkpoint):
    """Compare integrated, mesh and removal state before any final-scan motion."""
    import mujoco

    sim = backend.sim
    actual = np.empty(
        mujoco.mj_stateSize(sim.model, mujoco.mjtState.mjSTATE_INTEGRATION)
    )
    mujoco.mj_getState(
        sim.model, sim.data, actual, mujoco.mjtState.mjSTATE_INTEGRATION
    )
    with np.load(checkpoint, allow_pickle=False) as saved:
        names = saved["part_names"].tolist()
        parts_equal = all(
            np.array_equal(
                part["vertices"], saved[f"vertices_{names.index(part['name'])}"]
            )
            and np.array_equal(
                part["initial"], saved[f"initial_{names.index(part['name'])}"]
            )
            for part in backend.removal.parts
        )
        result = {
            "integration_state_equal": bool(
                np.array_equal(actual, saved["mj_state"])
            ),
            "integration_state_max_abs_difference": float(
                np.max(np.abs(actual - saved["mj_state"]))
            ),
            "mesh_vertices_equal": bool(
                np.array_equal(sim.model.mesh_vert, saved["mesh_vert"])
            ),
            "removal_parts_equal": bool(parts_equal),
            "simulation_time_s": float(sim.data.time),
            "source_simulation_time_s": float(saved["simulation_time_s"]),
            "fixture_attached": bool(sim.data.eq_active[sim.fixture_weld]),
            "grasp_attached": bool(sim.data.eq_active[sim.gripper_weld]),
            "camera_mount_preserved": sim.camera_mount.tolist(),
            "truth_used_for_control": False,
        }
    if (
        not all(
            result[key]
            for key in (
                "integration_state_equal",
                "mesh_vertices_equal",
                "removal_parts_equal",
                "fixture_attached",
            )
        )
        or result["grasp_attached"]
    ):
        raise SessionSafetyError("磨后状态恢复不一致或未在夹具上，拒绝整件终检")
    return result


def run(session_dir, output, *, wait_for_lock=False, mujoco_lock_held=False):
    """Keep limited-view DONE immutable and report a separate whole-piece gate."""
    directory, state, checkpoint, source = completed_source(session_dir)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    state_hash = hashlib.sha256(
        (directory / "session_state.json").read_bytes()
    ).hexdigest()
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    write_json(
        output / "invocation.json",
        {
            "command": [
                sys.executable,
                "-m",
                "daiyi_grinding.taught_scan.full_reinspection",
                *sys.argv[1:],
            ],
            "source_session": str(directory),
            "source_checkpoint": str(checkpoint),
            "source_checkpoint_sha256": checkpoint_hash,
            "source_session_state_sha256": state_hash,
            "environment": {
                key: os.environ.get(key)
                for key in (
                    "MUJOCO_GL",
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                )
            },
            "source_sha256": {
                str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (
                    Path(__file__),
                    Path(__file__).with_name("session.py"),
                    Path(__file__).with_name("capture.py"),
                    *(
                        Path(__file__).parent.parent / name
                        for name in (
                            "workstation_runtime.py",
                            "file_io.py",
                            "workstation_receipts.py",
                            "workstation_model.py",
                            "workstation_inspection.py",
                            "workstation_session.py",
                            "workstation_quality.py",
                        )
                    ),
                )
            },
            "original_observational_release": state["observational_release"],
            "original_stop_reason": state["stop_reason"],
            "truth_used_for_control": False,
            "enterprise_measured": False,
        },
    )
    write_json(output / "source_session_state.json", state)
    started = time.monotonic()
    try:
        with simulation_lock(wait=wait_for_lock, already_held=mujoco_lock_held):
            from ..workstation_model import CELL_CONFIG

            backend = TaughtScanBackend(
                output,
                state["config"],
                checkpoint,
                acquisition=source["acquisition"],
                mujoco_lock_held=True,
            )
            try:
                restoration = restored_state(backend, checkpoint)
                write_json(output / "restored_state.json", restoration)
                save_state(backend.sim, output / "before_scan_state.npz")
                # Reuse the session's full-scope criterion and the standard
                # six encoder views; the previous limited scan stays limited.
                whole_scope = (
                    state["config"]["roi"] is None
                    and all(
                        region["approval"] == "approved"
                        or not region.get("machining_required")
                        for region in state["regions"]
                    )
                    and not any(
                        segment["status"] == "skipped"
                        for segment in state["segments"]
                    )
                )
                angles = CELL_CONFIG["turntable"]["angles_deg"]
                scan = backend.scan_fixed_camera(
                    output / "fixed_scan",
                    angles_deg=angles,
                    extra_frames=0,
                    revision=state["prediction_revision"] + 1,
                    targets=state["registered_regions"],
                    permitted_paths=state["permitted_paths"],
                    whole_workpiece=whole_scope,
                    publish=lambda value: None,
                )
                write_json(output / "fixed_scan" / "scan.json", scan)
                backend.save_checkpoint(output / "after_scan_material.npz")
                final_sim_time = float(backend.sim.data.time)
            finally:
                backend.close()
        quality = scan["perception"]["region_reinspection"]
        source_unchanged = (
            hashlib.sha256(
                (directory / "session_state.json").read_bytes()
            ).hexdigest()
            == state_hash
            and hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            == checkpoint_hash
        )
        if not source_unchanged:
            raise SessionSafetyError("源会话或磨后检查点在独立终检中被修改")
        result = {
            "source_session": str(directory),
            "source_checkpoint": str(checkpoint),
            "source_preserved": source_unchanged,
            "same_post_machining_state": restoration,
            "fixed_camera_angles_deg": angles,
            "actual_encoder_angles_deg": [
                view["encoder_angle_deg"] for view in scan["views"]
            ],
            "view_count": len(scan["views"]),
            "depth_frame_counts": [
                view["depth_frame_count"] for view in scan["views"]
            ],
            "registered_regions": state["registered_regions"],
            "region_reinspection": quality,
            "independent_geometric_signals": quality[
                "independent_geometric_signals"
            ],
            "new_geometric_detections": scan["detections"],
            "new_path_count": len(scan["paths"]),
            "motion_gate_passed": state["motion_gate_passed"],
            "original_limited_observational_release": state[
                "observational_release"
            ],
            "whole_workpiece_observational_release": bool(
                quality["observational_release"]
                and state["motion_gate_passed"]
                and whole_scope
            ),
            "simulation_time_end_s": final_sim_time,
            "seconds": time.monotonic() - started,
            "truth_used_for_control": False,
            "truth_used_for_decision": False,
            "enterprise_measured": False,
        }
        write_json(output / "result.json", result)
        print(
            json.dumps(
                {
                    key: result[key]
                    for key in (
                        "source_preserved",
                        "view_count",
                        "depth_frame_counts",
                        "motion_gate_passed",
                        "original_limited_observational_release",
                        "whole_workpiece_observational_release",
                        "new_path_count",
                        "seconds",
                    )
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return result
    except Exception as error:
        write_json(
            output / "failure.json",
            {
                "type": type(error).__name__,
                "reason": str(error),
                "seconds": time.monotonic() - started,
                "source_session": str(directory),
                "truth_used_for_control": False,
            },
        )
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait-for-lock", action="store_true")
    parser.add_argument("--mujoco-lock-held", action="store_true")
    args = parser.parse_args(argv)
    try:
        run(
            args.session,
            args.output,
            wait_for_lock=args.wait_for_lock,
            mujoco_lock_held=args.mujoco_lock_held,
        )
        return 0
    except (
        ValueError,
        RuntimeError,
        FileNotFoundError,
        BlockingIOError,
    ) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
