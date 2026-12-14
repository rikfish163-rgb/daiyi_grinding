"""Reproducible taught acquisition, missing-root comparisons and session demo."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from .capture import (
    RUN_ROOT,
    acquire_views,
    save_state,
    simulation_camera_mount,
    simulation_lock,
    teach_simulated_views,
    write_json,
)
from .cloud import CapturedView
from .inspection import (
    analyze_views,
    compare_root_support,
    make_input_variants,
)


def parser():
    """Expose a module CLI while leaving the workstation CLI's defaults intact."""
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--output", type=Path)
    result.add_argument("--seed", type=int, default=120483)
    result.add_argument(
        "--case", choices=("normal", "thin", "mixed"), default="thin"
    )
    result.add_argument(
        "--view-count", type=int, choices=range(1, 7), default=6
    )
    result.add_argument("--width", type=int, default=1024)
    result.add_argument("--height", type=int, default=768)
    result.add_argument("--acquisition", type=Path)
    result.add_argument("--execute", action="store_true")
    result.add_argument("--wait-for-lock", action="store_true")
    result.add_argument("--mujoco-lock-held", action="store_true")
    return result


def _inputs(output, arguments):
    sources = {}
    for path in [
        *Path(__file__).parent.glob("*.py"),
        Path(__file__).parent.parent / "file_io.py",
        Path(__file__).parent.parent / "workstation_runtime.py",
        Path(__file__).parent.parent / "workstation_receipts.py",
        Path(__file__).parent.parent / "workstation_model.py",
        Path(__file__).parent.parent / "workstation_inspection.py",
        Path(__file__).parent.parent / "workstation_session.py",
    ]:
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(
        output / "invocation.json",
        {
            "command": [
                sys.executable,
                "-m",
                "daiyi_grinding.taught_scan",
                *sys.argv[1:],
            ],
            "arguments": vars(arguments),
            "cwd": str(Path.cwd()),
            "environment": {
                name: os.environ.get(name)
                for name in (
                    "MUJOCO_GL",
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                )
            },
            "source_sha256": sources,
            "truth_used_for_control": False,
            "enterprise_measured": False,
        },
    )


def _acquire(output, args):
    from ..workstation_model import Workstation

    mount = simulation_camera_mount()
    with simulation_lock(
        already_held=args.mujoco_lock_held, wait=args.wait_for_lock
    ):
        sim = Workstation(
            output / "model",
            seed=args.seed,
            case=args.case,
            camera_mount=mount,
        )
        try:
            program, teaching = teach_simulated_views(
                sim, count=args.view_count
            )
            write_json(output / "teaching.json", teaching)
            print(
                "示教候选",
                len(teaching),
                "端点可达",
                len(program),
                flush=True,
            )
            views, records, _ = acquire_views(
                sim,
                program,
                output / "capture",
                width=args.width,
                height=args.height,
                seed=args.seed,
            )
            home = json.loads(
                (output / "capture" / "return_home.json").read_text(
                    encoding="utf-8"
                )
            )
            save_state(sim, output / "acquisition_state.npz")
            observations = [
                "capture/" + row["observation"]
                for row in records
                if "observation" in row
            ]
            write_json(
                output / "manifest.json",
                {
                    "schema_version": 1,
                    "workpiece_id": "097",
                    "seed": args.seed,
                    "case": args.case,
                    "width": args.width,
                    "height": args.height,
                    "T_gripper_camera": mount,
                    "program": [
                        {"view_id": pose.view_id, "q": pose.q.tolist()}
                        for pose in program
                    ],
                    "observations": observations,
                    "teaching": teaching,
                    "actual_reached_views": sum(
                        row["reached"] for row in records
                    ),
                    "acquisition": records,
                    "return_home": home,
                    "calibration_source": "virtual rigid camera mount; real hand-eye pending",
                    "truth_used_for_control": False,
                    "enterprise_measured": False,
                },
            )
        finally:
            sim.close()
    if not views:
        raise RuntimeError("所有示教采集位均未通过实际运动与反馈检查")
    if not home["reached"]:
        raise RuntimeError("示教采集未实际返回 home，保留观测并停止接续")
    return views, output


def _read_acquisition(acquisition):
    acquisition = Path(acquisition).resolve()
    manifest = json.loads(
        (acquisition / "manifest.json").read_text(encoding="utf-8")
    )
    return [
        CapturedView.load(acquisition / name)
        for name in manifest["observations"]
    ], acquisition


def _path_length(path):
    return float(
        np.linalg.norm(
            np.diff(np.asarray(path["nominal_xyz"]), axis=0), axis=1
        ).sum()
    )


def _session_demo(acquisition, output, args):
    from .session import create_taught_session, reload_taught_session

    session = create_taught_session(
        acquisition,
        output / "operator_session",
        max_passes=1,
        mujoco_lock_held=args.mujoco_lock_held,
        wait_for_lock=args.wait_for_lock,
    )
    session.step_next()
    session.step_next()
    initial = session.status()
    approved = [
        region["id"]
        for region in initial["regions"]
        if region["kind"] in {"seam", "burr"}
        and region.get("machining_required")
    ]
    if not approved:
        write_json(
            output / "operator_demo.json",
            {
                "executed": False,
                "reason": "无具有原始根部支持的可批准加工区域",
                "initial_status": initial,
            },
        )
        return session.status()
    session.approve_regions(approved)
    # Exercise operator geometry edits at the actual SDK boundary. This is a
    # scripted offline operator, not an assertion that a person reviewed CAD.
    pending = [
        row
        for row in session.status()["segments"]
        if row["status"] == "pending"
    ]
    longest = max(pending, key=lambda row: _path_length(row["path"]))
    split = None
    if _path_length(longest["path"]) >= 0.012:
        split = longest["segment_id"]
        session.split_segment(split, ratio=0.5)
    edited_segment = next(
        row["segment_id"]
        for row in session.status()["segments"]
        if row["status"] == "pending"
        and (
            row.get("split_from") == split
            if split is not None
            else row["segment_id"] == longest["segment_id"]
        )
    )
    session.set_segment_params(
        edited_segment, feed_scale=0.9, normal_offset_mm=0.02
    )
    session = reload_taught_session(
        session.directory,
        mujoco_lock_held=args.mujoco_lock_held,
        wait_for_lock=args.wait_for_lock,
    )
    write_json(
        output / "operator_demo.json",
        {
            "operator": "scripted offline approval, geometric split and parameter edit",
            "approved_region_ids": approved,
            "split_parent_segment_id": split,
            "edited_segment_id": edited_segment,
            "manual_parameters": {
                "feed_scale": 0.9,
                "normal_offset_mm": 0.02,
            },
            "reload_after_review": True,
            "actual_person_reviewed": False,
            "truth_used_for_control": False,
            "initial_status": initial,
        },
    )
    for _ in range(40):
        if session.stage in {"DONE", "STOPPED_SAFETY", "ABORTED", "PAUSED"}:
            break
        state = session.step_next()
        print(
            "会话阶段",
            state["stage"],
            "已执行",
            len(state["executed_segments"]),
            flush=True,
        )
    return session.status()


def run(args):
    """Save all reached, held and invalid results in a fresh experiment directory."""
    output = (
        args.output.resolve()
        if args.output is not None
        else RUN_ROOT / ("run_" + datetime.now().strftime("%H%M%S_%f"))
    )
    output.mkdir(parents=True, exist_ok=False)
    if not 32 <= args.width <= 2048 or not 32 <= args.height <= 1536:
        raise ValueError("图像尺寸须处于离线渲染支持范围")
    _inputs(output, args)
    started = time.monotonic()
    try:
        views, acquisition = (
            _read_acquisition(args.acquisition)
            if args.acquisition
            else _acquire(output, args)
        )
        complete = analyze_views(views, output / "complete")
        result = {
            "acquisition": str(acquisition),
            "actual_reached_views": len(views),
            "complete_detections": len(complete["detections"]),
            "complete_paths": len(complete["paths"]),
            "complete_raw_points": complete["perception"]["raw_point_count"],
            "truth_used_for_control": False,
            "truth_used_for_decision": False,
            "enterprise_measured": False,
            "observational_release": False,
        }
        if complete["paths"]:
            candidate = max(complete["paths"], key=_path_length)
            variants, edits = make_input_variants(
                views, candidate["nominal_xyz"]
            )
            write_json(output / "input_variants.json", edits)
            comparisons = compare_root_support(
                variants, candidate["nominal_xyz"], output / "root_comparison"
            )
            result["comparisons"] = [
                {
                    "condition": row["condition"],
                    "raw_points": row["raw_points"],
                    "root_segment_count": row["support"]["segment_count"],
                    "unsupported_root_samples": row["support"][
                        "unsupported_samples"
                    ],
                    "whole_section_bridges_all_samples": row[
                        "whole_section_bridges_all_samples"
                    ],
                    "grid_origin_consistent": all(
                        check["same_raw_witnesses"]
                        for check in row["grid_origin_checks"]
                    ),
                }
                for row in comparisons
            ]
            for condition in ("occluded", "sparse"):
                scan = analyze_views(variants[condition], output / condition)
                result[condition + "_paths"] = len(scan["paths"])
                result[condition + "_detections"] = len(scan["detections"])
        else:
            result["comparison_unavailable_reason"] = (
                "完整输入没有通过原始根部支持检查的候选；未构造替代路径"
            )
        if args.execute and complete["paths"]:
            result["session"] = _session_demo(acquisition, output, args)
        elif args.execute:
            result["execute_unavailable_reason"] = (
                "没有可接规划的受原始观测支持路径"
            )
        exit_code = int(
            args.execute
            and not result.get("session", {}).get("motion_gate_passed")
        )
        result["exit_code"] = exit_code
        result["seconds"] = time.monotonic() - started
        write_json(output / "result.json", result)
        summary = {
            key: value for key, value in result.items() if key != "session"
        }
        if "session" in result:
            status = result["session"]
            summary["session"] = {
                key: status.get(key)
                for key in (
                    "stage",
                    "motion_gate_passed",
                    "observational_release",
                    "stop_reason",
                )
            }
            summary["session"]["executed_segments"] = len(
                status["executed_segments"]
            )
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return exit_code
    except Exception as error:
        write_json(
            output / "failure.json",
            {
                "type": type(error).__name__,
                "reason": str(error),
                "seconds": time.monotonic() - started,
                "truth_used_for_control": False,
            },
        )
        raise


def main(argv=None):
    """Keep failure artifacts and return nonzero on invalid acquisition or motion."""
    try:
        return run(parser().parse_args(argv))
    except BlockingIOError:
        print(
            "共享 MuJoCo 锁忙；可用 --wait-for-lock 加入队列", file=sys.stderr
        )
        return 3
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
