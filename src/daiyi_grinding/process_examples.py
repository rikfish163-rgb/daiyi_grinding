"""Export paired workstation observations and integrated tool paths for training."""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from .perception import unproject
from .project import ROOT
from .workstation_receipts import check_motion_receipt

BASE = ROOT / "runs/enterprise_offline_20261123"
DEFAULT_INDEX = ROOT / "config/company_process_trials.json"


def read(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def publish(path, data):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
    temporary.replace(path)


def tool_in_workpiece(world_contact, world_from_workpiece):
    """Transform a fixed abrasive contact into the moving casting's frame."""
    pose = np.asarray(world_from_workpiece, dtype=float)
    contact = np.asarray(world_contact, dtype=float)
    if (
        pose.shape != (4, 4)
        or contact.shape != (3,)
        or not np.isfinite(contact).all()
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0, 0, 0, 1])
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
        or np.linalg.det(pose[:3, :3]) <= 0
    ):
        raise ValueError("Invalid measured workpiece pose or fixed contact")
    return (contact - pose[:3, 3]) @ pose[:3, :3]


def observed_patch(archive, rgb, points, bounds, radius_mm, labels):
    """Select measured returns near admitted nodes, keeping original pixel IDs."""
    depth = archive["depth"]
    basic = "K" in archive
    k = archive["K" if basic else "intrinsics"]
    pose = archive["T_workpiece_camera" if basic else "workpiece_from_camera"]
    domain = archive[
        "reference_object_mask"
        if "reference_object_mask" in archive
        else "surface"
    ]
    valid = np.isfinite(depth) & (depth > 0) & domain
    if rgb.shape != (*depth.shape, 3) or valid.shape != depth.shape:
        raise ValueError("RGB, depth and foreground have different rasters")
    if labels is not None and labels.shape != depth.shape:
        raise ValueError("Supervision mask is not aligned with the observation")
    v, u = np.nonzero(valid)
    xyz = unproject(depth, k, pose)[v, u]
    dist, _ = cKDTree(points).query(xyz, distance_upper_bound=radius_mm / 1000)
    inside = np.isfinite(dist)
    xyz, u, v = xyz[inside], u[inside], v[inside]
    protected = np.zeros(len(u), bool)
    for zone in bounds:
        low, high = np.asarray(zone["bounds_m"])
        protected |= ((xyz >= low) & (xyz <= high)).all(axis=1)
    patch = {
        "points_workpiece_m": xyz.astype(np.float32),
        "pixel_uv": np.column_stack((u, v)).astype(np.int32),
        "rgb": rgb[v, u],
        "measured_depth_m": depth[v, u],
        "protected_by_config": protected,
        "K": k,
        "T_workpiece_camera": pose,
    }
    if labels is not None:
        patch["label"] = labels[v, u]
    return patch


def export_scan(directory, prefix, destination, nodes, zones, radius_mm):
    destination.mkdir()
    views = []
    tables = read(directory / f"{prefix}views.json")
    for table in tables:
        index = table["index"] if "index" in table else table["view"]
        stem = directory / f"{prefix}view_{index:02d}"
        source = stem.with_name(stem.name + "_observation.npz")
        if not source.exists():
            source = stem.with_suffix(".npz")
        truth = stem.with_name(stem.name + "_truth.png")
        rgb_file = stem.with_name(stem.name + "_rgb.png")
        with np.load(source, allow_pickle=False) as observation:
            if "rgb" in observation:
                rgb = observation["rgb"]
            else:
                rgb_file = stem.with_suffix(".jpg")
                with Image.open(rgb_file) as im:
                    rgb = np.asarray(im.convert("RGB"))
            if truth.is_file():
                with Image.open(truth) as im:
                    labels = np.asarray(im)
                label_source = "rendered_defect_id_and_visible_excess"
            elif "rendered_depth" in observation:
                nominal = observation["reference_depth"]
                rendered = observation["rendered_depth"]
                labels = (nominal - rendered > 0.0001).astype(np.uint8)
                labels[~(np.isfinite(nominal) & np.isfinite(rendered))] = 255
                label_source = "rendered_excess_over_0.1mm_binary"
            else:
                labels, label_source = None, "unavailable"
            patch = observed_patch(
                observation, rgb, nodes, zones, radius_mm, labels
            )
        target = destination / f"view_{index:02d}.npz"
        np.savez_compressed(target, **patch)
        views.append(
            {
                "index": index,
                "simulation_time_s": table.get("simulation_time_s"),
                "angle_deg": table.get(
                    "encoder_angle_deg", table.get("encoder_deg")
                ),
                "depth_frames": table.get(
                    "depth_frame_count", table.get("depth_frames")
                ),
                "source_observation": str(source.relative_to(ROOT)),
                "source_rgb": str(rgb_file.relative_to(ROOT)),
                "source_mask": str(truth.relative_to(ROOT))
                if truth.is_file()
                else None,
                "label_source": label_source,
                "file": target.name,
                "observed_point_count": len(patch["pixel_uv"]),
                "positive_supervision_points": int(
                    np.isin(patch["label"], (1, 2)).sum()
                )
                if labels is not None
                else None,
                "protected_points": int(patch["protected_by_config"].sum()),
            }
        )
    if not views:
        raise ValueError(f"No recorded camera views at {directory}/{prefix}")
    return views


def operation_data(directory, spec):
    before, after, paths_file, checks_file, commands_file, execution_file = spec
    paths = read(directory / paths_file)
    checks = read(directory / checks_file)
    receipt = read(directory / execution_file)
    feedback_csv = (directory / execution_file).with_suffix(".csv")
    if not feedback_csv.is_file():
        raise FileNotFoundError(feedback_csv)
    commands = read(directory / commands_file)
    rows = {
        r["segment_id"]: r for r in checks["rows"] if r["status"] == "passed"
    }
    ids = {p["segment_id"] for p in paths}
    ends = [c["t"] for c in commands]
    if (
        not ids
        or len(paths) != len(ids)
        or not ids <= rows.keys()
        or not checks["passed"]
        or checks["contact_count"]
        or receipt["interrupted"]
        or receipt["unexpected_contact_count"]
        or receipt["last_phase"] != "home"
        or not np.isfinite(ends).all()
        or not (np.diff(ends) > 0).all()
        or ids != {c["segment_id"] for c in commands if c["phase"] == "trace"}
    ):
        raise ValueError(
            f"Incomplete process receipt or path identity: {execution_file}"
        )
    start = receipt["simulation_start_s"]
    return {
        "before": before,
        "after": after,
        "paths": paths,
        "rows": rows,
        "commands": commands,
        "ends": ends,
        "receipt": receipt,
        "start": start,
        "end": start + receipt["simulated_seconds"],
        "step": receipt["simulated_seconds"] / receipt["simulation_steps"],
        "recorded": {sid: [] for sid in ids},
        "last_feedback": None,
        "source_files": spec[2:],
        "feedback_csv": str(feedback_csv.relative_to(ROOT)),
    }


def join_trace(frame, op, workpiece_id):
    """Match recorded feedback to the exact finite servo interval before its step."""
    local = frame["simulation_time_s"] - op["start"] - op["step"]
    idx = min(bisect.bisect_left(op["ends"], local), len(op["ends"]) - 1)
    command = op["commands"][idx]
    sid = command["segment_id"]
    if (
        frame["workpiece_id"] != workpiece_id
        or not frame["grasp_attached"]
        or frame["fixture_attached"]
        or frame["tool"]["key"] != op["receipt"]["tool"]["key"]
        or command["phase"] != "trace"
        or command["detection_id"] != frame["detection_id"]
        or sid not in op["recorded"]
    ):
        raise ValueError(
            f"Replay/command disagreement at {frame['simulation_time_s']} s"
        )
    pose = np.asarray(frame["workpiece_transform"])
    xyz = tool_in_workpiece(op["rows"][sid]["tool_contact_world"], pose)
    op["recorded"][sid].append(
        (frame["simulation_time_s"], xyz, pose, frame["contact_force_n"])
    )


def sweep_samples(execution_file, workpiece_id):
    """Read the higher-rate stock-update poses when the source recorded them."""
    stem = execution_file.name.removesuffix("execution.json")
    for suffix in ("record_sweep.npz", "sweep_poses.npz"):
        file = execution_file.with_name(stem + suffix)
        if file.exists():
            break
    else:
        return None
    with np.load(file, allow_pickle=False) as data:
        if "T_world_workpiece" in data:
            if str(
                data["coordinate_frame"]
            ) != f"workpiece_{workpiece_id}" or not bool(
                data["actual_integrated_poses"]
            ):
                raise ValueError(
                    "Sweep source identity disagrees with the casting"
                )
            poses = data["T_world_workpiece"][:, :3, :]
            ids, phases = data["segment_id"], data["phase"]
            intervals, times = data["duration_s"], data["simulation_time_s"]
        else:
            poses, ids, phases = (
                data["poses"],
                data["segment_ids"],
                data["phases"],
            )
            intervals, times = data["durations_s"], None
    if (
        poses.shape != (len(ids), 3, 4)
        or phases.shape != ids.shape
        or intervals.shape != ids.shape
        or not np.isfinite(poses).all()
        or not np.isfinite(intervals).all()
        or np.any(intervals <= 0)
        or (
            times is not None
            and (
                times.shape != ids.shape
                or not np.isfinite(times).all()
                or np.any(np.diff(times) <= 0)
            )
        )
    ):
        raise ValueError(f"Invalid sweep samples in {file}")
    return dict(
        file=str(file.relative_to(ROOT)),
        poses=poses,
        ids=ids,
        phases=phases,
        intervals=intervals,
        times=times,
    )


def exported_paths(op, destination, sweep):
    destination.mkdir()
    segments = []
    for path in op["paths"]:
        sid = path["segment_id"]
        samples = op["recorded"][sid]
        if not samples:
            raise ValueError(f"No trace feedback for admitted segment {sid}")
        times, actual, poses, forces = map(np.asarray, zip(*samples))
        if np.any(np.diff(times) <= 0):
            raise ValueError("Feedback timestamps are not increasing")
        commands = [
            c
            for c in op["commands"]
            if c["phase"] == "trace" and c["segment_id"] == sid
        ]
        file = destination / f"segment_{sid:03d}.npz"
        high_rate = {}
        contact = op["rows"][sid]["tool_contact_world"]
        if sweep is not None:
            select = (sweep["ids"] == sid) & (sweep["phases"] == "trace")
            poses_cut = sweep["poses"][select]
            high_rate["sweep_tool_xyz_workpiece_m"] = np.einsum(
                "ni,nij->nj",
                np.asarray(contact) - poses_cut[:, :, 3],
                poses_cut[:, :, :3],
            )
            high_rate["sweep_sample_duration_s"] = sweep["intervals"][select]
            if sweep["times"] is not None:
                high_rate["sweep_time_s"] = sweep["times"][select]
        np.savez_compressed(
            file,
            nominal_xyz_m=path["nominal_xyz"],
            commanded_xyz_m=np.asarray([c["point"] for c in commands]),
            command_end_s=np.asarray([c["t"] for c in commands]) + op["start"],
            tool_xyz_workpiece_m=actual,
            time_s=times,
            T_world_workpiece=poses,
            solver_force_n=forces,
            contact_location_world_m=contact,
            **high_rate,
        )
        segments.append(
            {
                "segment_id": sid,
                "detection_id": path["detection_id"],
                "source_segment_id": path.get("source_segment_id", sid),
                "tool": op["receipt"]["tool"]["key"],
                "grasp_setup": op["rows"][sid]["grasp_setup"],
                "feed_mm_s": path["recipe"]["feed_mm_s"],
                "normal": path["normal"],
                "material_allowance_mm": path["material_allowance_mm"],
                "file": file.name,
                "nominal_nodes": len(path["nominal_xyz"]),
                "command_nodes": len(commands),
                "trace_pose_samples": len(samples),
                "sweep_trace_samples": len(high_rate["sweep_sample_duration_s"])
                if high_rate
                else None,
                "source_interval_mm": path.get("source_interval_mm"),
            }
        )
    return segments


def scan_chronology(before, after, start_s, end_s):
    """Reject a timestamped scan taken on the wrong side of its operation."""
    times = [
        [view["simulation_time_s"] for view in stage]
        for stage in (before, after)
    ]
    if any(
        t is not None and not np.isfinite(t) for group in times for t in group
    ):
        raise ValueError("Invalid scan timestamp")
    if any(t is not None and t > start_s + 1e-6 for t in times[0]) or any(
        t is not None and t < end_s - 1e-6 for t in times[1]
    ):
        raise ValueError("Camera scan is out of order relative to machining")
    return (
        "simulation_timestamps"
        if all(t is not None for group in times for t in group)
        else "archived_stage_order"
    )


def normal_control(receipt):
    """Accept an observed normal control with an explicitly empty motion record."""
    if not (
        receipt.get("normal_control_passed") is True
        and receipt.get("observational_release") is True
        and receipt.get("robot_grinding_motion_executed") is False
        and receipt.get("executions") == []
        and receipt.get("simulation_steps") == 0
        and receipt.get("stop_reason") == "normal_control_no_machining"
    ):
        raise ValueError(
            "Missing or interrupted machining is not a normal control"
        )


def export_trial(trial, layout, destination, radius_mm):
    from ijson import items

    directory = BASE / trial["directory"]
    destination.mkdir()
    ops = [operation_data(directory, spec) for spec in layout["operations"]]
    scans = layout["scans"]
    for op in ops:
        if op["before"] not in scans or op["after"] not in scans:
            raise ValueError("Machining operation refers to an unknown scan")
    limits = [(op["start"], op["end"]) for op in ops]
    if any(b[0] < a[1] - 1e-7 for a, b in zip(limits, limits[1:])):
        raise ValueError(f"Overlapping or unordered executions in {directory}")
    replay = None
    if ops:
        replay = directory / layout["replay"]
        with replay.open("rb") as stream:
            for frame in items(stream, "frames.item", use_float=True):
                if "tracking_error_mm" not in frame:
                    continue
                for op in ops:
                    if (
                        op["start"]
                        < frame["simulation_time_s"]
                        <= op["end"] + 1e-8
                    ):
                        op["last_feedback"] = {
                            k: frame[k]
                            for k in (
                                "simulation_time_s",
                                "phase",
                                "fixture_attached",
                                "grasp_attached",
                            )
                        }
                        if frame["phase"] == "trace":
                            join_trace(frame, op, trial["workpiece_id"])
                        break
        nodes = np.concatenate(
            [p["nominal_xyz"] for op in ops for p in op["paths"]]
        )
    else:
        normal_control(read(directory / layout["control_receipt"]))
        nodes = np.concatenate(
            [t["points"] for t in read(directory / layout["targets"])]
        )
    package = ROOT / trial["package"]
    declaration = read(package)
    zones = declaration["protected_zones"]
    tracking_limit = read(ROOT / declaration["cell_config_path"])["planning"][
        "tracking_p95_limit_mm"
    ]
    observations = {}
    for stage, scan in scans.items():
        prefix, quality_file = scan
        # Empty prefixes and prefixes inside a workstation subdirectory are valid.
        folder, name = os.path.split(prefix)
        views = export_scan(
            directory / folder,
            name,
            destination / stage,
            nodes,
            zones,
            radius_mm,
        )
        quality = directory / quality_file if quality_file else None
        if quality is not None and not quality.is_file():
            raise FileNotFoundError(quality)
        observations[stage] = {
            "views": views,
            "quality_source": str(quality.relative_to(ROOT))
            if quality
            else None,
        }
    operations = []
    for i, op in enumerate(ops):
        name = f"operation_{i + 1:02d}"
        execution_file = directory / op["source_files"][-1]
        sweep_location = (
            directory / layout["sweep_directory"] / execution_file.name
            if "sweep_directory" in layout
            else execution_file
        )
        sweep = sweep_samples(sweep_location, trial["workpiece_id"])
        last = op["last_feedback"]
        if not last or last["phase"] != "home":
            raise ValueError(
                f"No recorded final home state for {execution_file}"
            )
        verified = check_motion_receipt(op["receipt"], last, tracking_limit)
        if not verified["passed"]:
            raise ValueError(
                f"Motion receipt failed for {execution_file}: {verified['failed_checks']}"
            )
        segments = exported_paths(op, destination / name, sweep)
        operations.append(
            {
                "directory": name,
                "before": op["before"],
                "after": op["after"],
                "scan_order_evidence": scan_chronology(
                    observations[op["before"]]["views"],
                    observations[op["after"]]["views"],
                    op["start"],
                    op["end"],
                ),
                "simulation_start_s": op["start"],
                "simulation_end_s": op["end"],
                "feedback_csv": op["feedback_csv"],
                "sweep_source": sweep["file"] if sweep else None,
                "segments": segments,
                "last_recorded_feedback": last,
                "last_feedback_age_s": op["end"] - last["simulation_time_s"],
                "motion_verification": verified,
                "motion": {
                    k: op["receipt"][k]
                    for k in (
                        "simulation_steps",
                        "simulated_seconds",
                        "unexpected_contact_count",
                        "tracking_trace_p95_mm",
                        "surface_tracking_p95_mm",
                        "contact_duration_s",
                        "stock_engagement_duration_s",
                        "last_phase",
                    )
                },
                "source_files": [
                    str((directory / f).relative_to(ROOT))
                    for f in op["source_files"]
                ],
            }
        )
    result = {
        **trial,
        "scan_stages": observations,
        "operations": operations,
        "replay_source": str(replay.relative_to(ROOT)) if replay else None,
        "control_source": None
        if ops
        else str((directory / layout["control_receipt"]).relative_to(ROOT)),
        "patch_radius_about_admitted_nodes_mm": radius_mm,
        "trace_frame": "workpiece",
        "units": "m",
        "simulated_only": True,
        "real_expert_trajectory": False,
    }
    publish(destination / "example.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trial", action="append")
    parser.add_argument("--radius-mm", type=float, default=12.0)
    args = parser.parse_args(argv)
    spec = read(args.source_index)
    selected = (
        {x["id"] for x in spec["trials"]} if not args.trial else set(args.trial)
    )
    if not selected <= {x["id"] for x in spec["trials"]}:
        parser.error("Unknown trial ID")
    if not np.isfinite(args.radius_mm) or args.radius_mm <= 0:
        parser.error("--radius-mm must be finite and positive")
    args.output.mkdir(parents=True, exist_ok=False)
    summary = []
    groups = set()
    for trial in spec["trials"]:
        if trial["id"] not in selected:
            continue
        row = export_trial(
            trial,
            spec["layouts"][trial["layout"]],
            args.output / trial["id"],
            args.radius_mm,
        )
        groups.add(trial["initial_condition_group"])
        views = [v for s in row["scan_stages"].values() for v in s["views"]]
        segments = [p for o in row["operations"] for p in o["segments"]]
        entry = {
            "trial": trial["id"],
            "initial_condition_group": trial["initial_condition_group"],
            "operations": len(row["operations"]),
            "segments": len(segments),
            "views": len(views),
            "views_with_labels": sum(
                v["label_source"] != "unavailable" for v in views
            ),
            "observed_points": sum(v["observed_point_count"] for v in views),
            "trace_pose_samples": sum(
                p["trace_pose_samples"] for p in segments
            ),
            "high_rate_trace_samples": sum(
                p["sweep_trace_samples"] or 0 for p in segments
            ),
        }
        summary.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)
    publish(
        args.output / "manifest.json",
        {
            "schema": "daiyi-integrated-process-examples-v1",
            "source_index_sha256": hashlib.sha256(
                args.source_index.read_bytes()
            ).hexdigest(),
            "trial_count": len(summary),
            "initial_condition_groups": sorted(groups),
            "trials": summary,
            "real_workpiece_count": 0,
        },
    )


if __name__ == "__main__":
    main()
