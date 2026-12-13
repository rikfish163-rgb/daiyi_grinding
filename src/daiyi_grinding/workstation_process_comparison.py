"""Compare fixed and observation-adaptive recipes in the integrated 097 cell."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

from . import project
from .adaptive_process import (
    MACHINED,
    AdaptiveProcessController,
    AnchorObservation,
    ProcessLimits,
    sha256_file,
)
from .workstation_inspection import Inspection, exclude_review_footprint
from .workstation_model import Workstation, source_hashes, write_json
from .workstation_motion import GeometricRemoval, execute
from .workstation_planning import build_plan
from .workstation_regrind import additional_regrind_paths, regrind_paths
from .workstation_run import continuation_reason, export_commands
from .workstation_transfers import shorten_transfers

EXPERIMENT_ROOT = (
    project.RUNS / "enterprise_offline_20261123/station_process_20261202"
)
MUJOCO_LOCK = EXPERIMENT_ROOT.parent / "mujoco.lock"
SEED = 120483
NOMINAL_RATE_MM_S = 0.009
PLANT_RATES_MM_S = {"nominal": NOMINAL_RATE_MM_S, "disturbed": 0.00405}
POLICIES = ("fixed", "adaptive")
HANDLING_PHASES = ("grasp", "lift", "transfer", "return", "release", "home")
PROCESS_LIMITS = ProcessLimits()


def engagement_seconds(tool, poses, durations_s, points, normals):
    """Project observed workpiece points into the live tool footprint."""
    seconds = np.zeros(len(points))
    for first in range(0, len(poses), 512):
        batch = poses[first : first + 512]
        rotation = batch[:, :3, :3]
        world = np.einsum("tij,aj->tai", rotation, points)
        world += batch[:, :3, 3][:, None, :]
        _, inside = tool.stock_intersection(world.reshape(-1, 3))
        facing = rotation[:, 0, :] @ normals.T < -0.9
        seconds += durations_s[first : first + len(batch)] @ (
            inside.reshape(facing.shape) & facing
        )
    return seconds


def identify_rate(controller, before, after, targets, tool, poses, durations_s):
    """Fit same-view depths at stable engaged anchors on the registered CAD."""
    evidence = {
        "source": "same-view repeated depths and integrated workpiece poses",
        "candidates": 0,
        "anchors": [],
    }
    if before["invalid_observations"] or after["invalid_observations"]:
        return {**evidence, "status": "invalid_reinspection"}
    old_regions = {row["id"]: row for row in before["regions"]}
    new_regions = {row["id"]: row for row in after["regions"]}
    samples, points, normals = [], [], []
    for target in targets:
        if target["kind"] not in {"seam", "burr"}:
            continue
        old, new = old_regions[target["id"]], new_regions[target["id"]]
        for index, (point, normal) in enumerate(
            zip(target["points"], target["normals"], strict=True)
        ):
            old_height = old["anchor_positive_estimates_mm"][index]
            new_height = new["anchor_positive_estimates_mm"][index]
            old_lower = old["anchor_positive_lower_mm"][index]
            new_lower = new["anchor_positive_lower_mm"][index]
            view = old["anchor_positive_view_indices"][index]
            if (
                old_lower is None
                or new_lower is None
                or min(old_lower, new_lower) <= 0
                or view != new["anchor_positive_view_indices"][index]
                or min(
                    old["anchor_positive_observation_counts"][index],
                    new["anchor_positive_observation_counts"][index],
                )
                < 2
            ):
                continue
            samples.append(
                {
                    "region_id": target["id"],
                    "anchor_index": index,
                    "view": view,
                    "before_mm": old_height,
                    "after_mm": new_height,
                    "before_sigma_mm": max((old_height - old_lower) / 2, 1e-4),
                    "after_sigma_mm": max((new_height - new_lower) / 2, 1e-4),
                }
            )
            points.append(point)
            normals.append(normal)
    evidence["candidates"] = len(samples)
    if len(samples) < 2 or not len(poses):
        return {**evidence, "status": "insufficient_matched_contact"}

    points, normals = np.asarray(points), np.asarray(normals)
    before_upper = np.array(
        [row["before_mm"] + 2 * row["before_sigma_mm"] for row in samples]
    )
    after_lower = np.array(
        [row["after_mm"] - 2 * row["after_sigma_mm"] for row in samples]
    )
    earlier = engagement_seconds(
        tool,
        poses,
        durations_s,
        points + normals * before_upper[:, None] / 1000,
        normals,
    )
    later = engagement_seconds(
        tool,
        poses,
        durations_s,
        points + normals * after_lower[:, None] / 1000,
        normals,
    )
    kept = []
    for index, (start, end) in enumerate(zip(earlier, later, strict=True)):
        # Exclude anchors where the residual may have reached the tool plane
        # early. Their reduction no longer scales with the exposed trace time.
        if min(start, end) > 0 and min(start, end) >= 0.9 * max(start, end):
            kept.append(index)
            evidence["anchors"].append(
                {
                    **samples[index],
                    "before_upper_exposure_s": float(start),
                    "after_lower_exposure_s": float(end),
                }
            )
    if len(kept) < 2:
        return {**evidence, "status": "insufficient_unsaturated_contact"}
    anchors = evidence["anchors"]
    observations = [
        AnchorObservation(
            heights_mm=[row[f"{key}_mm"] for row in anchors],
            sigma_mm=[row[f"{key}_sigma_mm"] for row in anchors],
            roles=[MACHINED] * len(anchors),
            points_m=points[kept],
            normals_m=normals[kept],
        )
        for key in ("before", "after")
    ]
    contact_seconds = float(np.mean((earlier[kept] + later[kept]) / 2))
    previous_updates = controller.estimate.updates
    estimate = controller.update_from_contact_observation(
        *observations,
        engaged_seconds=contact_seconds,
        nominal_rate_mm_s=NOMINAL_RATE_MM_S,
    )
    updated = estimate.updates > previous_updates
    return {
        **evidence,
        "status": "updated" if updated else "estimate_frozen",
        "engaged_seconds": contact_seconds,
        "estimate": estimate.record(),
        "update": controller.history[-1] if updated else None,
    }


def adaptive_recipe(path, controller, time_scale):
    """Choose a single bounded follow-up recipe on an already permitted trace."""
    evidence = path["regrind"]
    staging = controller.plan_staged_passes(
        [evidence["minimum_lower_mm"], path["normal_height_mm"]]
    )
    if not staging.passes:
        return None, {
            "segment_id": path["segment_id"],
            "staging": staging.record(),
            "applied": False,
        }
    stage = staging.passes[0]
    estimate = controller.estimate
    target_seconds = stage.planned_cut_mm / (NOMINAL_RATE_MM_S * estimate.upper)
    fixed_feed = path["recipe"]["feed_mm_s"]
    length_mm = controller.segment_length_mm(path["nominal_xyz"])
    requested_scale = length_mm * time_scale / (fixed_feed * target_seconds)
    feed_scale = float(
        np.clip(requested_scale, *controller.limits.feed_scale_bounds)
    )
    feed = fixed_feed * feed_scale
    proposal = {
        "segment_id": path["segment_id"],
        "staging": staging.record(),
        "applied_stage": stage.stage,
        "applied": True,
        "estimated_relative_rate": estimate.record(),
        "nominal_rate_mm_s": NOMINAL_RATE_MM_S,
        "target_engaged_seconds": target_seconds,
        "requested_trace_seconds": length_mm * time_scale / feed,
        "feed_scale": feed_scale,
        "feed_scale_limited": feed_scale != requested_scale,
        "fixed_feed_mm_s": fixed_feed,
        "feed_mm_s": feed,
        "material_allowance_mm": path["material_allowance_mm"],
        "synthetic_force_command_applied": False,
    }
    return {**path, "recipe": {**path["recipe"], "feed_mm_s": feed}}, proposal


def _quality_scan(sim, revision, prefix, targets, permitted_paths):
    inspection = Inspection(
        sim,
        SEED,
        revision=revision,
        prefix=prefix,
        targets=targets,
    )
    start = float(sim.data.time)
    detections, _, metrics = inspection.scan()
    quality = metrics["region_reinspection"]
    paths, regrind = regrind_paths(
        targets, quality, permitted_paths, rate_mm_s=NOMINAL_RATE_MM_S
    )
    # New detections still veto release and exclude review footprints. Only
    # registered local traces may take part in the machining comparison.
    paths, blocked = exclude_review_footprint(
        paths,
        np.concatenate(inspection.review_points)
        if inspection.review_points
        else np.empty((0, 3)),
        sim.tool.footprint_radius,
    )
    added = additional_regrind_paths([], paths)
    quality["local_regrind"] = {
        **regrind,
        "review_blocked_paths": blocked,
        "duplicate_trace_count": len(paths) - len(added),
        "candidate_path_count": len(added),
    }
    write_json(sim.output / f"{prefix}permitted_followups.json", added)
    write_json(sim.output / f"{prefix}perception_metrics.json", metrics)
    return added, {
        "quality": quality,
        "review_guard": metrics["review_path_guard"],
        "remaining_regions": sum(
            row["machining_required"] for row in detections
        ),
        "view_count": metrics["view_count"],
        "depth_frames": sum(
            row["depth_frame_count"] for row in inspection.views
        ),
        "next_revision": metrics["prediction_revision"] + 1,
        "simulated_seconds": float(sim.data.time) - start,
    }


def _protection_audit(sim, poses, durations_s, quality):
    # A world AABB enclosing the transformed datum is conservative for a belt.
    belt_min = sim.tool.contact - [0.012, *sim.tool.half_size[1:]]
    belt_max = sim.tool.contact + [0, *sim.tool.half_size[1:]]
    readings = quality.get("local_baseline", {}).get("protected", [])
    results = []
    for zone in sim.workpiece_package.protected_zones:
        low, high = zone.bounds_m
        rotation = poses[:, :3, :3]
        center = rotation @ ((low + high) / 2) + poses[:, :3, 3]
        extent = np.abs(rotation) @ ((high - low) / 2)
        overlap = np.all(
            (center - extent < belt_max) & (center + extent > belt_min), axis=1
        )
        bounds = [
            (
                row["height_mm"] - 2 * row["sigma_mm"],
                row["height_mm"] + 2 * row["sigma_mm"],
            )
            for row in readings
            if np.all(low <= row["point_m"]) and np.all(row["point_m"] <= high)
        ]
        results.append(
            {
                "zone": zone.name,
                "bounds_m": zone.bounds_m.tolist(),
                "possible_belt_overlap_s": float(durations_s[overlap].sum()),
                "observed_anchors": len(bounds),
                "observed_interval_mm": [
                    min((lo for lo, _ in bounds), default=None),
                    max((hi for _, hi in bounds), default=None),
                ],
            }
        )
    return results


def _fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _integration_state_hash(sim):
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(sim.model, spec))
    mujoco.mj_getState(sim.model, sim.data, state, spec)
    return hashlib.sha256(state.tobytes()).hexdigest()


def _run_trial(sim, plant_rate, policy):
    output = sim.output
    limits = sim.cell_config["planning"]
    max_passes = 1 + limits["max_reinspection_passes"]
    controller = AdaptiveProcessController(PROCESS_LIMITS)
    initial_state = _integration_state_hash(sim)
    inspection = Inspection(sim, SEED, prefix="initial_")
    _, initial_paths, metrics = inspection.scan()
    targets = inspection.registered_targets(include_unselected=True)
    registered = [
        {
            **target,
            "points": target["points"].tolist(),
            "normals": target["normals"].tolist(),
        }
        for target in targets
    ]
    write_json(output / "registered_regions.json", registered)
    _, baseline = _quality_scan(
        sim, metrics["prediction_revision"] + 1, "before_", targets, []
    )
    previous = baseline["quality"]
    removal = GeometricRemoval(sim, rate_mm_s=plant_rate)
    initial_identity = {
        "initial_state_sha256": initial_state,
        "generated_meshes_sha256": {
            path.name: sha256_file(path)
            for path in sorted(output.glob("added_defect_*.stl"))
        },
        "registered_regions_sha256": _fingerprint(registered),
        "initial_paths_sha256": _fingerprint(initial_paths),
        "precut_integration_state_sha256": _integration_state_hash(sim),
        "before_quality_sha256": _fingerprint(previous),
        "signed_limits_mm": previous["signed_limits_mm"],
        "tracking_p95_limit_mm": limits["tracking_p95_limit_mm"],
        "max_passes": max_passes,
    }
    result = {
        "policy": policy,
        "initial_identity": initial_identity,
        "baseline": baseline,
        "rounds": [],
        "stop_reason": "no_admitted_path",
        "observational_release": False,
        "truth_used_for_control": False,
        "enterprise_measured": False,
    }
    paths = initial_paths
    permitted = []
    revision = baseline["next_revision"]
    for index in range(max_passes):
        prefix = f"pass_{index:02d}_"
        applied = []
        if policy == "adaptive" and index:
            pairs = [
                adaptive_recipe(
                    path, controller, limits["trajectory_time_scale"]
                )
                for path in paths
            ]
            paths = [path for path, _ in pairs if path is not None]
            applied = [proposal for _, proposal in pairs]
        write_json(output / f"{prefix}process.json", applied)
        if not paths:
            if index:
                result["stop_reason"] = "adaptive_process_hold"
            break
        print(f"{output.parent.name}/{policy} {prefix}planning", flush=True)
        commands, admitted, checks = shorten_transfers(
            sim, *build_plan(sim, paths, "removal")
        )
        write_json(output / f"{prefix}preflight.json", checks)
        write_json(output / f"{prefix}admitted_paths.json", admitted)
        if not admitted or not checks["passed"]:
            result["stop_reason"] = (
                "no_admitted_path" if not index else "followup_safety_rejected"
            )
            break
        export_commands(output, commands, prefix=prefix)
        if not index:
            permitted = admitted
        poses, durations, segment_ids, phases = [], [], [], []

        def record_sweep(segment_id, phase, pose, duration):
            poses.append(pose[:3].copy())
            durations.append(duration)
            segment_ids.append(segment_id)
            phases.append(phase)

        print(f"{output.parent.name}/{policy} {prefix}integrating", flush=True)
        execution, removal = execute(
            sim,
            commands,
            "removal",
            lambda state: None,
            realtime_factor=0,
            removal=removal,
            prefix=prefix,
            record_sweep=record_sweep,
        )
        sweeps = np.asarray(poses).reshape(-1, 3, 4)
        durations_s = np.asarray(durations)
        np.savez_compressed(
            output / f"{prefix}sweep_poses.npz",
            poses=sweeps,
            durations_s=durations_s,
            segment_ids=segment_ids,
            phases=phases,
        )
        phase = execution["phase_duration_s"]
        motion_passed = (
            not execution["interrupted"]
            and execution["last_phase"] == "home"
            and bool(sim.data.eq_active[sim.fixture_weld])
            and not sim.data.eq_active[sim.gripper_weld]
            and not execution["unexpected_contact_count"]
            and all(
                execution[key] is not None
                and execution[key] < limits["tracking_p95_limit_mm"]
                for key in ("tracking_trace_p95_mm", "surface_tracking_p95_mm")
            )
        )
        row = {
            "pass_index": index,
            "admitted_segments": len(admitted),
            "motion_gate_passed": bool(motion_passed),
            "transfer_seconds": phase.get("transfer", 0)
            + phase.get("return", 0),
            "handling_seconds": sum(
                phase.get(name, 0) for name in HANDLING_PHASES
            ),
            "preflight_protected_rejections": sum(
                "保护区" in item["reason"] for item in checks["rows"]
            ),
            "execution": execution,
        }
        result["rounds"].append(row)
        if not motion_passed:
            result["stop_reason"] = "motion_safety_gate"
            row["stop_reason"] = result["stop_reason"]
            row["protected_zones"] = _protection_audit(
                sim, sweeps, durations_s, {}
            )
            break
        print(f"{output.parent.name}/{policy} {prefix}reinspecting", flush=True)
        paths, scan = _quality_scan(
            sim,
            revision,
            f"rescan_{index + 1:02d}_",
            targets,
            permitted,
        )
        quality = scan["quality"]
        revision = scan["next_revision"]
        row["scan"] = scan
        row["identification"] = identify_rate(
            controller,
            previous,
            quality,
            targets,
            sim.tool,
            sweeps,
            durations_s,
        )
        row["protected_zones"] = _protection_audit(
            sim, sweeps, durations_s, quality
        )
        result["observational_release"] = bool(
            quality["observational_release"] and not scan["remaining_regions"]
        )
        result["stop_reason"] = continuation_reason(
            "removal",
            motion_passed,
            quality,
            paths,
            index,
            max_passes,
            result["observational_release"],
        )
        row["stop_reason"] = result["stop_reason"]
        write_json(output / "result.json", result)
        if result["stop_reason"] != "followup_planning":
            break
        previous = quality
    result["final_stock_for_evaluation"] = removal.summary()
    result["estimated_rate"] = controller.estimate.record()
    result["simulation_motion_passed"] = bool(result["rounds"]) and all(
        row["motion_gate_passed"] for row in result["rounds"]
    )
    write_json(output / "result.json", result)
    return result


def run_comparison(output, conditions):
    """Acquire the shared lock for each complete MuJoCo integration trial."""
    output = Path(output).resolve()
    if EXPERIMENT_ROOT.resolve() not in output.parents:
        raise ValueError(f"输出必须是 {EXPERIMENT_ROOT} 下的新目录")
    output.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).parent
    summary = {
        "schema": "daiyi-workstation-process-comparison-v1",
        "case": "thin",
        "workpiece": "097",
        "seed": SEED,
        "tool": "belt",
        "mujoco_version": mujoco.__version__,
        "nominal_recipe_rate_mm_s": NOMINAL_RATE_MM_S,
        "fixed_policy": "standard initial feed and constant-rate signed-depth follow-up",
        "adaptive_policy": "same initial recipe; matched depth rate estimate and bounded staged follow-up feed",
        "adaptive_limits": {
            "feed_scale_bounds": PROCESS_LIMITS.feed_scale_bounds,
            "relative_rate_bounds": PROCESS_LIMITS.relative_rate_bounds,
            "max_cut_roughing_mm": PROCESS_LIMITS.max_cut_roughing_mm,
            "max_cut_finishing_mm": PROCESS_LIMITS.max_cut_finishing_mm,
            "roughing_allowance_mm": PROCESS_LIMITS.roughing_allowance_mm,
            "finish_target_mm": PROCESS_LIMITS.finish_target_mm,
        },
        "source_hashes": {
            **source_hashes(),
            **{
                name: sha256_file(source / name)
                for name in ("adaptive_process.py", Path(__file__).name)
            },
        },
        "conditions": {},
        "command": [sys.executable, "-m", __spec__.name, *sys.argv[1:]],
        "environment": {
            key: os.environ.get(key)
            for key in (
                "MUJOCO_GL",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
            )
        },
        "enterprise_measured": False,
        "truth_used_for_control": False,
    }
    write_json(output / "comparison.json", summary)
    common_identity = None
    for condition in conditions:
        rate = PLANT_RATES_MM_S[condition]
        pair = {}
        for policy in POLICIES:
            with MUJOCO_LOCK.open("r+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                sim = Workstation(
                    output / condition / policy, seed=SEED, case="thin"
                )
                try:
                    pair[policy] = _run_trial(sim, rate, policy)
                except Exception as error:
                    write_json(
                        sim.output / "error.json",
                        {
                            "error": str(error),
                            "exception": type(error).__name__,
                        },
                    )
                    raise
                finally:
                    sim.close()
        fixed_identity = pair["fixed"]["initial_identity"]
        matched = fixed_identity == pair["adaptive"]["initial_identity"]
        if common_identity is None:
            common_identity = fixed_identity
        summary["conditions"][condition] = {
            "initial_conditions_matched": matched,
            "initial_conditions_match_first_pair": fixed_identity
            == common_identity,
            "plant_rate_mm_s_for_evaluation": rate,
            **pair,
        }
        write_json(output / "comparison.json", summary)
        if not matched or fixed_identity != common_identity:
            raise RuntimeError(f"{condition} 的配对试验初态、登记或门限不同")
    return summary


def main():
    """Run fresh nominal and disturbed ESTUN/MuJoCo pairs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--condition", action="append", choices=PLANT_RATES_MM_S
    )
    args = parser.parse_args()
    conditions = dict.fromkeys(args.condition or PLANT_RATES_MM_S)
    run_comparison(args.output, conditions)
    print(args.output.resolve() / "comparison.json")


if __name__ == "__main__":
    main()
