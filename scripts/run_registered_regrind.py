"""Reinspect the 097 interrupted seam, clock the fixture and execute its local trace."""

import argparse
import fcntl
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from daiyi_grinding.perception import project
from daiyi_grinding.planning_alternatives import (
    WorkstationAlternativePlanner,
    evaluate_planning_alternatives,
    generate_approach_candidates,
)
from daiyi_grinding.project import ROOT
from daiyi_grinding.thin_reference import detect_thin_reference
from daiyi_grinding.workpiece_packages import load_workpiece_package
from daiyi_grinding.workstation_inspection import (
    BOUNDS,
    CELL_DETECTOR_CONFIG,
    MAX_REINSPECTION_DEPTH_FRAMES,
    Inspection,
    apply_review_envelope,
    exclude_review_footprint,
    sample_depth,
    surface_normals,
)
from daiyi_grinding.workstation_model import (
    Workstation,
    source_hashes,
    write_json,
)
from daiyi_grinding.workstation_motion import (
    GeometricRemoval,
    execute,
    preflight,
)
from daiyi_grinding.workstation_quality import Reinspection, register_scan_paths
from daiyi_grinding.workstation_regrind import regrind_paths
from daiyi_grinding.workstation_run import export_commands

BASE = ROOT / "runs/enterprise_offline_20261123"
CASE_INPUT = ROOT / "config/registered_regrind_097.json"
RATE_MM_S = 0.009


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def acquire(sim, targets, inspection, prefix, round_index):
    """Reacquire registered CAD anchors and their surroundings at both source resolutions."""
    tracker = Reinspection(
        targets,
        protected_zones=sim.workpiece_package.protected_zones,
        coordinate_frame=sim.workpiece_package.coordinate_frame,
        exclusion_radius_m=max(sim.tool.footprint_radius + 0.008, 0.015),
    )
    points = np.concatenate([row["points"] for row in targets])
    review = []
    views = []
    sensor = sim.sensor_prior
    for index, (angle, width, height) in enumerate(
        [
            (180, 1600, 1200),
            (180, 3200, 2400),
            (170, 3200, 2400),
            (190, 3200, 2400),
        ]
    ):
        inspection.rotate(angle)
        intrinsics, camera = sim.camera_info(width, height)
        pixels = project(points, intrinsics, camera)
        depth_m = ((points - camera[:3, 3]) @ camera[:3, 2]).min()
        if depth_m <= 0 or not np.isfinite(pixels).all():
            continue
        # Include the full tool footprint, bilateral undisturbed stock and nearby review regions.
        margin = int(np.ceil(intrinsics[0, 0] * 0.065 / depth_m))
        left, top = np.maximum(
            np.floor(pixels.min(axis=0)).astype(int) - margin, 0
        )
        right, bottom = np.minimum(
            np.ceil(pixels.max(axis=0)).astype(int) + margin + 1,
            [width, height],
        )
        if right <= left or bottom <= top:
            continue
        roi = np.s_[top:bottom, left:right]
        intrinsics = intrinsics.copy()
        intrinsics[:2, 2] -= [left, top]
        render_args = dict(width=width, height=height)
        rgb = sim.render(**render_args)[roi].copy()
        ideal = sim.render(mode="depth", **render_args)[roi].copy()
        reference = sim.render(mode="depth", reference=True, **render_args)[
            roi
        ].copy()
        labels = sim.render(mode="segmentation", reference=True, **render_args)[
            roi
        ][..., 0]
        nominal_ids = [
            i
            for i in range(sim.model.ngeom)
            if sim.model.geom(i).name.startswith("wp_")
        ]
        nominal = np.isin(labels, nominal_ids)
        frame_count = MAX_REINSPECTION_DEPTH_FRAMES
        depth, frames, counts = sample_depth(
            ideal,
            np.random.default_rng([sim.seed, round_index, index]),
            sensor["depth_noise_sigma_mm"] / 1000,
            sensor["dropout_probability"],
            frame_count,
        )
        detections, obs = detect_thin_reference(
            rgb,
            depth,
            reference,
            intrinsics,
            camera,
            inspection_bounds=BOUNDS,
            reference_object_mask=nominal,
            allow_sloped_surface=True,
            config=CELL_DETECTOR_CONFIG,
        )
        obs["normals"] = surface_normals(obs["reference_xyz"], camera)
        obs["depth_sample_counts"] = counts
        obs["depth_frame_count"] = frame_count
        valid = counts[obs["surface"]]
        if not len(valid):
            continue
        # Use the larger of actual sensor uncertainty and the detector's local estimate.
        obs["noise_sigma_mm"] = max(
            sensor["depth_noise_sigma_mm"] / np.sqrt(max(1, valid.min())),
            obs["noise_sigma_mm"] * np.sqrt(frame_count / max(1, valid.min())),
        )
        excluded = np.zeros(depth.shape, bool)
        for detection in apply_review_envelope(detections, obs):
            xy = tuple(detection.pixels.T)
            excluded[xy] = True
            if detection.kind == "review":
                review.extend(obs["reference_xyz"][xy].tolist())
        count = tracker.observe(obs, index, excluded_mask=excluded)
        stem = f"{prefix}view_{index:02d}"
        Image.fromarray(rgb).save(sim.output / f"{stem}.jpg")
        np.savez_compressed(
            sim.output / f"{stem}.npz",
            depth=depth,
            reference_depth=reference,
            counts=counts,
            intrinsics=intrinsics,
            workpiece_from_camera=camera,
            surface=obs["surface"],
            sensor_frames_m=frames.astype(np.float32),
            excluded=excluded,
        )
        views.append(
            dict(
                view=index,
                angle_deg=angle,
                encoder_deg=np.rad2deg(sim.data.qpos[sim.table_qadr]),
                width=width,
                height=height,
                crop=[int(v) for v in [left, top, right, bottom]],
                observed_anchors=count,
                sigma_mm=obs["noise_sigma_mm"],
                depth_frames=frame_count,
            )
        )
    quality = tracker.report(
        sim.cell_config["planning"]["target_remaining_height_mm"],
        whole_workpiece_scan=False,
    )
    write_json(sim.output / f"{prefix}views.json", views)
    write_json(sim.output / f"{prefix}quality.json", quality)
    return quality, np.asarray(review).reshape(-1, 3)


def plan_current(sim, paths, recorded):
    options = generate_approach_candidates(
        paths,
        tool=sim.tool,
        search=sim.workpiece_package.contact_search,
        roll_candidates_deg=(recorded["selected_roll_deg"],),
        tilt_candidates_deg=(recorded["selected_tilt_group_deg"],),
        max_candidates=128,
    )
    candidate = next(
        c
        for c in options
        if np.allclose(
            c.contact_world_m,
            recorded["tool_contact_world_m"],
            rtol=0,
            atol=1e-12,
        )
    )
    planner = WorkstationAlternativePlanner(sim)
    # Try the previous cutting contact first. Other flange regions may have a
    # different tall CAD boss beside them. Keep the physical face and margin,
    # change the in-plane roll, then try the reflected face corners.
    quarter = round(candidate.roll_deg / 90) * 90
    face = np.asarray(candidate.contact_world_m) - sim.tool.contact
    trials = [(candidate.roll_deg, candidate.tilt_deg, face)]
    for side_y, side_z in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
        shifted = face * [1, side_y, side_z]
        for delta in (
            0,
            -3,
            3,
            -6,
            6,
            -9,
            9,
            -12,
            12,
            -15,
            15,
            -20,
            20,
            -30,
            30,
        ):
            for (
                tilt
            ) in sim.workpiece_package.contact_search.tilt_candidates_deg:
                trials.append((quarter + delta, tilt, shifted))
    attempts = []
    seen = set()
    for roll, tilt, offset in trials:
        contact = tuple(sim.tool.contact + offset)
        key = (roll % 360, tilt, *contact)
        if key in seen:
            continue
        seen.add(key)
        current = replace(
            candidate,
            candidate_id=len(attempts),
            roll_deg=roll % 360,
            tilt_deg=tilt,
            contact_world_m=contact,
            belt_side=int(np.sign(offset[1])),
        )
        result = evaluate_planning_alternatives(
            paths, planner, candidates=(current,)
        )
        attempts.extend(result.attempts)
        if result.plan:
            break
    return result, attempts


def survey(sim, targets, permitted, index):
    """Use all six views to find additional surfaces after the local check."""
    prefix = f"survey_{index:02d}_"
    scan = Inspection(
        sim,
        sim.seed,
        prefix=prefix,
        targets=targets,
        permitted_paths=permitted,
        targeted_rescan=True,
    )
    _, _, result = scan.scan()
    quality = result["region_reinspection"]
    write_json(sim.output / (prefix + "quality.json"), quality)
    targets, paths, association = register_scan_paths(
        targets, scan.registered_targets(), scan.paths()
    )
    write_json(sim.output / (prefix + "region_ids.json"), association)
    # IDs in a new camera scan start at 1. Preserve unique source segment IDs in the union.
    paths = [
        {**row, "segment_id": i}
        for i, row in enumerate([*permitted, *paths], 1)
    ]
    return targets, paths, quality


def execute_trace(sim, removal, path, recorded, prefix):
    """Plan one measured trace from the current fixture state and integrate it."""
    plan, attempts = plan_current(sim, [path], recorded)
    write_json(sim.output / (prefix + "approaches.json"), attempts)
    if not plan.plan:
        return {"stop_reason": "post_clocking_plan_rejected"}
    commands, admitted, checks = plan.plan
    checked = preflight(sim, commands)
    write_json(
        sim.output / (prefix + "preflight.json"),
        {**checks, "integrated_station_preflight": checked},
    )
    if not checked["passed"] or checked["contact_count"]:
        return {"stop_reason": "current_state_preflight_failed"}
    export_commands(sim.output, commands, prefix=prefix)
    write_json(sim.output / (prefix + "admitted.json"), admitted)
    result, _ = execute(
        sim,
        commands,
        "removal",
        lambda _: None,
        realtime_factor=0,
        removal=removal,
        prefix=prefix,
    )
    receipt = {
        "region": path["detection_id"],
        "source_segment_id": path["regrind"]["source_segment_id"],
        "executed_segments": len(admitted),
        "motion_file": prefix + "execution.json",
        "minimum_clamp_belt_mm": checks["planning_alternative_geometry"][
            "minimum_clamp_belt_clearance_mm"
        ],
        **{
            key: result[key]
            for key in (
                "simulation_steps",
                "simulated_seconds",
                "unexpected_contact_count",
                "surface_tracking_p95_mm",
                "contact_duration_s",
                "stock_engagement_duration_s",
                "interrupted",
                "last_phase",
            )
        },
    }
    safe = (
        not result["interrupted"]
        and result["last_phase"] == "home"
        and result["unexpected_contact_count"] == 0
        and result["surface_tracking_p95_mm"] is not None
        and result["surface_tracking_p95_mm"]
        < sim.cell_config["planning"]["tracking_p95_limit_mm"]
        and result["tracking_trace_p95_mm"] is not None
        and result["tracking_trace_p95_mm"]
        < sim.cell_config["planning"]["tracking_p95_limit_mm"]
        and sim.data.eq_active[sim.fixture_weld]
        and not sim.data.eq_active[sim.gripper_weld]
    )
    return {
        "execution": receipt,
        "stop_reason": None if safe else "motion_or_fixture_hold",
    }


def run(output, *, whole_part, fixture_plan=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    setup = "clock_90_simulation"
    case = read(CASE_INPUT)
    permitted = case["permitted_paths"]
    targets = case["registered_targets"]
    candidate = case["initial_approach"]
    profile_source = ROOT / case["profile_source"]
    casting_profile = {**read(profile_source), **case["profile_overrides"]}
    package = load_workpiece_package(case["workpiece"])
    rows = case["followup_operations"]
    if fixture_plan:
        recipe = read(fixture_plan)
        rows = recipe["operations"]
        package = load_workpiece_package(
            package.workpiece_id,
            package_path=fixture_plan.parent / recipe["package"],
        )
    elif whole_part:
        declaration = read(package.path)
        declaration["grasp_setups"].extend(case["additional_simulation_grasps"])
        package_path = output / "simulation_workpiece.json"
        write_json(package_path, declaration)
        package = load_workpiece_package(
            package.workpiece_id, package_path=package_path
        )
    operations = {row["source_segment_id"]: row for row in rows}
    summary = dict(
        seed=case["seed"],
        workpiece=package.workpiece_id,
        case="casting_interrupted",
        scope="whole_workpiece_survey"
        if whole_part
        else "registered_local_trace",
        whole_part_requested=whole_part,
        observed_input=str(CASE_INPUT.relative_to(ROOT)),
        truth_used_for_control=False,
        plant_rate_mm_s=RATE_MM_S,
        grasp_setup=setup,
        fixture_plan=str(fixture_plan) if fixture_plan else None,
        checkpoint=None,
        machining_checkpoints=[],
        passes=[],
        local_targets_verified=False,
        whole_workpiece_observational_release=False,
        enterprise_measurement=False,
    )
    sim = Workstation(
        output,
        seed=case["seed"],
        case="casting_interrupted",
        casting_profile=casting_profile,
        workpiece_package=package,
    )
    try:
        sim.model.vis.global_.offwidth = 3200
        sim.model.vis.global_.offheight = 2400
        inputs = [Path(__file__), CASE_INPUT, profile_source, package.path]
        if fixture_plan:
            inputs.append(fixture_plan)
        write_json(
            output / "source_hashes.json",
            {
                **source_hashes(),
                **{
                    str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in inputs
                },
            },
        )
        inspection = Inspection(sim, sim.seed)
        begin = float(sim.data.time)
        inspection.rotate(90)
        before = sim.data.qpos.copy()
        checkpoint = sim.activate_grasp_setup(setup)
        if not np.array_equal(before, sim.data.qpos):
            raise RuntimeError(
                "Grasp activation changed integrated joint coordinates"
            )
        checkpoint["clocking_simulated_s"] = float(sim.data.time) - begin
        summary["checkpoint"] = checkpoint
        write_json(output / "summary.json", summary)
        removal = GeometricRemoval(sim, rate_mm_s=RATE_MM_S)
        original_count = len(targets)
        max_passes = sim.cell_config["planning"]["max_reinspection_passes"]
        for index in range(max_passes + 1):
            prefix = f"inspection_{index:02d}_"
            quality, review = acquire(sim, targets, inspection, prefix, index)
            summary["last_observation"] = prefix + "quality.json"
            print(
                f"inspection {index}: verified={quality['verified']}, positive={quality['needs_rework']}, upper={[row['upper_peak_mm'] for row in quality['regions']]}",
                flush=True,
            )
            summary["local_targets_verified"] = (
                all(
                    row["status"] == "verified"
                    for row in quality["regions"][:original_count]
                )
                and not quality["invalid_observations"]
            )
            if (
                quality["verified"] == len(targets)
                and not quality["invalid_observations"]
            ):
                previous_count = len(targets)
                targets, permitted, whole = survey(
                    sim, targets, permitted, index
                )
                summary["whole_workpiece_observational_release"] = whole[
                    "observational_release"
                ]
                summary["whole_survey"] = f"survey_{index:02d}_quality.json"
                summary["whole_independent_signals"] = whole[
                    "independent_geometric_signals"
                ]
                if whole["observational_release"]:
                    summary["stop_reason"] = (
                        "whole_workpiece_observational_release"
                    )
                    break
                if (
                    not whole_part
                    or previous_count == len(targets)
                    or index == max_passes
                ):
                    summary["stop_reason"] = "whole_survey_requires_followup"
                    break
                write_json(
                    output / (prefix + "extended_targets.json"),
                    [
                        {
                            **target,
                            "points": np.asarray(target["points"]).tolist(),
                            "normals": np.asarray(target["normals"]).tolist(),
                        }
                        for target in targets
                    ],
                )
                write_json(
                    output / (prefix + "extended_sources.json"), permitted
                )
                prefix = f"extended_{index:02d}_"
                quality, review = acquire(
                    sim, targets, inspection, prefix, index + max_passes + 1
                )
                summary["last_observation"] = prefix + "quality.json"
            if index == max_passes:
                summary["stop_reason"] = "pass_budget_exhausted"
                break
            paths, support = regrind_paths(
                targets, quality, permitted, rate_mm_s=RATE_MM_S
            )
            paths, blocked = exclude_review_footprint(
                paths, review, sim.tool.footprint_radius
            )
            write_json(
                output / (prefix + "mapping.json"),
                {**support, "review_blocked": blocked},
            )
            if not paths or support["unmapped_anchors"] or blocked:
                summary["stop_reason"] = (
                    "review_footprint" if blocked else support["reason"]
                )
                break
            order = {source: rank for rank, source in enumerate(operations)}
            paths.sort(
                key=lambda row: order.get(
                    row["regrind"]["source_segment_id"], len(order)
                )
            )
            for operation, path in enumerate(paths):
                stem = f"pass_{index:02d}_operation_{operation:02d}_"
                if operation:
                    # A wide belt can remove stock from a neighbouring trace in the same
                    # round. Read the remaining source again before commanding its cut.
                    current, protected = acquire(
                        sim,
                        targets,
                        inspection,
                        stem,
                        100 * (index + 1) + operation,
                    )
                    summary["last_observation"] = stem + "quality.json"
                    remaining, evidence = regrind_paths(
                        targets, current, permitted, rate_mm_s=RATE_MM_S
                    )
                    remaining, held = exclude_review_footprint(
                        remaining, protected, sim.tool.footprint_radius
                    )
                    write_json(
                        output / (stem + "mapping.json"),
                        {**evidence, "review_blocked": held},
                    )
                    if (
                        held
                        or evidence["unmapped_anchors"]
                        or not current["automatic_regrind_allowed"]
                        or current["uncertain"]
                        or current["insufficient"]
                    ):
                        summary["stop_reason"] = (
                            "new_measurements_hold_remaining_trace"
                        )
                        break
                    source = path["regrind"]["source_segment_id"]
                    matches = [
                        row
                        for row in remaining
                        if row["regrind"]["source_segment_id"] == source
                    ]
                    if not matches:
                        continue
                    if len(matches) != 1:
                        summary["stop_reason"] = (
                            "remaining_trace_changed_topology"
                        )
                        break
                    path = matches[0]
                source = path["regrind"]["source_segment_id"]
                hint = operations.get(source, {})
                inspection.rotate(hint.get("angle_deg", 90))
                checkpoint = sim.activate_grasp_setup(hint.get("setup", setup))
                summary["machining_checkpoints"].append(
                    {
                        "round": index,
                        "source_segment_id": source,
                        **checkpoint,
                    }
                )
                outcome = execute_trace(
                    sim, removal, path, hint.get("approach", candidate), stem
                )
                if "execution" in outcome:
                    summary["passes"].append(
                        {
                            "index": index,
                            "operation": operation,
                            **outcome["execution"],
                        }
                    )
                write_json(output / "summary.json", summary)
                if outcome.get("stop_reason"):
                    summary["stop_reason"] = outcome["stop_reason"]
                    break
            if "stop_reason" in summary:
                break
        write_json(output / "summary.json", summary)
        print(
            json.dumps(
                {
                    k: v
                    for k, v in summary.items()
                    if k not in ("checkpoint", "targets", "paths")
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return summary
    finally:
        sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--fixture-plan",
        type=Path,
        help="Use recorded source-specific fixture and belt poses as candidates for fresh preflight",
    )
    parser.add_argument(
        "--whole-part",
        action="store_true",
        help="Use the remaining pass budget on additional confirmed regions in the six-view survey",
    )
    args = parser.parse_args()
    # This runner acquires the repository lock internally; queue behind another station run.
    with (BASE / "mujoco.lock").open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        run(
            args.output,
            whole_part=args.whole_part,
            fixture_plan=args.fixture_plan,
        )
