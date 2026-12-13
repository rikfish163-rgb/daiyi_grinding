"""Freeze sensor-only discovery, score afterwards, and run isolated CAD trials.

Use ``python -m daiyi_grinding.company_discovery_run --help``. Simulation owns
the shared MuJoCo lock internally for acquisition, model creation and motion;
do not wrap this entry point in another lock of the same file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from .company_discovery import (
    CONFIG,
    SensorView,
    discover,
    freeze_prediction,
)
from .company_station_packages import RUN_ROOT
from .workpiece_packages import load_workpiece_package
from .workstation_receipts import check_station_motion

DISCOVERY_ROOT = RUN_ROOT / "discovery"


def _save(path, value):
    Path(path).write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda item: item.tolist(),
        )
        + "\n",
        encoding="utf-8",
    )


def _reference(path):
    path = Path(path).resolve()
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _package_at(path):
    path = Path(path)
    identity = json.loads(path.read_text())["workpiece_id"]
    return load_workpiece_package(identity, package_path=path)


def _new_output(output):
    output = Path(output).resolve()
    if output == DISCOVERY_ROOT.resolve() or not output.is_relative_to(
        DISCOVERY_ROOT.resolve()
    ):
        raise ValueError(
            "Discovery experiments require a new discovery subdirectory"
        )
    output.mkdir(parents=True, exist_ok=False)
    return output


def _snapshot_sources(output):
    """Keep the exact discovery and shared station code used by a trial."""
    source = Path(__file__).parent
    snapshot = output / "source_snapshot"
    snapshot.mkdir()
    modules = (
        "company_discovery",
        "company_discovery_run",
        "company_station",
        "company_station_process",
        "company_station_packages",
        "cad021_validation",
        "workpiece_packages",
        "workstation_model",
        "workstation_motion",
        "workstation_planning",
        "workstation_quality",
        "workstation_receipts",
        "workstation_regrind",
        "workstation_inspection",
        "thin_reference",
        "workstation_tooling",
        "perception",
    )
    rows = []
    for name in modules:
        path = source / f"{name}.py"
        target = snapshot / path.name
        shutil.copy2(path, target)
        rows.append(
            {"source": _reference(path), "snapshot": _reference(target)}
        )
    _save(snapshot / "manifest.json", rows)


def load_frozen_prediction(path):
    """Verify prediction bytes before the separate scoring stage opens truth."""
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if path.with_suffix(".sha256").read_text().strip() != digest:
        raise ValueError("Frozen prediction digest mismatch")
    return json.loads(path.read_text()), digest


def score_frozen_prediction(path, truth_directory, *, case, prefix):
    """Load synthetic region truth only after verifying an existing forecast.

    Before-grind matching uses the synthetic stock footprint. After-grind
    results report observed signals and the separately recorded station quality;
    the initial stock dimensions cannot label the removed geometry as positive.
    """
    prediction, digest = load_frozen_prediction(path)
    truth_directory = Path(truth_directory)
    truth_path = truth_directory / "synthetic_process_input.json"
    score = {
        "prediction_sha256": digest,
        "truth_loaded_after_prediction_frozen": True,
        "prediction_candidate_count": len(prediction["candidates"]),
        "prediction_path_count": len(prediction["paths"]),
        "held_candidates": [
            {"id": row["id"], "reason": row["hold_reason"]}
            for row in prediction["candidates"]
            if row["hold_reason"]
        ],
        "missing_surface_pixels": prediction["missing_surface_pixels"],
    }
    if case == "normal":
        score.update(
            expected_positive_regions=0,
            false_positive_regions=len(prediction["candidates"]),
            false_positive_paths=len(prediction["paths"]),
            true_positive_regions=0,
            missed_regions=0,
        )
    elif prefix == "before_":
        truth = json.loads(truth_path.read_text())
        center = np.mean(truth["nominal_xyz"], axis=0)
        distances = [
            float(np.linalg.norm(np.array(row["center_m"]) - center) * 1000)
            for row in prediction["candidates"]
        ]
        matches = [
            i
            for i, distance in enumerate(distances)
            if distance
            <= truth["footprint_radius_mm"] + CONFIG.support_match_mm
        ]
        closest = min(matches, key=distances.__getitem__) if matches else None
        matched_id = (
            prediction["candidates"][closest]["id"]
            if closest is not None
            else None
        )
        actionable = any(
            row["discovery_id"] == matched_id for row in prediction["paths"]
        )
        score.update(
            truth_source=_reference(truth_path),
            expected_positive_regions=1,
            true_positive_regions=int(closest is not None),
            false_positive_regions=len(prediction["candidates"])
            - int(closest is not None),
            missed_regions=int(closest is None),
            matched_region_has_local_path=actionable,
            discovered_but_not_admitted=int(
                closest is not None and not actionable
            ),
            center_error_mm=distances[closest] if closest is not None else None,
            truth_center_m=center.tolist(),
        )
    else:
        score["postgrind_pixel_truth_available"] = False
    quality_path = truth_directory / f"{prefix}quality.json"
    if quality_path.exists():
        quality = json.loads(quality_path.read_text())
        score["independent_station_quality"] = {
            key: quality[key]
            for key in (
                "verified",
                "needs_rework",
                "uncertain",
                "insufficient",
                "observational_release",
            )
        }
        score["station_quality_source"] = _reference(quality_path)
    return score


def run_offline(output, station_directories):
    """Predict every complete saved six-view set, then open scoring truth."""
    output = _new_output(output)
    _snapshot_sources(output)
    runs = []
    incomplete = []
    for station in map(Path, station_directories):
        package_files = list((station / "package").glob("wp_*.json"))
        if not package_files and (station / "inputs.json").is_file():
            package_files = [
                Path(
                    json.loads((station / "inputs.json").read_text())[
                        "package"
                    ]["package_path"]
                )
            ]
        if len(package_files) != 1:
            incomplete.append(
                {"station": str(station), "reason": "no_unique_package"}
            )
            continue
        package = _package_at(package_files[0])
        for case in ("normal", "process"):
            for prefix in (
                ("before_",)
                if case == "normal"
                else ("before_", "after_00_", "after_01_", "after_02_")
            ):
                files = sorted(
                    (station / case).glob(f"{prefix}view_*_observation.npz")
                )
                if len(files) != 6:
                    incomplete.append(
                        {
                            "station": str(station),
                            "case": case,
                            "prefix": prefix,
                            "views": len(files),
                        }
                    )
                    continue
                started = time.perf_counter()
                views = [SensorView.load(path) for path in files]
                prediction = discover(
                    views,
                    coordinate_frame=package.coordinate_frame,
                    material_allowance_mm=package.cell.config["planning"][
                        "material_allowance_mm"
                    ],
                )
                name = f"{station.name}_{case}_{prefix.rstrip('_')}"
                path = output / f"{name}.json"
                digest = freeze_prediction(path, prediction)
                runs.append(
                    {
                        "name": name,
                        "case": case,
                        "prefix": prefix,
                        "station": str(station.resolve()),
                        "prediction": str(path),
                        "prediction_sha256": digest,
                        "sensor_inputs": [
                            str(path.resolve()) for path in files
                        ],
                        "prediction_seconds": time.perf_counter() - started,
                    }
                )
                print(
                    json.dumps(
                        {
                            "frozen": name,
                            "candidates": len(prediction["candidates"]),
                            "paths": len(prediction["paths"]),
                        }
                    ),
                    flush=True,
                )
                del views, prediction
    # This file commits the entire forecast inventory before loading any labels.
    _save(
        output / "frozen_inventory.json",
        {"runs": runs, "incomplete": incomplete},
    )
    for row in runs:
        row["score"] = score_frozen_prediction(
            row["prediction"],
            Path(row["station"]) / row["case"],
            case=row["case"],
            prefix=row["prefix"],
        )
    summary = {
        "scope": "photo_approximation_research_rgbd_not_enterprise_samples",
        "thresholds_shared_across_samples": True,
        "training_or_threshold_fit_performed": False,
        "runs": runs,
        "incomplete": incomplete,
        "detector_source": _reference(
            Path(__file__).with_name("company_discovery.py")
        ),
        "runner_source": _reference(__file__),
    }
    _save(output / "summary.json", summary)
    return summary


def acquire_discovery_views(sim, *, seed, prefix):
    """Acquire whole images independently of process candidate locations.

    Ideal depth remains local to the sensor noise simulator. Only the normal
    CAD segmentation supplies the available-reference mask; stock segment IDs
    and all synthetic parameters are excluded from the exported observation.
    Caller owns the shared MuJoCo lock.
    """
    from .workstation_inspection import (
        MAX_REINSPECTION_DEPTH_FRAMES,
        Inspection,
        sample_depth,
    )

    rotation = Inspection(sim, seed)
    sensor = sim.cell_config["camera"]
    width, height = sensor["width"], sensor["height"]
    views, receipts = [], []
    for index, angle in enumerate(sim.cell_config["turntable"]["angles_deg"]):
        rotation.rotate(angle)
        rgb = sim.render(width=width, height=height)
        ideal = sim.render(width=width, height=height, mode="depth")
        reference = sim.render(
            width=width, height=height, mode="depth", reference=True
        )
        nominal_labels = sim.render(
            width=width, height=height, mode="segmentation", reference=True
        )
        k, t = sim.camera_info(width=width, height=height)
        acquisition_seed = seed + 15191 + index * 991
        depth, _, _ = sample_depth(
            ideal,
            np.random.default_rng(acquisition_seed),
            sensor["depth_noise_sigma_mm"] / 1000,
            sensor["dropout_probability"],
            MAX_REINSPECTION_DEPTH_FRAMES,
        )
        fields = {
            "rgb": rgb,
            "depth": depth.astype(np.float32),
            "reference_depth": reference,
            "surface": nominal_labels[..., 0] == sim.model.geom("wp_0").id,
            "K": k,
            "T_workpiece_camera": t,
        }
        path = sim.output / f"{prefix}view_{index:02d}_sensor.npz"
        np.savez_compressed(path, **fields)
        views.append(SensorView.from_fields(fields))
        receipts.append(
            {
                "view": index,
                "encoder_angle_deg": float(
                    np.rad2deg(sim.data.qpos[sim.table_qadr])
                ),
                "acquisition_seed": acquisition_seed,
                "sensor": _reference(path),
            }
        )
    rotation.rotate(360)
    _save(sim.output / f"{prefix}acquisition.json", receipts)
    return views


def audit_predicted_roots(package, prediction):
    """Check dense traces and 1 mm root neighbourhoods on actual normal CAD.

    This is a geometry admission check after forecast freezing. Failed traces
    are held, never moved to a synthetic operation region or another face.
    The belt's complete geometry is checked later by unchanged build_plan.
    """
    import trimesh

    from .company_station_process import surface_basis, surface_heights

    mesh = trimesh.load_mesh(package.mesh_path, process=True)
    rows = []
    for path in prediction["paths"]:
        points, normal = np.array(path["nominal_xyz"]), np.array(path["normal"])
        dense = []
        for a, b in zip(points[:-1], points[1:]):
            count = max(1, int(np.ceil(np.linalg.norm(b - a) / 0.0002)))
            dense.extend(
                a + (b - a) * t
                for t in np.linspace(0, 1, count, endpoint=False)
            )
        dense = np.array([*dense, points[-1]])
        basis = surface_basis(normal)
        projected = dense @ basis
        angles = np.linspace(0, 2 * np.pi, 33)[:-1]
        offsets = (
            CONFIG.edge_margin_mm / 1000 * np.c_[np.cos(angles), np.sin(angles)]
        )
        ring = projected[:, None, :2] + offsets
        expected = np.repeat(projected[:, 2], len(offsets))
        heights = surface_heights(mesh, ring.reshape(-1, 2), normal)
        _, distances, faces = trimesh.proximity.closest_point_naive(mesh, dense)
        passed = bool(
            np.isfinite(heights).all()
            and np.allclose(heights, expected, atol=0.00005, rtol=0)
            and distances.max() <= 0.00005
            and (mesh.face_normals[faces] @ normal).min()
            >= CONFIG.normal_cosine
        )
        rows.append(
            {
                "segment_id": path["segment_id"],
                "passed": passed,
                "maximum_root_distance_mm": float(distances.max() * 1000),
                "root_ring_support_fraction": float(
                    np.isfinite(heights).mean()
                ),
                "minimum_cad_normal_cosine": float(
                    (mesh.face_normals[faces] @ normal).min()
                ),
            }
        )
    return {
        "passed": bool(rows) and all(row["passed"] for row in rows),
        "rows": rows,
        "normal_cad_source": _reference(package.mesh_path),
        "root_margin_mm": CONFIG.edge_margin_mm,
        "full_tool_geometry_requires_motion_preflight": True,
    }


def run_preflight(output, package_path, prediction_path):
    """Plan frozen sensor predictions on the matching unchanged CAD/tooling.

    This creates the same package's nominal plant, checks every contact and
    connecting motion in scratch state, and integrates no grinding motion.
    """
    from .cad021_validation import CPU_ENVIRONMENT, mujoco_lock
    from .company_station import audit_geometry
    from .company_station_process import nominal_chart
    from .workstation_model import Workstation
    from .workstation_planning import build_plan

    for key, expected in CPU_ENVIRONMENT.items():
        if os.environ.get(key) != expected:
            raise RuntimeError(f"Expected {key}={expected}")
    output = _new_output(output)
    _snapshot_sources(output)
    prediction, digest = load_frozen_prediction(prediction_path)
    package = _package_at(package_path)
    if prediction["coordinate_frame"] != package.coordinate_frame:
        raise ValueError("Frozen prediction and CAD package identities differ")
    result = {
        "package": package.summary(),
        "prediction_sha256": digest,
        "prediction_path": str(Path(prediction_path).resolve()),
        "truth_used_for_control": False,
        "physical_controller_used": False,
        "scope": "nominal_same_cad_tooling_preflight_only",
        "integrated_steps": 0,
    }
    if not prediction["paths"]:
        result["stop_reason"] = "no_discovered_path_to_admit"
        _save(output / "result.json", result)
        return result
    roots = audit_predicted_roots(package, prediction)
    result["root_admission"] = roots
    if not roots["passed"]:
        result["stop_reason"] = "predicted_root_admission_blocked"
        _save(output / "result.json", result)
        return result
    with mujoco_lock():
        sim = Workstation(
            output / "model", case="normal", workpiece_package=package
        )
        try:
            _save(
                output / "cad_tooling_audit.json",
                audit_geometry(sim, nominal_chart(package)),
            )
            state = sim.data.qpos.copy()
            commands, admitted, checked = build_plan(sim, prediction["paths"])
            if not np.array_equal(state, sim.data.qpos):
                raise RuntimeError(
                    "Discovery preflight changed integrated state"
                )
            _save(output / "commands.json", commands)
            _save(output / "admitted_paths.json", admitted)
            _save(output / "preflight.json", checked)
            result.update(
                admitted_paths=len(admitted),
                preflight=checked,
                integrated_state_unchanged=True,
                stop_reason="preflight_passed"
                if admitted
                and checked["all_paths_passed"]
                and not checked["contact_count"]
                else "motion_preflight_blocked",
            )
        finally:
            sim.close()
    _save(output / "result.json", result)
    return result


def run_simulation(
    output,
    package_path,
    *,
    case="process",
    seed=20261202,
    rate_mm_s=0.009,
    center_offset_m=None,
):
    """Replace supplied nominal candidate paths with a frozen full-image forecast.

    The nominal chart is used only to instantiate/audit the isolated simulated
    plant. Detection, path locations and the fresh registered targets come from
    the sensor whitelist. New scans retain those discovered targets through all
    bounded same-part passes. Physical robot commands are never issued.
    """
    from .cad021_validation import (
        CPU_ENVIRONMENT,
        RecordedRemoval,
        mujoco_lock,
        observed_change,
        scan_021,
    )
    from .company_station import audit_geometry
    from .company_station_process import nominal_chart, process_input
    from .workstation_model import Workstation
    from .workstation_motion import execute
    from .workstation_planning import build_plan
    from .workstation_regrind import regrind_paths

    for key, expected in CPU_ENVIRONMENT.items():
        if os.environ.get(key) != expected:
            raise RuntimeError(f"Expected {key}={expected}")
    if (
        case not in {"normal", "process"}
        or not np.isfinite(rate_mm_s)
        or rate_mm_s <= 0
    ):
        raise ValueError("Invalid discovery simulation case/rate")
    output = _new_output(output)
    _snapshot_sources(output)
    package = _package_at(package_path)
    result = {
        "scope": "photo_approximation_research_simulation",
        "case": case,
        "physical_controller_used": False,
        "enterprise_acceptance_passed": False,
        "truth_used_for_control": False,
        "nominal_candidates_used_for_control": False,
        "package": package.summary(),
        "executions": [],
        "seed": seed,
        "rate_mm_s": rate_mm_s,
        "detector_source": _reference(
            Path(__file__).with_name("company_discovery.py")
        ),
        "runner_source": _reference(__file__),
    }
    sim, removal = None, None
    stage = "plant_setup"
    with mujoco_lock():
        try:
            chart = nominal_chart(package)
            plant = process_input(package, chart)
            if center_offset_m is not None:
                offset = np.asarray(center_offset_m, float)
                if (
                    offset.shape != (3,)
                    or not np.isfinite(offset).all()
                    or abs(np.dot(offset, plant["normal"])) > 1e-9
                ):
                    raise ValueError(
                        "Synthetic position control must be a finite tangent offset"
                    )
                plant["nominal_xyz"] = (
                    np.array(plant["nominal_xyz"]) + offset
                ).tolist()
            # Hidden plant inputs are persisted separately for later scoring.
            _save(output / "synthetic_process_input.json", plant)
            stage = "model_creation"
            sim = Workstation(
                output / "same_part",
                seed=seed,
                case="normal"
                if case == "normal"
                else "company_station_process",
                workpiece_package=package,
                casting_profile=plant,
            )
            stage = "cad_tooling_audit"
            _save(output / "cad_tooling_audit.json", audit_geometry(sim, chart))
            stage = "whole_image_acquisition"
            views = acquire_discovery_views(
                sim, seed=seed, prefix="discovery_before_"
            )
            stage = "sensor_only_prediction"
            prediction = discover(
                views,
                coordinate_frame=package.coordinate_frame,
                material_allowance_mm=sim.cell_config["planning"][
                    "material_allowance_mm"
                ],
            )
            digest = freeze_prediction(output / "prediction.json", prediction)
            result["prediction_sha256"] = digest
            result["predicted_paths"] = len(prediction["paths"])
            result["discovery_holds"] = [
                {"id": row["id"], "reason": row["hold_reason"]}
                for row in prediction["candidates"]
                if row["hold_reason"]
            ]
            del views
            if not prediction["paths"]:
                result["stop_reason"] = (
                    "normal_control_no_machining"
                    if not prediction["candidates"] and case == "normal"
                    else "no_admissible_discovery"
                )
                result["normal_control_passed"] = (
                    case == "normal"
                    and not prediction["candidates"]
                    and not prediction["negative_components"]
                    and not prediction["missing_surface_pixels"]
                    and not prediction["coverage_hold"]
                    and not prediction["reference_bias_hold"]
                )
                result["global_workpiece_release"] = False
                return result
            stage = "predicted_root_admission"
            roots = audit_predicted_roots(package, prediction)
            _save(output / "predicted_root_admission.json", roots)
            if not roots["passed"]:
                result["stop_reason"] = "predicted_root_admission_blocked"
                return result
            targets, sources = prediction["targets"], prediction["paths"]
            _save(output / "discovered_registered_targets.json", targets)
            stage = "fresh_discovered_anchor_confirmation"
            before, _ = scan_021(
                sim, targets, seed=seed + 1000003, prefix="before_"
            )
            result["initial_quality"] = before
            quality = before
            maximum = sim.cell_config["planning"]["max_reinspection_passes"]
            result["maximum_regrinds"] = maximum
            for index in range(maximum + 1):
                if quality["observational_release"]:
                    result["stop_reason"] = (
                        "discovered_regions_observationally_verified"
                    )
                    break
                paths, selection = regrind_paths(
                    targets,
                    quality,
                    sources,
                    start_segment_id=1 + index * 10,
                    rate_mm_s=rate_mm_s if index else None,
                )
                _save(output / f"round_{index:02d}_selection.json", selection)
                _save(output / f"round_{index:02d}_selected_paths.json", paths)
                if not paths or selection["unmapped_anchors"]:
                    result["stop_reason"] = selection["reason"]
                    break
                stage = f"round_{index:02d}_planning"
                state = sim.data.qpos.copy()
                commands, admitted, checked = build_plan(sim, paths)
                if not np.array_equal(state, sim.data.qpos):
                    raise RuntimeError(
                        "Discovery planning changed integrated state"
                    )
                _save(output / f"round_{index:02d}_preflight.json", checked)
                _save(output / f"round_{index:02d}_commands.json", commands)
                _save(
                    output / f"round_{index:02d}_admitted_paths.json", admitted
                )
                if (
                    not admitted
                    or not checked["all_paths_passed"]
                    or checked["contact_count"]
                ):
                    result["stop_reason"] = "motion_preflight_blocked"
                    result["blocked_preflight"] = checked
                    break
                stage = f"round_{index:02d}_integration"
                if removal is None:
                    removal = RecordedRemoval(sim, rate_mm_s)
                sweep = []

                def record_sweep(segment_id, phase, pose, duration_s):
                    sweep.append(
                        (
                            float(sim.data.time),
                            segment_id,
                            phase,
                            pose.copy(),
                            duration_s,
                        )
                    )

                feedback, removal = execute(
                    sim,
                    commands,
                    "removal",
                    lambda state: None,
                    realtime_factor=0,
                    removal=removal,
                    prefix=f"round_{index:02d}_",
                    record_sweep=record_sweep,
                )
                sweep_path = output / f"round_{index:02d}_record_sweep.npz"
                np.savez_compressed(
                    sweep_path,
                    simulation_time_s=np.array([row[0] for row in sweep]),
                    segment_id=np.array(
                        [row[1] for row in sweep], dtype=np.int32
                    ),
                    phase=np.array([row[2] for row in sweep]),
                    T_world_workpiece=np.array(
                        [row[3] for row in sweep]
                    ).reshape(-1, 4, 4),
                    duration_s=np.array([row[4] for row in sweep]),
                    coordinate_frame=package.coordinate_frame,
                    actual_integrated_poses=True,
                )
                execution = {
                    "round": index,
                    "preflight": checked,
                    "execution": feedback,
                    "record_sweep": _reference(sweep_path),
                    "record_sweep_samples": len(sweep),
                }
                result["executions"].append(execution)
                _save(output / "engagements.json", removal.engagements)
                execution["motion_verification"] = check_station_motion(
                    sim, feedback
                )
                if not execution["motion_verification"]["passed"]:
                    result["stop_reason"] = "integrated_motion_gate_failed"
                    break
                stage = f"round_{index:02d}_independent_reinspection"
                quality, _ = scan_021(
                    sim,
                    targets,
                    seed=seed + (index + 2) * 1000003,
                    prefix=f"after_{index:02d}_",
                )
                execution["reinspection"] = quality
                execution["observed_change"] = observed_change(before, quality)
                # Re-run full-image discovery on newly acquired after views,
                # independently of the fixed-target quality above.
                sensor_views = [
                    SensorView.load(path)
                    for path in sorted(
                        sim.output.glob(
                            f"after_{index:02d}_view_*_observation.npz"
                        )
                    )
                ]
                after_prediction = discover(
                    sensor_views,
                    coordinate_frame=package.coordinate_frame,
                    material_allowance_mm=sim.cell_config["planning"][
                        "material_allowance_mm"
                    ],
                )
                freeze_prediction(
                    output / f"after_{index:02d}_prediction.json",
                    after_prediction,
                )
                execution["remaining_full_image_candidates"] = len(
                    after_prediction["candidates"]
                )
                execution["remaining_full_image_paths"] = len(
                    after_prediction["paths"]
                )
                del sensor_views, after_prediction
                _save(output / "result.json", result)
                print(
                    json.dumps(
                        {
                            "round": index,
                            "steps": feedback["simulation_steps"],
                            "unexpected_contacts": feedback[
                                "unexpected_contact_count"
                            ],
                            "tracking_p95_mm": feedback[
                                "surface_tracking_p95_mm"
                            ],
                            "observational_release": quality[
                                "observational_release"
                            ],
                        }
                    ),
                    flush=True,
                )
            else:
                result["stop_reason"] = (
                    "discovered_regions_observationally_verified"
                    if quality["observational_release"]
                    else "bounded_regrind_budget_exhausted"
                )
            result.update(
                final_quality=quality,
                observational_release=quality["observational_release"],
                global_workpiece_release=False,
                same_discovered_registered_points=True,
                nominal_cad_modified=False,
                simulation_steps=sum(
                    row["execution"]["simulation_steps"]
                    for row in result["executions"]
                ),
                removal=removal.summary() if removal else None,
            )
            result["simulation_motion_passed"] = bool(
                result["executions"]
            ) and all(
                row["motion_verification"]["passed"]
                for row in result["executions"]
            )
            return result
        except BaseException as error:
            result["stop_reason"] = (
                "user_cancelled"
                if isinstance(error, KeyboardInterrupt)
                else stage
            )
            result["error"] = {
                "type": type(error).__name__,
                "message": str(error),
            }
            raise
        finally:
            if sim is not None:
                _save(
                    output / "integrated_state_at_stop.json",
                    {
                        "time_s": float(sim.data.time),
                        "qpos": sim.data.qpos,
                        "qvel": sim.data.qvel,
                        "eq_active": sim.data.eq_active,
                    },
                )
                sim.close()
            _save(output / "result.json", result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    offline = sub.add_parser(
        "offline", help="freeze all saved six-view sets before scoring"
    )
    offline.add_argument("--output", required=True, type=Path)
    offline.add_argument(
        "--station-directory", required=True, action="append", type=Path
    )
    simulation = sub.add_parser(
        "simulate", help="replace nominal candidates in a same-part trial"
    )
    simulation.add_argument("--output", required=True, type=Path)
    simulation.add_argument("--package", required=True, type=Path)
    simulation.add_argument(
        "--case", choices=("normal", "process"), default="process"
    )
    simulation.add_argument("--seed", type=int, default=20261202)
    simulation.add_argument("--rate-mm-s", type=float, default=0.009)
    simulation.add_argument("--center-offset-m", type=float, nargs=3)
    preflight = sub.add_parser(
        "plan", help="admit a frozen forecast on matching CAD/tooling"
    )
    preflight.add_argument("--output", required=True, type=Path)
    preflight.add_argument("--package", required=True, type=Path)
    preflight.add_argument("--prediction", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "offline":
        run_offline(args.output, args.station_directory)
    elif args.command == "plan":
        result = run_preflight(args.output, args.package, args.prediction)
        print(
            json.dumps(
                {
                    "stop_reason": result["stop_reason"],
                    "output": str(args.output),
                }
            ),
            flush=True,
        )
    else:
        result = run_simulation(
            args.output,
            args.package,
            case=args.case,
            seed=args.seed,
            rate_mm_s=args.rate_mm_s,
            center_offset_m=args.center_offset_m,
        )
        print(
            json.dumps(
                {
                    "stop_reason": result["stop_reason"],
                    "output": str(args.output),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
