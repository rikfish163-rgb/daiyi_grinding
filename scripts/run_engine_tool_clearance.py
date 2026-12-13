"""Run the EC06/ED01A geometry proxies and save the original report separately."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from daiyi_grinding import project

BASE = project.RUNS / "enterprise_offline_20261123/tool_clearance_20261202"
SOURCES = BASE / "ec06_ed01a_01/sources"
TABLE_ROW = re.compile(
    r"^\|\s*(原始轨迹|加入关节绕行|再加抬高绕行|再加抓手自动重规划)\s*\|"
    r"\s*(\d+)\s*/\s*([\d,]+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|$",
    re.MULTILINE,
)


def original_ec06(source=SOURCES / "ec06_fetch.md"):
    """Extract only the available original run and phase counts."""
    archive = source.read_text(encoding="utf-8").replace("**", "")
    rows = [
        {
            "version": version,
            "warning_timestamps": int(warnings),
            "total_timestamps": int(total.replace(",", "")),
            "gripper_pickup": int(pickup),
            "gripper_return": int(stow),
        }
        for version, warnings, total, pickup, stow in TABLE_ROW.findall(archive)
    ]
    if len(rows) != 4:
        raise ValueError("The archived EC06 summary table is incomplete")
    latest = rows[-1]
    return {
        "file": str(source),
        "cad_file": "1002101xec06_v3.STEP",
        "original_route_available": False,
        "warning_rows": rows,
        "latest_warning_phases_available": {
            k: latest[k] for k in ("gripper_pickup", "gripper_return")
        },
        "latest_warning_timestamps_without_phase": (
            latest["warning_timestamps"]
            - latest["gripper_pickup"]
            - latest["gripper_return"]
        ),
        "original_pair_and_timestamp_available": False,
    }


def _json_dump(path, payload):
    path.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)
        + "\n",
        encoding="utf-8",
    )


class Evidence:
    """Save geometry, path keyframes, compact summaries and raw pose checks."""

    def __init__(self, stream):
        fields = (
            "scene",
            "region",
            "phase",
            "route",
            "sample",
            "progress_mm",
            "moving_xyz_mm",
            "moving_quat_xyzw",
            "pair",
            "signed_gap_mm",
            "required_gap_mm",
            "collision",
            "under_gate",
            "least_margin_pair",
            "least_margin_mm",
            "violations",
        )
        self.writer = csv.DictWriter(stream, fieldnames=fields)
        self.writer.writeheader()
        self.scenes = {}
        self.sweeps = []

    def save_scene(self, name, scene, frame, **metadata):
        self.scenes[name] = {
            "frame": frame,
            **metadata,
            "moving": [asdict(s) for s in scene.moving],
            "fixed": [asdict(s) for s in scene.fixed],
        }

    def write(self, scene, region, phase, route, poses, measured, **metadata):
        context = {
            "scene": scene,
            "region": region,
            "phase": phase,
            "route": route,
        }
        self.sweeps.append(
            {
                **context,
                **metadata,
                "keyframes": [asdict(p) for p in poses],
                **{k: v for k, v in measured.items() if k != "samples"},
            }
        )
        for sample in measured["samples"]:
            row = {**context, **sample}
            for key, value in row.items():
                if isinstance(value, (list, tuple)):
                    row[key] = json.dumps(value, separators=(",", ":"))
            self.writer.writerow(row)


def _ec06_work(evidence, *, replan_rack=False):
    from daiyi_grinding.engine_tool_clearance import (
        ec06_indexing,
        ec06_rack,
        ec06_worksteps,
        repair_transfer,
    )

    def transfers(scene_name, region, phase, scene, poses, normal):
        direct, before, repaired, attempts = repair_transfer(
            scene, *poses, normal
        )
        if repaired is None:
            evidence.write(
                scene_name,
                region,
                phase,
                "direct",
                direct,
                before,
                repair_outcome="no_admissible_transfer",
                endpoint_below_gate=any(
                    before["samples"][i]["under_gate"] for i in (0, -1)
                ),
                candidate_attempts=attempts,
            )
            return
        after = (
            before
            if direct == repaired
            else scene.audit(repaired, keep_samples=True)
        )
        evidence.write(scene_name, region, phase, "direct", direct, before)
        evidence.write(
            scene_name,
            region,
            phase,
            "replanned",
            repaired,
            after,
            repair_outcome="kept_clear_transfer"
            if repaired == direct
            else "detour_selected",
            candidate_attempts=attempts,
        )

    for workstep in ec06_worksteps():
        route, step, scene = (workstep[k] for k in ("route", "step", "scene"))
        name = f"EC06_{route}_{step}"
        evidence.save_scene(
            name,
            scene,
            "workpiece_local_uvw" if route == "A2" else "fixed_tool_local_uvw",
            process=route,
            workstep=step,
            disc_diameter_mm=workstep["disc_diameter_mm"],
            disc_thickness_mm=workstep["disc_thickness_mm"],
        )
        for stroke in workstep["strokes"]:
            region = stroke["region"]
            transfers(
                name,
                region,
                "entry",
                scene,
                stroke["entry"],
                workstep["outward"],
            )
            poses = stroke["process"]
            # Keep the complete precontact and process paths unchanged.
            for phase, start, end in zip(
                ("approach", "preview", "retract"), poses, poses[1:]
            ):
                measured = scene.audit(
                    (start, end),
                    precontact_pairs=workstep["precontact_pairs"],
                    keep_samples=True,
                )
                evidence.write(
                    name, region, phase, "common", (start, end), measured
                )
            transfers(
                name, region, "exit", scene, stroke["exit"], workstep["outward"]
            )

    for loaded in (False, True):
        name = "EC06_rack_loaded" if loaded else "EC06_rack_empty"
        scene, (outside, predock, seat) = ec06_rack(
            loaded, replan_rack=replan_rack
        )
        evidence.save_scene(name, scene, "rack_local_uvw", carried=loaded)
        # The measured gripper state changes only at the seat. The mating
        # interface itself is outside the proxy model.
        for event, connector, local in (
            ("pickup", (predock, outside), (seat, predock))
            if loaded
            else ("pickup", (outside, predock), (predock, seat)),
            ("return", (outside, predock), (predock, seat))
            if loaded
            else ("return", (predock, outside), (seat, predock)),
        ):
            transfers(name, None, event + "_connector", scene, connector, 1)
            measured = scene.audit(local, keep_samples=True)
            evidence.write(
                name, None, event + "_dock", "common", local, measured
            )

    scene, poses = ec06_indexing()
    evidence.save_scene(
        "EC06_indexing", scene, "indexed_station_proxy_uvw", inset_mm=100
    )
    evidence.write(
        "EC06_indexing",
        None,
        "table_index",
        "common",
        poses,
        scene.audit(poses, keep_samples=True),
        angular_travel_deg=300,
    )


def _ed01a_work(evidence):
    from daiyi_grinding.engine_tool_clearance import (
        ed01a_endpoints,
        ed01a_scene,
        initial_spiral,
        lifted_transfer,
    )

    scene = ed01a_scene(ribs=True)
    evidence.save_scene(
        "ED01A",
        scene,
        "workpiece_local_uvw",
        disc_diameter_mm=80,
        disc_thickness_mm=3,
        reference_step_face_index=42,
    )
    for nominal_gap in (8, 14):
        start, end = ed01a_endpoints(nominal_gap)
        spiral, parameters = initial_spiral(start, end)
        for route, poses, metadata in (
            ("initial_archimedean", spiral, {"spiral": parameters}),
            (
                "archived_lift_10_recipe",
                lifted_transfer(start, end, (0, 0, 10)),
                {},
            ),
            (
                "archived_lift_30_recipe",
                lifted_transfer(start, end, (0, 0, 30)),
                {},
            ),
            ("straight_control", (start, end), {}),
        ):
            evidence.write(
                "ED01A",
                nominal_gap,
                "bypass",
                route,
                poses,
                scene.audit(poses, keep_samples=True),
                **metadata,
            )

    # Retain the 3 mm break and the intact 4 mm stock envelope in a separate
    # recipe check. Phase minima are directly comparable to the archived recipe.
    scene = ed01a_scene(ribs=False)
    name = "ED01A_recipe_3mm"
    evidence.save_scene(
        name,
        scene,
        "workpiece_local_uvw",
        disc_diameter_mm=80,
        disc_thickness_mm=3,
        reference_step_face_index=42,
    )
    start, end = ed01a_endpoints(8, half_span_mm=1.5)
    for height in (10, 30):
        poses = lifted_transfer(start, end, (0, 0, height))
        for phase, a, b in zip(
            ("lift", "translate", "reapproach"), poses, poses[1:]
        ):
            evidence.write(
                name,
                None,
                phase,
                f"lift_{height}",
                (a, b),
                scene.audit((a, b), keep_samples=True),
            )


def _compacted(rows):
    return {
        "phases": len(rows),
        "phases_with_fixed_endpoint_below_gate": sum(
            m.get("endpoint_below_gate", False) for m in rows
        ),
        "sample_evaluations": sum(m["sample_count"] for m in rows),
        "under_gate_samples": sum(m["under_gate_samples"] for m in rows),
        "collision_samples": sum(m["collision_samples"] for m in rows),
        "failed_phases": sum(not m["gate_passed"] for m in rows),
        "intervals_without_gate_proof": sum(
            m["intervals_without_gate_proof"] for m in rows
        ),
        "minimum_signed_gap_mm": min(m["minimum_signed_gap_mm"] for m in rows),
        "continuous_unsigned_gap_lower_bound_mm": min(
            m["continuous_unsigned_gap_lower_bound_mm"] for m in rows
        ),
        "sum_moving_origin_length_mm": sum(
            m["translation_length_mm"] for m in rows
        ),
    }


def summarize(evidence):
    group_rows = defaultdict(list)
    results_ed = []
    for row in evidence.sweeps:
        if row["scene"].startswith("EC06"):
            site = evidence.scenes[row["scene"]]
            process = site.get("process", row["scene"])
            group_rows[process, row["route"]].append(row)
        elif row["scene"] == "ED01A":
            results_ed.append(
                {
                    "nominal_plane_gap_mm": row["region"],
                    "route": row["route"],
                    "start_pose": row["keyframes"][0],
                    "end_pose": row["keyframes"][-1],
                    **{
                        k: row[k]
                        for k in (
                            "sample_count",
                            "translation_length_mm",
                            "minimum_signed_gap_mm",
                            "continuous_unsigned_gap_lower_bound_mm",
                            "collision_samples",
                            "under_gate_samples",
                            "intervals_without_gate_proof",
                            "gate_passed",
                            "separation_status",
                            "closest",
                            "first_collision",
                        )
                    },
                }
            )

    results_ec = defaultdict(dict)
    for (group, route), rows in group_rows.items():
        failed = [m for m in rows if not m["gate_passed"]]
        closest = min(rows, key=lambda m: m["minimum_signed_gap_mm"])
        results_ec[group][route] = {
            **_compacted(rows),
            "closest": {
                k: closest[k] for k in ("scene", "region", "phase", "closest")
            },
            "failing_pairs": sorted(
                {
                    tuple(p["pair"])
                    for m in failed
                    for p in m["pairs"]
                    if p["under_gate_samples"]
                }
            ),
        }
    return results_ec, results_ed


def run(output, *, replan_rack=False):
    import fcl
    import numpy as np
    import scipy

    from daiyi_grinding import engine_tool_clearance, tool_clearance

    original = original_ec06()
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    with gzip.open(
        output / "samples.csv.gz", "wt", encoding="utf-8", newline=""
    ) as stream:
        evidence = Evidence(stream)
        _ec06_work(evidence, replan_rack=replan_rack)
        _ed01a_work(evidence)
    _json_dump(output / "scenes.json", evidence.scenes)
    with gzip.open(output / "sweeps.json.gz", "wt", encoding="utf-8") as stream:
        json.dump(evidence.sweeps, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    ec06, ed01a = summarize(evidence)
    source_paths = [
        Path(engine_tool_clearance.__file__),
        Path(tool_clearance.__file__),
        Path(__file__).resolve(),
        *(
            SOURCES / f
            for f in (
                "ec06_fetch.md",
                "ec06_regions_fetch.md",
                "ec06_transfers_fetch.md",
                "wu_yue_fetch.md",
                "engine_chat_20261120_25.json",
                "process_pdf_download.json",
                "ec06_search.json",
            )
        ),
    ]
    report = {
        "provenance": "dimensioned_local_proxies_no_original_cad_or_routes",
        "original_ec06_summary": original,
        "rack_waypoint_offset_each_side_mm": 2 if replan_rack else 0,
        "missing_ed01a_cad_file": "1002142-ed01a.STEP",
        "ed01a_patent": "https://patents.google.com/patent/CN122723512A/zh",
        "versions": {
            "python_fcl": fcl.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "units": "mm",
        "movement_gate_mm": tool_clearance.MOTION_GAP_MM,
        "process_nominal_gate_mm": tool_clearance.EC06_PRECONTACT_MM,
        "max_surface_displacement_step_mm": tool_clearance.SURFACE_STEP_MM,
        "positive_distance_allowance_mm": tool_clearance.DISTANCE_ALLOWANCE_MM,
        "mujoco_models_created": 0,
        "source_hashes_sha256": {
            str(p.relative_to(project.ROOT)): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in source_paths
        },
        "proxy_ec06": ec06,
        "proxy_ed01a": ed01a,
        "wall_seconds": time.perf_counter() - started,
    }
    _json_dump(output / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--replan-rack",
        action="store_true",
        help="Move the two rack transfer waypoints 2 mm away from the cross member, keeping the docking seat fixed",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(BASE.resolve()) or output == BASE.resolve():
        parser.error(f"--output must be a fresh subdirectory of {BASE}")
    os.environ.update(
        {
            "MUJOCO_GL": "egl",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
    )
    try:
        report = run(output, replan_rack=args.replan_rack)
    except ModuleNotFoundError as error:
        if error.name != "fcl":
            raise
        parser.error("The experiment requires python-fcl==0.7.0.10")
    print(f"{output / 'summary.json'} ({report['wall_seconds']:.2f} s)")


if __name__ == "__main__":
    main()
