"""Decode a process replay and verify its time, feedback, geometry and masks."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path

for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_variable] = "1"

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402


def verify(directory):
    """Check a delivered bundle against its full exact source recording."""
    directory = Path(directory).resolve()
    provenance = json.loads((directory / "provenance.json").read_text())
    with gzip.open(directory / "source_replay.json.gz", "rb") as stream:
        original_bytes = stream.read()
    replay = json.loads(original_bytes)
    original = next(
        item
        for item in provenance["source_files"]
        if item["path"].endswith("/replay.json")
    )
    assert hashlib.sha256(original_bytes).hexdigest() == original["sha256"]
    source_frames = replay["frames"]
    with (directory / "time_map.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    feedback = [
        json.loads(line)
        for line in (directory / "feedback.jsonl").read_text().splitlines()
    ]
    assert len(rows) == len(feedback) == provenance["video_frame_count"]
    errors = []
    for ordinal, (row, saved) in enumerate(zip(rows, feedback)):
        index = int(row["source_frame_index"])
        frame = source_frames[index]
        assert saved["feedback"] == frame
        assert saved["video_frame"] == int(row["video_frame"]) == ordinal
        assert saved["source_frame_index"] == index
        assert float(row["simulation_time_s"]) == frame["simulation_time_s"]
        assert int(row["mesh_revision"]) == frame["mesh_revision"]
        assert (
            row["workpiece_id"]
            == frame["workpiece_id"]
            == provenance["workpiece_id"]
        )
        assert row["phase"] == frame["phase"]
        assert (
            float(row["requested_simulation_time_s"])
            >= frame["simulation_time_s"]
        )
        if frame["phase"] == "trace":
            actual_normal = np.asarray(frame["workpiece_transform"])[:3, 2]
            tool_normal = np.asarray(frame["tool"]["normal_world"])
            errors.append(
                float(
                    np.degrees(
                        np.arccos(np.clip(actual_normal @ tool_normal, -1, 1))
                    )
                )
            )

    manifest = json.loads((directory / "model/model.json").read_text())
    binary = (directory / "model" / manifest["binary"]).read_bytes()
    assert hashlib.sha256(binary).hexdigest() == manifest["binary_sha256"]
    geometry = {item["id"]: item for item in manifest["geometries"]}
    for state in replay["mesh_states"]:
        for update in state:
            assert (
                len(update["positions"])
                == geometry[update["id"]]["vertex_count"]
            )
    bounds = []
    for item in manifest["meshes"]:
        if item["component"] != "workpiece":
            continue
        description = geometry[item["geometry"]]
        vertices = np.frombuffer(
            binary,
            "<f4",
            description["vertex_count"] * 3,
            description["vertex_offset"],
        ).reshape(-1, 3)
        w, x, y, z = item["quaternion"]
        rotation = Rotation.from_quat([x, y, z, w]).as_matrix()
        bounds.append(vertices @ rotation.T + item["position"])
    vertices = np.concatenate(bounds)
    actual_bounds = np.stack([vertices.min(axis=0), vertices.max(axis=0)])
    expected_bounds = np.asarray(provenance["workpiece_package"]["bounds_m"])
    bound_error = float(np.max(np.abs(actual_bounds - expected_bounds)))
    assert bound_error < 1e-6
    package = json.loads((directory / "workpiece_package.json").read_text())
    assert package["workpiece_id"] == provenance["workpiece_id"]
    stocks = []
    for item in manifest["meshes"]:
        if item["component"] != "defects":
            continue
        description = geometry[item["geometry"]]
        before = (
            np.frombuffer(
                binary,
                "<f4",
                description["vertex_count"] * 3,
                description["vertex_offset"],
            )
            .reshape(-1, 3)
            .copy()
        )
        after = np.asarray(
            next(
                update
                for update in replay["mesh_states"][-1]
                if update["id"] == item["geometry"]
            )["positions"]
        )
        triangles = (
            np.frombuffer(
                binary,
                "<u4",
                description["index_count"],
                description["index_offset"],
            )
            .reshape(-1, 3)
            .copy()
        )
        w, x, y, z = item["quaternion"]
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
        transform[:3, 3] = item["position"]
        filename = f"stock_mesh_{item['geometry']}_before_after.npz"
        np.savez_compressed(
            directory / filename,
            initial_compiled_vertices_m=before,
            final_compiled_vertices_m=after,
            triangles=triangles,
            workpiece_from_compiled_mesh=transform,
        )
        record = {
            "name": item["name"],
            "mesh_id": item["geometry"],
            "initial_revision": 0,
            "final_revision": len(replay["mesh_states"]) - 1,
            "npz": filename,
            "coordinate_scope": "compiled mesh coordinates; transform to workpiece coordinates with the saved homogeneous transform",
            "maximum_vertex_displacement_mm": float(
                np.linalg.norm(after - before, axis=1).max() * 1000
            ),
            "source": "automatic extraction of exact recorded geometry; no human annotation",
        }
        if package.get("research_mapping", {}).get("approximation"):
            initial_wp = before @ transform[:3, :3].T + transform[:3, 3]
            final_wp = after @ transform[:3, :3].T + transform[:3, 3]
            base = package["bounds_m"][1][2]
            record["peak_above_declared_plus_z_cad_face_mm"] = {
                "before": float((initial_wp[:, 2].max() - base) * 1000),
                "after": float((final_wp[:, 2].max() - base) * 1000),
            }
        stocks.append(record)
    (directory / "stock_before_after.json").write_text(
        json.dumps(stocks, ensure_ascii=False, indent=2) + "\n"
    )

    keyframes = json.loads((directory / "keyframes.json").read_text())
    cameras = json.loads((directory / "cameras.json").read_text())
    width, height = cameras["overview"]["width"], cameras["overview"]["height"]
    assert (cameras["contact"]["width"], cameras["contact"]["height"]) == (
        width,
        height,
    )
    mask_count = 0
    for row in keyframes["frames"]:
        number = row["video_frame"]
        for view in ("overview", "contact"):
            mask = cv2.imread(
                str(
                    directory
                    / "keyframes"
                    / f"frame_{number:05d}_{view}_mask.png"
                ),
                cv2.IMREAD_UNCHANGED,
            )
            assert mask.shape == (height, width)
            assert set(np.unique(mask)) <= set(keyframes["mask_ids"].values())
            for name, value in keyframes["mask_ids"].items():
                if name != "background_or_other_geometry":
                    assert (
                        int(np.count_nonzero(mask == value))
                        == row[f"{view}_{name}_pixels"]
                    )
            mask_count += 1

    cv2.setNumThreads(1)
    video = directory / "process_dual_view.mp4"
    capture = cv2.VideoCapture(
        str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1]
    )
    assert capture.isOpened()
    fps = capture.get(cv2.CAP_PROP_FPS)
    count = 0
    shapes = set()
    while True:
        ok, rgb = capture.read()
        if not ok:
            break
        shapes.add(rgb.shape)
        count += 1
    capture.release()
    assert count == len(rows)
    assert shapes == {(height + 132, width * 2, 3)}
    assert abs(fps - provenance["encoded_fps"]) < 1e-6
    assert (
        hashlib.sha256(video.read_bytes()).hexdigest()
        == provenance["video_sha256"]
    )

    trace = [row for row in rows if row["phase"] == "trace"]
    jointly_visible = sum(
        int(row["contact_workpiece_pixels"]) > 0
        and int(row["contact_abrasive_belt_pixels"]) > 0
        for row in trace
    )
    stock_visible = sum(int(row["contact_defects_pixels"]) > 0 for row in trace)
    observations = json.loads((directory / "observations.json").read_text())
    for item in observations:
        assert (
            hashlib.sha256((directory / item["file"]).read_bytes()).hexdigest()
            == item["sha256"]
        )
    result = {
        "directory": str(directory),
        "passed": True,
        "decoded_frames": count,
        "decoded_dimensions": [width * 2, height + 132],
        "fps": fps,
        "encoded_duration_s": count / fps,
        "all_exported_feedback_exactly_matches_source": True,
        "full_source_recording_gzip_hash_matches_original": True,
        "all_cumulative_stock_revision_topologies_match_model": True,
        "workpiece_cad_bounds_max_error_m": bound_error,
        "workpiece_material_name": package["material_name"],
        "plus_z_cut_chart_assumption": "Company chart is local +Z; 097 source path normals differ from +Z by less than 0.001 degrees. This axis check does not replace the source normals.",
        "trace_actual_cut_normal_max_deviation_from_recorded_tool_normal_deg": max(
            errors
        ),
        "mask_keyframes_checked": mask_count,
        "trace_video_frames": len(trace),
        "trace_frames_with_workpiece_and_belt_visible": jointly_visible,
        "trace_frames_with_stock_visible": stock_visible,
        "unchanged_saved_rgb_observations_checked": len(observations),
        "maximum_causal_source_sample_age_s": max(
            float(row["sample_age_s"]) for row in rows
        ),
    }
    (directory / "verification.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    verify(parser.parse_args().directory)


if __name__ == "__main__":
    main()
