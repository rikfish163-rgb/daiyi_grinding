"""Export recorded workstation feedback as synchronized, traceable RGB replay.

Only a missing browser model is loaded in MuJoCo, under the shared lock. All
video frames use the existing single-thread CPU rasterizer; physics is never
stepped. Run with the project venv. Outputs must be a new directory.
"""

# Environment must precede numerical imports below.
# ruff: noqa: E402

from __future__ import annotations

import argparse
import csv
import fcntl
import gzip
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

# Set before any numerical or MuJoCo imports, including transitive imports.
os.environ["MUJOCO_GL"] = "egl"
for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from daiyi_grinding.company_raster import build_renderer, rasterize
from daiyi_grinding.workstation_replay import compact_frames

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "runs/enterprise_offline_20261123/mujoco.lock"
PHASES = {
    "scan": "扫描记录",
    "grasp": "夹取",
    "lift": "抬升",
    "transfer": "携件转运",
    "approach": "接近磨带",
    "trace": "轨迹加工",
    "retract": "退刀",
    "return": "返回夹具",
    "release": "释放",
    "home": "回待机位",
}
MASK_IDS = {
    "workpiece": 1,
    "defects": 2,
    "abrasive_belt": 3,
    "gripper": 4,
    "other_tool": 5,
}


def write_json(path, value):
    """Write finite, human-readable provenance."""
    path.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def sha256(path):
    """Hash source and delivered binary files without loading them in RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_records(frames, source_step_s):
    """Select causal saved frames; never interpolate poses or future stock."""
    times = np.asarray([frame["simulation_time_s"] for frame in frames])
    if (
        not len(times)
        or not np.isfinite(times).all()
        or np.any(np.diff(times) < 0)
    ):
        raise ValueError("Recorded simulation times must be finite and ordered")
    if not math.isfinite(source_step_s) or source_step_s <= 0:
        raise ValueError("source_step_s must be positive and finite")
    targets = np.arange(times[0], times[-1], source_step_s)
    targets = np.r_[targets, times[-1]]
    indices = np.searchsorted(times, targets, side="right") - 1
    return targets, indices


def camera(position, target, width, height, fovy=43):
    """Return an optical right/down/forward camera in world meters."""
    position, target = np.asarray(position), np.asarray(target)
    forward = target - position
    forward /= np.linalg.norm(forward)
    up = [0, 1.0, 0] if abs(forward[2]) > 0.9999 else [0, 0, 1.0]
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    focal = height / (2 * math.tan(math.radians(fovy) / 2))
    return SimpleNamespace(
        position_m=position,
        rotation=np.column_stack([right, down, forward]),
        width=width,
        height=height,
        fx=focal,
        fy=focal,
        cx=(width - 1) / 2,
        cy=(height - 1) / 2,
        target_m=target,
        fovy_deg=fovy,
    )


def camera_document(view):
    """Serialize the exact raster camera, independent of display labels."""
    return {
        "position_world_m": view.position_m.tolist(),
        "target_world_m": view.target_m.tolist(),
        "rotation_world_from_optical": view.rotation.tolist(),
        "optical_axes": "right, down, forward",
        "width": view.width,
        "height": view.height,
        "fx": view.fx,
        "fy": view.fy,
        "cx": view.cx,
        "cy": view.cy,
        "fovy_deg": view.fovy_deg,
        "near_m": 0.005,
    }


def prepare_model(source, output, first_frame, model_manifest=None):
    """Reuse browser geometry, or export exactly this source XML under lock."""
    if model_manifest is not None:
        model_manifest = model_manifest.resolve()
        manifest = json.loads(model_manifest.read_text())
        if (
            manifest.get("recorded_workpiece_package")
            != first_frame["workpiece_package"]
        ):
            raise ValueError(
                "Reused model's recorded workpiece package differs"
            )
        return model_manifest, {
            "created_mujoco_model": False,
            "reused_manifest": str(model_manifest),
        }
    if (source / "model.json").is_file():
        return source / "model.json", {"created_mujoco_model": False}
    import mujoco

    from daiyi_grinding.workstation_web import export_scene

    target = output / "model"
    target.mkdir()
    package = first_frame["workpiece_package"]
    receipt = {"created_mujoco_model": True, "lock": str(LOCK)}
    print("Waiting for shared lock to export source model only", flush=True)
    waiting = time.monotonic()
    with LOCK.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        acquired = time.monotonic()
        try:
            model = mujoco.MjModel.from_xml_path(str(source / "scene.xml"))
            proxy = SimpleNamespace(
                model=model,
                output=target,
                workpiece=model.body(f"workpiece_{package['workpiece_id']}").id,
                gripper=model.body("grinding_gripper").id,
                tool=SimpleNamespace(summary=lambda: first_frame["tool"]),
            )
            manifest = export_scene(proxy)
            # The shared component catalog defaults to CAD 097. This new
            # manifest must carry the actual research package's identity.
            for component in manifest["components"]:
                if component["id"] == "workpiece":
                    component["label"] = f"工件 {package['workpiece_id']}"
            manifest["recorded_workpiece_package"] = package
            write_json(target / "model.json", manifest)
            del proxy, model
        finally:
            receipt["wait_s"] = acquired - waiting
            receipt["held_s"] = time.monotonic() - acquired
            fcntl.flock(stream, fcntl.LOCK_UN)
    return target / "model.json", receipt


class RecordedScene:
    """Restore local stock then exact recorded body transforms, like the viewer."""

    def __init__(self, manifest_path, replay):
        self.manifest = json.loads(manifest_path.read_text())
        self.binary_path = manifest_path.parent / self.manifest["binary"]
        if sha256(self.binary_path) != self.manifest["binary_sha256"]:
            raise ValueError("Browser geometry binary hash mismatch")
        binary = self.binary_path.read_bytes()
        self.initial = {}
        self.faces = {}
        for item in self.manifest["geometries"]:
            self.initial[item["id"]] = (
                np.frombuffer(
                    binary,
                    "<f4",
                    item["vertex_count"] * 3,
                    item["vertex_offset"],
                )
                .reshape(-1, 3)
                .astype(float)
            )
            self.faces[item["id"]] = (
                np.frombuffer(
                    binary, "<u4", item["index_count"], item["index_offset"]
                )
                .reshape(-1, 3)
                .astype(np.int64)
            )
        self.replay = compact_frames(replay)
        self.instances = []
        self.face_spans = []
        all_faces, colors, classes, body_ids = [], [], [], []
        offset = 0
        face_offset = 0
        for item in self.manifest["meshes"]:
            count = len(self.initial[item["geometry"]])
            faces = self.faces[item["geometry"]]
            self.instances.append(
                (
                    item,
                    slice(offset, offset + count),
                    quaternion_matrix(item["quaternion"]),
                )
            )
            all_faces.append(faces + offset)
            self.face_spans.append(slice(face_offset, face_offset + len(faces)))
            face_offset += len(faces)
            body_ids.extend([item["body"]] * len(faces))
            # Exported source material colors, without semantic recoloring.
            colors.append(np.tile(item["color"][:3], (len(faces), 1)))
            semantic = item["component"]
            if item["body"] == self.manifest["gripper_body"]:
                semantic = "gripper"
            if semantic == "tool":
                semantic = (
                    "abrasive_belt"
                    if item["name"] == "abrasive_belt"
                    else "other_tool"
                )
            classes.extend([MASK_IDS.get(semantic, 0)] * len(faces))
            offset += count
        self.vertices = np.empty((offset, 3), dtype=float)
        self.all_faces = np.concatenate(all_faces)
        self.colors = np.concatenate(colors)
        self.classes = np.asarray(classes, dtype=np.uint8)
        self.last_revision = None
        self.local = dict(self.initial)
        self.initial_normals = {
            key: self.normals(vertices, self.faces[key])
            for key, vertices in self.initial.items()
        }
        self.local_normals = dict(self.initial_normals)
        self.mutable_ids = {
            update["id"]
            for state in self.replay["mesh_states"]
            for update in state
        }
        self.instance_states = {}
        self.shaded = np.empty((len(self.all_faces), 3), dtype=np.uint8)
        # Cache only bodies proven unchanged across every recorded source frame.
        recorded = self.replay["frames"]
        static_bodies = {
            body
            for body in set(body_ids)
            if recorded
            and all(
                frame["bodies"][body] == recorded[0]["bodies"][body]
                for frame in recorded
            )
            and body
            not in (
                self.manifest["workpiece_body"],
                self.manifest["gripper_body"],
            )
        }
        static = np.isin(body_ids, list(static_bodies))
        self.static_face_indices = np.flatnonzero(static)
        self.dynamic_face_indices = np.flatnonzero(~static)
        self.static_rasters = {}

    @staticmethod
    def normals(vertices, faces):
        """Calculate unit flat normals in the mesh's native compiled frame."""
        triangles = vertices[faces]
        normals = np.cross(
            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        )
        return normals / np.maximum(
            np.linalg.norm(normals, axis=1, keepdims=True), 1e-20
        )

    def restore_stock(self, revision):
        """Apply complete revision snapshots, including backward seeks to zero."""
        if not 0 <= revision < len(self.replay["mesh_states"]):
            raise ValueError(f"Invalid stock mesh revision {revision}")
        self.local = dict(self.initial)
        self.local_normals = dict(self.initial_normals)
        for update in self.replay["mesh_states"][revision]:
            mesh_id = update["id"]
            positions = np.asarray(update["positions"], dtype=float)
            if (
                mesh_id not in self.initial
                or positions.shape != self.initial[mesh_id].shape
            ):
                raise ValueError(f"Stock topology mismatch at mesh {mesh_id}")
            if not np.isfinite(positions).all():
                raise ValueError("Nonfinite stock feedback")
            self.local[mesh_id] = positions
            self.local_normals[mesh_id] = self.normals(
                positions, self.faces[mesh_id]
            )
        self.last_revision = revision

    def restore(self, frame):
        """Use feedback poses directly; joint angles are retained in the map."""
        revision = frame["mesh_revision"]
        if revision != self.last_revision:
            self.restore_stock(revision)
        for instance_index, (item, span, local_rotation) in enumerate(
            self.instances
        ):
            body = item["body"]
            pose = frame["bodies"][body]
            rotation, translation = (
                quaternion_matrix(pose[3:]),
                np.asarray(pose[:3]),
            )
            if body == self.manifest["workpiece_body"]:
                transform = np.asarray(frame["workpiece_transform"])
                rotation, translation = transform[:3, :3], transform[:3, 3]
            elif body == self.manifest["gripper_body"]:
                transform = np.asarray(frame["gripper_transform"])
                rotation, translation = transform[:3, :3], transform[:3, 3]
            identity = (
                rotation.tobytes(),
                translation.tobytes(),
                revision if item["geometry"] in self.mutable_ids else -1,
            )
            if self.instance_states.get(instance_index) == identity:
                continue
            local = (
                self.local[item["geometry"]] @ local_rotation.T
                + item["position"]
            )
            self.vertices[span] = local @ rotation.T + translation
            normals = (
                self.local_normals[item["geometry"]]
                @ local_rotation.T
                @ rotation.T
            )
            illumination = 0.52 + 0.48 * np.abs(
                normals @ np.array([0.3, -0.4, 0.8660254])
            )
            face_span = self.face_spans[instance_index]
            self.shaded[face_span] = np.clip(
                self.colors[face_span] * illumination[:, None] * 255, 0, 255
            ).astype(np.uint8)
            self.instance_states[instance_index] = identity

    def render(self, view, library):
        """Rasterize all supplied visual geometry with ordinary occlusion."""
        key = id(view)
        if key not in self.static_rasters:
            mesh = SimpleNamespace(
                vertices=self.vertices,
                faces=self.all_faces[self.static_face_indices],
            )
            static = rasterize(mesh, view, library, near_m=0.005)
            valid = static["face_index"] >= 0
            ids = np.full(valid.shape, -1, dtype=np.int64)
            ids[valid] = self.static_face_indices[static["face_index"][valid]]
            self.static_rasters[key] = (
                np.where(valid, static["depth_m"], np.inf),
                ids,
            )
        static_depth, static_ids = self.static_rasters[key]
        mesh = SimpleNamespace(
            vertices=self.vertices,
            faces=self.all_faces[self.dynamic_face_indices],
        )
        raster = rasterize(mesh, view, library, near_m=0.005)
        valid = raster["face_index"] >= 0
        ids = np.full(valid.shape, -1, dtype=np.int64)
        ids[valid] = self.dynamic_face_indices[raster["face_index"][valid]]
        nearer = valid & (
            (raster["depth_m"] < static_depth)
            | ((raster["depth_m"] == static_depth) & (ids < static_ids))
        )
        ids = np.where(nearer, ids, static_ids)
        valid = ids >= 0
        rgb = np.full(
            (view.height, view.width, 3), [218, 226, 233], dtype=np.uint8
        )
        mask = np.zeros(ids.shape, dtype=np.uint8)
        rgb[valid] = self.shaded[ids[valid]]
        mask[valid] = self.classes[ids[valid]]
        return rgb, mask


def quaternion_matrix(wxyz):
    """Convert MuJoCo's wxyz quaternion to a proper rotation matrix."""
    w, x, y, z = wxyz
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def source_stages(source):
    """Read original execution boundaries without guessing by visual appearance."""
    executions = []
    for pattern in ("round_*_execution.json", "pass_*_execution.json"):
        for path in sorted(source.glob(pattern)):
            value = json.loads(path.read_text())
            executions.append(
                {
                    "file": path.name,
                    "start_s": value["simulation_start_s"],
                    "end_s": value["simulation_start_s"]
                    + value["simulated_seconds"],
                }
            )
    return sorted(executions, key=lambda row: row["start_s"])


def stage_label(frame, executions):
    """Distinguish initial scans and subsequent rounds from saved timing."""
    stamp = frame["simulation_time_s"]
    preceding = [
        i for i, item in enumerate(executions) if item["start_s"] <= stamp
    ]
    if not preceding:
        return "初始扫描"
    index = preceding[-1]
    if stamp <= executions[index]["end_s"] + 1e-6:
        return f"加工轮次 {index + 1}"
    return f"第 {index + 1} 轮后扫描"


def preserve_observations(source, output):
    """Copy original saved simulator RGB snapshots with exact source timestamps."""
    records = []
    for pattern in (
        "before_views.json",
        "after_*_views.json",
        "views.json",
        "rescan_*_views.json",
    ):
        for path in sorted(source.glob(pattern)):
            for view in json.loads(path.read_text()):
                if view["index"] not in (1, 4):
                    continue
                name = (
                    view.get("rgb")
                    or f"{path.stem.removesuffix('_views')}_view_{view['index']:02d}_rgb.png"
                )
                image = source / name
                if not image.is_file():
                    raise FileNotFoundError(image)
                destination = output / "observations" / image.name
                destination.parent.mkdir(exist_ok=True)
                shutil.copy2(image, destination)
                records.append(
                    {
                        "file": str(destination.relative_to(output)),
                        "source_file": str(image),
                        "sha256": sha256(image),
                        "simulation_time_s": view["simulation_time_s"],
                        "encoder_angle_deg": view["encoder_angle_deg"],
                        "view_index": view["index"],
                        "kind": "unchanged saved simulator RGB; not process video or hardware RGB",
                    }
                )
    return records


def encode(args):
    """Produce a dual-camera video, per-frame map and automatic mask keyframes."""
    source, output = args.source.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    replay_path = source / "replay.json"
    replay = compact_frames(json.loads(replay_path.read_text()))
    frames = replay["frames"]
    first = frames[0]
    package = first["workpiece_package"]
    if any(frame["workpiece_id"] != first["workpiece_id"] for frame in frames):
        raise ValueError("Mixed workpiece identities in replay")
    manifest_path, model_receipt = prepare_model(
        source, output, first, args.model_manifest
    )
    original_manifest = manifest_path
    if manifest_path.parent != output / "model":
        bundled = output / "model"
        bundled.mkdir()
        manifest = json.loads(manifest_path.read_text())
        shutil.copy2(manifest_path, bundled / "model.json")
        shutil.copy2(
            manifest_path.parent / manifest["binary"],
            bundled / manifest["binary"],
        )
        manifest_path = bundled / "model.json"
    scene = RecordedScene(manifest_path, replay)
    executions = source_stages(source)
    library = build_renderer(output / "raster")
    width, height = args.width, args.height
    contact = np.asarray(first["tool"]["contact_world_m"])
    views = {
        "overview": camera(
            [2.4, -3.9, 3.5], [-0.7, -0.5, 1.0], width, height, 48
        ),
        "contact": camera(
            contact + np.asarray(args.contact_offset),
            contact,
            width,
            height,
            args.contact_fovy,
        ),
    }
    write_json(
        output / "cameras.json",
        {key: camera_document(value) for key, value in views.items()},
    )
    write_json(output / "tool.json", first["tool"])
    targets, indices = sample_records(frames, args.source_step)
    in_window = np.ones(len(targets), dtype=bool)
    if args.start_s is not None:
        in_window &= targets >= args.start_s
    if args.end_s is not None:
        in_window &= targets <= args.end_s
    targets, indices = targets[in_window], indices[in_window]
    if not len(indices):
        raise ValueError("No saved frame targets in the requested time window")
    if args.limit_frames:
        targets, indices = (
            targets[: args.limit_frames],
            indices[: args.limit_frames],
        )
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font = ImageFont.truetype(font_path, 22)
    small = ImageFont.truetype(font_path, 18)
    out_width, out_height = width * 2, height + 132
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    video = output / "process_dual_view.mp4"
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "warning",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{out_width}x{out_height}",
        "-r",
        str(args.fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-threads",
        "1",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(video),
    ]
    keyframes = []
    phase_entries = {0, len(indices) - 1}
    phase_entries.update(
        i
        for i in range(1, len(indices))
        if frames[indices[i]]["phase"] != frames[indices[i - 1]]["phase"]
    )
    # Sample each trace's middle too, because entry frames may still be approaching.
    trace_runs = []
    for i, index in enumerate(indices):
        if frames[index]["phase"] == "trace":
            if not trace_runs or trace_runs[-1][-1] != i - 1:
                trace_runs.append([])
            trace_runs[-1].append(i)
    phase_entries.update(run[len(run) // 2] for run in trace_runs)
    rows = []
    with (
        (output / "encoding.log").open("x") as log,
        (output / "feedback.jsonl").open("x") as feedback,
    ):
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log)
        try:
            for number, (target, index) in enumerate(zip(targets, indices)):
                frame = frames[int(index)]
                scene.restore(frame)
                canvas = Image.new("RGB", (out_width, out_height), (22, 30, 38))
                counts = {}
                for column, (name, view) in enumerate(views.items()):
                    rgb, mask = scene.render(view, library)
                    canvas.paste(Image.fromarray(rgb), (column * width, 64))
                    counts[name] = {
                        key: int(np.count_nonzero(mask == value))
                        for key, value in MASK_IDS.items()
                    }
                    if number in phase_entries:
                        base = (
                            output / "keyframes" / f"frame_{number:05d}_{name}"
                        )
                        base.parent.mkdir(exist_ok=True)
                        Image.fromarray(rgb).save(base.with_suffix(".png"))
                        Image.fromarray(mask).save(
                            base.with_name(base.name + "_mask.png")
                        )
                stage = stage_label(frame, executions)
                draw = ImageDraw.Draw(canvas)
                draw.text(
                    (16, 6),
                    f"{args.label}  |  {stage} / {PHASES.get(frame['phase'], frame['phase'])}",
                    font=font,
                    fill="white",
                )
                draw.text(
                    (16, 35),
                    "工位全景 · 保留场景遮挡",
                    font=small,
                    fill=(208, 223, 235),
                )
                draw.text(
                    (width + 16, 35),
                    "磨带接触区近景 · 固定虚拟视点",
                    font=small,
                    fill=(208, 223, 235),
                )
                footer = 64 + height
                draw.text(
                    (16, footer + 6),
                    f"原仿真 t={frame['simulation_time_s']:.3f}s  |  源帧 {index}  |  stock rev {frame['mesh_revision']}  |  视频 {number / args.fps:.2f}s",
                    font=small,
                    fill="white",
                )
                draw.text(
                    (16, footer + 34),
                    f"反馈重渲染回放 · 抽样步长 {args.source_step:g} 仿真秒 / {args.fps:g} fps = {args.source_step * args.fps:g}× · 非实机 / 不证明力接触",
                    font=small,
                    fill=(208, 223, 235),
                )
                process.stdin.write(canvas.tobytes())
                row = {
                    "video_frame": number,
                    "video_time_s": number / args.fps,
                    "requested_simulation_time_s": float(target),
                    "source_frame_index": int(index),
                    "simulation_time_s": frame["simulation_time_s"],
                    "sample_age_s": float(target) - frame["simulation_time_s"],
                    "phase": frame["phase"],
                    "stage": stage,
                    "mesh_revision": frame["mesh_revision"],
                    "workpiece_id": frame["workpiece_id"],
                    "grasp_setup": frame["grasp_setup"],
                    "grasp_attached": frame["grasp_attached"],
                    "fixture_attached": frame["fixture_attached"],
                    **{
                        f"{view}_{component}_pixels": count
                        for view, counts_by_class in counts.items()
                        for component, count in counts_by_class.items()
                    },
                }
                rows.append(row)
                feedback.write(
                    json.dumps(
                        {
                            "video_frame": number,
                            "source_frame_index": int(index),
                            "feedback": frame,
                        },
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n"
                )
                if number in phase_entries:
                    canvas.save(
                        output / "keyframes" / f"frame_{number:05d}_dual.png"
                    )
                    keyframes.append(row)
                if number % 50 == 0:
                    print(
                        f"Rendered {number + 1}/{len(indices)} at source t={frame['simulation_time_s']:.3f}s",
                        flush=True,
                    )
            process.stdin.close()
            if process.wait():
                raise RuntimeError(
                    f"Video encoder failed; see {output / 'encoding.log'}"
                )
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    with (output / "time_map.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    observations = preserve_observations(source, output)
    # Preserve every source frame and every cumulative stock revision exactly,
    # including the source records that were not sampled into the MP4.
    with (
        replay_path.open("rb") as raw,
        gzip.open(output / "source_replay.json.gz", "wb") as compressed,
    ):
        shutil.copyfileobj(raw, compressed)
    shutil.copy2(package["package_path"], output / "workpiece_package.json")
    write_json(output / "observations.json", observations)
    write_json(
        output / "keyframes.json",
        {
            "label_source": "automatic geometry rasterization; no human annotation",
            "mask_ids": {"background_or_other_geometry": 0, **MASK_IDS},
            "mask_scope": "visible pixels only; all source geometry occludes; abrasive_belt is exactly the named active belt geom",
            "frames": keyframes,
        },
    )
    source_paths = [
        replay_path,
        source / "scene.xml",
        source / "result.json",
        manifest_path,
        scene.binary_path,
        Path(package["cad_path"]),
        Path(package["package_path"]),
    ]
    provenance = {
        "source_directory": str(source),
        "video": str(video),
        "label": args.label,
        "workpiece_id": first["workpiece_id"],
        "workpiece_package": package,
        "source_files": [
            {"path": str(path), "sha256": sha256(path)} for path in source_paths
        ],
        "script_sha256": sha256(__file__),
        "model_export": model_receipt,
        "original_model_manifest": str(original_manifest),
        "bundled_model_manifest": "model/model.json",
        "bundled_exact_source_replay": "source_replay.json.gz",
        "render_backend": "existing company_raster single-thread CPU perspective rasterizer of workstation_web geometry",
        "rgb_source": "re-rendered recorded MuJoCo feedback; no process-time RGB stream found in source directory",
        "source_frame_count": len(frames),
        "source_simulation_interval_s": [
            frames[0]["simulation_time_s"],
            frames[-1]["simulation_time_s"],
        ],
        "rendered_simulation_interval_s": [
            rows[0]["simulation_time_s"],
            rows[-1]["simulation_time_s"],
        ],
        "video_frame_count": len(rows),
        "encoded_fps": args.fps,
        "encoded_duration_s": len(rows) / args.fps,
        "requested_source_sample_step_s": args.source_step,
        "nominal_playback_multiplier": args.source_step * args.fps,
        "actual_record_span_over_video_span": (
            rows[-1]["simulation_time_s"] - rows[0]["simulation_time_s"]
        )
        / ((len(rows) - 1) / args.fps)
        if len(rows) > 1
        else 0,
        "maximum_sample_age_s": max(row["sample_age_s"] for row in rows),
        "pose_interpolation": False,
        "feedback_pose_source": "exact workpiece_transform and gripper_transform, otherwise saved body wxyz poses; joint feedback unchanged in feedback.jsonl",
        "stock_state_source": "complete cumulative mesh_states[mesh_revision]; original local geometry at revision zero",
        "materials": "source visualization RGBA retained; flat artificial illumination; no physical alloy identity inferred",
        "new_physics_steps": 0,
        "mujoco_render_calls": 0,
        "source_executions": executions,
        "source_result": json.loads((source / "result.json").read_text()),
        "video_sha256": sha256(video),
        "evidence_scope": "simulation feedback visualization; not hardware RGB, force contact evidence, physical removal measurement or enterprise acceptance",
        "warnings": [
            "A held image can span a source-record gap; see sample_age_s in time_map.csv",
            "Process-face occlusion by the real supplied model is retained; zero visible stock pixels are not evidence of zero stock",
            "Saved inspection RGB snapshots can extend beyond the final serialized motion frame; see observations.json",
        ],
    }
    write_json(output / "provenance.json", provenance)
    print(
        json.dumps(
            {
                key: provenance[key]
                for key in [
                    "video",
                    "video_frame_count",
                    "encoded_duration_s",
                    "maximum_sample_age_s",
                ]
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model-manifest",
        type=Path,
        help="Reuse an exported model with matching recorded workpiece package",
    )
    parser.add_argument("--label", required=True)
    parser.add_argument("--source-step", type=float, default=0.4)
    parser.add_argument("--fps", type=float, default=10)
    parser.add_argument(
        "--width", type=int, default=800, help="Width of each view"
    )
    parser.add_argument(
        "--height", type=int, default=600, help="Height of each view"
    )
    parser.add_argument(
        "--start-s", type=float, help="Optional source simulation window"
    )
    parser.add_argument(
        "--end-s", type=float, help="Optional source simulation window"
    )
    parser.add_argument(
        "--contact-offset", type=float, nargs=3, default=[0.17, 0.28, 0.15]
    )
    parser.add_argument("--contact-fovy", type=float, default=38)
    parser.add_argument(
        "--limit-frames",
        type=int,
        help="Diagnostic subset; recorded honestly in provenance",
    )
    args = parser.parse_args()
    if args.fps <= 0 or args.width % 2 or args.height % 2:
        parser.error("fps must be positive and dimensions even")
    encode(args)


if __name__ == "__main__":
    main()
