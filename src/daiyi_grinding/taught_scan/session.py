"""Optional taught-scan backend for the existing operator session and planner."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..workstation_session import (
    SessionSafetyError,
    _MujocoBackend,
    create_session,
    load_session,
)
from .capture import (
    TaughtPose,
    acquire_views,
    simulation_lock,
    write_json,
)
from .cloud import CapturedView, FusedCloud, split_supported_root
from .inspection import analyze_views, root_guard


class TaughtScanBackend(_MujocoBackend):
    """Continue one measured virtual casting, using the default machining gates."""

    def __init__(
        self,
        directory,
        config,
        checkpoint,
        *,
        acquisition,
        mujoco_lock_held=False,
        wait_for_lock=False,
    ):
        import mujoco

        from ..workstation_model import Workstation

        self.acquisition = Path(acquisition).resolve()
        manifest = json.loads(
            (self.acquisition / "manifest.json").read_text(encoding="utf-8")
        )
        if (
            manifest["workpiece_id"] != config["workpiece_id"]
            or manifest["seed"] != config["seed"]
            or manifest["case"] != config["case"]
            or config["grasp_setup"] != "original"
        ):
            raise ValueError("示教采集与会话工件、seed、工况和夹姿须一致")
        self.program = [
            TaughtPose(row["view_id"], np.asarray(row["q"]))
            for row in manifest["program"]
        ]
        self.width, self.height = manifest["width"], manifest["height"]
        self.camera_mount = np.asarray(manifest["T_gripper_camera"])
        self.initial_replay = checkpoint is None
        if self.initial_replay and not manifest["return_home"]["reached"]:
            raise SessionSafetyError("原始采集未实际返回 home，不能接续加工")
        self._lock = simulation_lock(
            already_held=mujoco_lock_held, wait=wait_for_lock
        )
        self._lock.__enter__()
        try:
            super().__init__(
                directory,
                config,
                checkpoint,
                workstation_factory=lambda *args, **options: Workstation(
                    *args, **options, camera_mount=self.camera_mount
                ),
            )
            if checkpoint is None:
                with np.load(
                    self.acquisition / "acquisition_state.npz",
                    allow_pickle=False,
                ) as state:
                    expected = mujoco.mj_stateSize(
                        self.sim.model,
                        mujoco.mjtState.mjSTATE_INTEGRATION,
                    )
                    if (
                        state["mj_state"].shape != (expected,)
                        or state["mesh_vert"].shape
                        != self.sim.model.mesh_vert.shape
                        or not np.array_equal(
                            state["camera_mount"], self.camera_mount
                        )
                    ):
                        raise SessionSafetyError("采集检查点与随臂模型不一致")
                    self.sim.model.mesh_vert[:] = state["mesh_vert"]
                    mujoco.mj_setState(
                        self.sim.model,
                        self.sim.data,
                        state["mj_state"],
                        mujoco.mjtState.mjSTATE_INTEGRATION,
                    )
                mujoco.mj_forward(self.sim.model, self.sim.data)
        except BaseException:
            if hasattr(self, "sim"):
                self.sim.close()
            self._lock.__exit__(None, None, None)
            raise

    def scan(self, output, **options):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        if options["angles_deg"] is not None:
            raise ValueError("随臂示教采集不接受固定相机转台角度参数")
        if options["extra_frames"]:
            raise ValueError("该示教后端尚未接入同位独立复拍帧")
        if self.initial_replay:
            manifest = json.loads(
                (self.acquisition / "manifest.json").read_text(encoding="utf-8")
            )
            views = [
                CapturedView.load(self.acquisition / name)
                for name in manifest["observations"]
            ]
            source = "first measured taught acquisition and its same-state checkpoint"
            self.initial_replay = False
        else:
            views, records, self.removal = acquire_views(
                self.sim,
                self.program,
                output / "capture",
                width=self.width,
                height=self.height,
                seed=self.config["seed"] + options["revision"] * 991,
                removal=self.removal,
                publish=options["publish"],
            )
            write_json(output / "measured_motion.json", records)
            home = json.loads(
                (output / "capture" / "return_home.json").read_text(
                    encoding="utf-8"
                )
            )
            if not home["reached"]:
                raise SessionSafetyError("复检采集未实际返回 home，停止接续")
            source = "new taught views of the current integrated/removal state"
        result = analyze_views(
            views,
            output / "analysis",
            revision=options["revision"],
            targets=options["targets"],
            permitted_paths=options["permitted_paths"],
        )
        result["observations"] = [
            "analysis/" + name for name in result["observations"]
        ]
        result["perception"]["acquisition_source"] = source
        self.last_phase = "home"
        return result

    def _current_cloud(self):
        state = json.loads(
            (self.directory / "session_state.json").read_text(encoding="utf-8")
        )
        snapshot = self.directory / state["scan_snapshot"]
        return FusedCloud.load(snapshot.parent / "analysis" / "fused_cloud.npz")

    def scan_fixed_camera(self, output, **options):
        """Inspect the restored current stock through the standard fixed camera."""
        return super().scan(output, **options)

    def plan(self, path):
        """Recheck raw witnesses after human edits, then use the existing planner."""
        parts, report = split_supported_root(
            path["nominal_xyz"], self._current_cloud()
        )
        if report["unsupported_samples"] or len(parts) != 1:
            return (
                [],
                [],
                {
                    "passed": False,
                    "blocked_count": 1,
                    "reason": "人工微调后的根部缺少原始测点支持，拒绝跨过缺口",
                    "root_support": report,
                },
            )
        commands, admitted, planned = super().plan(path)
        return commands, admitted, {**planned, "root_support": report}

    def manual_region(self, roi_spec, observation_path):
        """Manual saved-view selection retains root and normal-structure guards."""
        records = []
        cloud = self._current_cloud()
        registration = super().manual_region(
            roi_spec,
            observation_path,
            root_support=root_guard(cloud, records),
        )
        admitted = []
        for path in registration["paths"]:
            segments, report = split_supported_root(path["nominal_xyz"], cloud)
            for part in segments:
                if len(part) >= 2:
                    admitted.append(
                        {
                            **path,
                            "xyz": part.tolist(),
                            "nominal_xyz": part.tolist(),
                            "root_support_source": (
                                "current taught scan original measured points"
                            ),
                            "raw_root_support": report,
                        }
                    )
        if not admitted:
            raise SessionSafetyError("人工 ROI 根部没有连续原始观测支持")
        return {
            **registration,
            "paths": admitted,
            "raw_root_support_checks": records,
        }

    def close(self):
        try:
            super().close()
        finally:
            self._lock.__exit__(None, None, None)


def taught_backend_factory(
    acquisition, *, mujoco_lock_held=False, wait_for_lock=False
):
    """Bind durable sensor inputs; a session reload restores the same backend."""
    acquisition = Path(acquisition).resolve()

    def factory(directory, config, checkpoint):
        return TaughtScanBackend(
            directory,
            config,
            checkpoint,
            acquisition=acquisition,
            mujoco_lock_held=mujoco_lock_held,
            wait_for_lock=wait_for_lock,
        )

    return factory


def create_taught_session(
    acquisition,
    session_dir,
    *,
    max_passes=1,
    mujoco_lock_held=False,
    wait_for_lock=False,
):
    """Create the existing session without changing its default configuration."""
    acquisition = Path(acquisition).resolve()
    manifest = json.loads(
        (acquisition / "manifest.json").read_text(encoding="utf-8")
    )
    session = create_session(
        session_dir=session_dir,
        seed=manifest["seed"],
        case=manifest["case"],
        mode="removal",
        max_passes=max_passes,
        backend_factory=taught_backend_factory(
            acquisition,
            mujoco_lock_held=mujoco_lock_held,
            wait_for_lock=wait_for_lock,
        ),
    )
    write_json(
        session.directory / "taught_scan_input.json",
        {
            "acquisition": str(acquisition),
            "source_manifest": str(acquisition / "manifest.json"),
            "same_workpiece_state_checkpoint": str(
                acquisition / "acquisition_state.npz"
            ),
            "truth_used_for_control": False,
        },
    )
    return session


def reload_taught_session(
    session_dir, *, mujoco_lock_held=False, wait_for_lock=False
):
    """Restore persisted taught inputs and the existing intervention semantics."""
    source = json.loads(
        (Path(session_dir) / "taught_scan_input.json").read_text(
            encoding="utf-8"
        )
    )
    return load_session(
        session_dir,
        backend_factory=taught_backend_factory(
            source["acquisition"],
            mujoco_lock_held=mujoco_lock_held,
            wait_for_lock=wait_for_lock,
        ),
    )
