"""Run an intervenable RGB-D/MuJoCo grinding loop with fresh motion evidence.

Run from the repository with the shared MuJoCo lock already held::

    MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 flock \
    runs/enterprise_offline_20261123/mujoco.lock \
    .venv/bin/python -m daiyi_grinding.closed_loop_demo

The plant uses generated thin excess on CAD 097. Reinspection consumes rendered
RGB-D and nominal CAD references only; stock statistics are evaluation evidence.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict
from pathlib import Path

from . import project
from .programmable_grinding import (
    GrindingStage,
    InterventionDirective,
    ProgrammableGrindingSession,
)

DEMO_OUTPUT = (
    project.RUNS
    / "enterprise_offline_20261123/dataset_scale_20261124/closed_loop_demo"
)
SEED = 120483
REMOVAL_RATE_MM_S = 0.009
ADAPTER_SCHEMA = "daiyi-live-mujoco-grinding-adapter-v1"


def _json_data(value):
    return json.loads(
        json.dumps(value, default=lambda item: item.tolist(), allow_nan=False)
    )


def observed_removal(before: dict, after: dict) -> dict:
    """Compare signed depth estimates at the same registered CAD anchors.

    A positive lower bound is the earlier interval's lower end minus the
    current interval's upper end, in millimetres. Missing anchors cannot prove
    removal and are excluded from the comparison.
    """
    previous = {row["id"]: row for row in before["regions"]}
    pairs = [
        (initial, current, initial_bounds[0] - current_bounds[1])
        for row in after["regions"]
        for initial, current, initial_bounds, current_bounds in zip(
            previous[row["id"]]["anchor_estimates_mm"],
            row["anchor_estimates_mm"],
            previous[row["id"]]["anchor_bounds_mm"],
            row["anchor_bounds_mm"],
            strict=True,
        )
        if initial is not None
        and current is not None
        and initial_bounds[0] is not None
        and current_bounds[1] is not None
    ]
    return {
        "paired_anchors": len(pairs),
        "mean_removed_mm": (
            sum(initial - current for initial, current, _ in pairs) / len(pairs)
            if pairs
            else None
        ),
        "maximum_removed_mm": max(
            (initial - current for initial, current, _ in pairs), default=None
        ),
        "maximum_removal_lower_bound_mm": max(
            (lower for _, _, lower in pairs), default=None
        ),
        "confirmed_removed_anchors": sum(lower > 0 for _, _, lower in pairs),
        "source": "new rendered depths at unchanged registered CAD anchors",
        "truth_used_for_measurement": False,
    }


class MujocoGrindingAdapter:
    """Bind programmable checkpoints to a live ESTUN simulation.

    The caller holds the shared MuJoCo lock for this object's entire lifetime.
    Planning always rebuilds and checks commands against current geometry and
    recipes. Complete source traces may have overlapping native subsegments;
    their exact recipes and source-coverage receipts remain bound to the plan.
    State snapshots use the existing MuJoCo integration-state format.
    """

    replay_only = False
    mode = "removal"
    removal_rate_mm_s = REMOVAL_RATE_MM_S

    def __init__(self, output: Path):
        from .workstation_model import Workstation
        from .workstation_motion import GeometricRemoval

        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.sim = Workstation(self.output, seed=SEED, case="thin")
        self.removal = GeometricRemoval(
            self.sim, rate_mm_s=self.removal_rate_mm_s
        )
        self.perception = {}
        self.targets = []
        self.baseline_quality = {}
        self.last_quality = {}
        self.plans = []
        self.executions = []
        self.reinspections = []
        self.revision = 0
        self.snapshot_index = 0

    def perceive(self) -> dict:
        """Acquire new six-view RGB-D detections and register observed anchors."""
        from .workstation_inspection import Inspection
        from .workstation_model import write_json

        inspection = Inspection(self.sim, SEED, prefix="initial_")
        regions, paths, _ = inspection.scan()
        if not paths:
            raise RuntimeError("The rendered thin seam produced no CAD paths")
        self.targets = _json_data(inspection.registered_targets())
        self.revision = inspection.revision
        paths = [
            {
                **path,
                "grasp_setup": self.sim.grasp_setup,
                "workpiece_id": self.sim.workpiece_id,
            }
            for path in paths
        ]
        self.perception = {
            "regions": regions,
            "paths": paths,
            "registered_targets": self.targets,
            "protected_points": _json_data(
                [
                    point
                    for points in inspection.review_points
                    for point in points
                ]
            ),
            "view_count": len(inspection.views),
            "source": "live fixed-camera MuJoCo RGB-D and measured encoder poses",
            "truth_used_for_inference": False,
        }
        self.baseline_quality, _ = self._scan_depth("baseline_")
        self.last_quality = self.baseline_quality
        write_json(self.output / "perception.json", self.perception)
        return {
            **self.perception,
            **{
                key: self.baseline_quality[key]
                for key in (
                    "overgrind",
                    "negative_limit_risk",
                    "invalid_observations",
                )
            },
        }

    def plan(self, paths: list[dict], *, round_index: int) -> dict:
        """Diagnose finite alternatives, then recover through segmented search."""
        from .planning_alternatives import (
            WorkstationAlternativePlanner,
            evaluate_planning_alternatives,
            generate_approach_candidates,
        )
        from .workstation_model import write_json
        from .workstation_planning import build_plan
        from .workstation_transfers import shorten_transfers

        plan_index = len(self.plans)
        candidates = generate_approach_candidates(
            paths,
            tool=self.sim.tool,
            search=self.sim.workpiece_package.contact_search,
            max_candidates=8,
        )
        alternatives = evaluate_planning_alternatives(
            paths,
            WorkstationAlternativePlanner(self.sim, self.mode),
            candidates=candidates,
        )
        diagnostics = self.output / f"plan_{plan_index:02d}_alternatives.json"
        write_json(
            diagnostics,
            _json_data(
                {
                    "status": alternatives.status,
                    "search_complete": alternatives.search_complete,
                    "attempts": alternatives.attempts,
                    "rejection": asdict(alternatives.rejection),
                    "scope": "eight declared candidate groups; a rejection does not establish global infeasibility",
                }
            ),
        )
        commands, admitted, checks = (
            alternatives.plan
            if alternatives.plan is not None
            else build_plan(self.sim, paths, self.mode)
        )
        requested = {path["segment_id"]: path for path in paths}
        accepted = _json_data(admitted)
        # The native planner proves interval coverage when a source is split.
        # Admission binds unchanged source recipes, not one command ID per source.
        admitted_sources = {path["source_segment_id"] for path in accepted}
        contracts_match = admitted_sources <= requested.keys() and all(
            all(
                path.get(key) == requested[path["source_segment_id"]].get(key)
                for key in (
                    "detection_id",
                    "kind",
                    "normal",
                    "recipe",
                    "material_allowance_mm",
                    "coordinate_frame",
                    "grasp_setup",
                    "workpiece_id",
                )
            )
            for path in accepted
        )
        if checks["passed"] and not contracts_match:
            raise ValueError(
                "The motion plan changed the requested CAD path or recipe"
            )
        unchanged = contracts_match and admitted_sources == requested.keys()
        if commands and checks["passed"] and unchanged:
            commands, admitted, checks = shorten_transfers(
                self.sim, commands, admitted, checks
            )
        complete = bool(
            commands
            and unchanged
            and checks["passed"]
            and checks.get("all_paths_passed")
            and checks.get("source_coverage_ratio", 0) >= 1 - 1e-8
        )
        receipt = _json_data(
            {
                "paths": paths if complete else [],
                "admitted_paths": admitted if complete else [],
                "commands": commands if complete else [],
                "preflight": {
                    **checks,
                    "passed": complete,
                    "fresh_motion_plan": complete,
                    "commands_executable": complete,
                    "requested_contract_preserved": unchanged,
                },
                "plan_index": plan_index,
                "round_index": round_index,
                "replay_only": False,
            }
        )
        self.plans.append(
            {
                "plan_index": plan_index,
                "round_index": round_index,
                "backend": (
                    "planning_alternatives"
                    if alternatives.plan is not None
                    else "segmented_recovery"
                ),
                "candidate_status": alternatives.status,
                "candidate_count": len(alternatives.attempts),
                "rejected_candidates": sum(
                    not attempt["passed"] for attempt in alternatives.attempts
                ),
                "rejection_counts": alternatives.rejection.counts,
                "diagnostics_file": str(diagnostics),
                "passed": complete,
                "source_coverage_ratio": checks.get("source_coverage_ratio", 0),
                "requested_path_count": len(paths),
                "admitted_path_count": len(admitted),
                "admitted_subsegment_count": checks.get(
                    "admitted_subsegment_count", 0
                ),
                "path_ids": [path["segment_id"] for path in paths],
                "feed_mm_s": [path["recipe"]["feed_mm_s"] for path in paths],
                "duration_s": checks.get("duration_s"),
                "commands_file": str(
                    self.output / f"plan_{plan_index:02d}.json"
                ),
            }
        )
        write_json(self.output / f"plan_{plan_index:02d}.json", receipt)
        return receipt

    def execute(self, planning: dict, *, round_index: int) -> dict:
        """Integrate fresh commands and require a checked return to the fixture."""
        import numpy as np

        from .workstation_model import write_json
        from .workstation_motion import execute

        commands = [
            {
                **command,
                "q": np.asarray(command["q"]),
                "pose": np.asarray(command["pose"]),
                "point": (
                    np.asarray(command["point"])
                    if command["point"] is not None
                    else None
                ),
            }
            for command in planning["commands"]
        ]
        result, self.removal = execute(
            self.sim,
            commands,
            self.mode,
            lambda state: None,
            realtime_factor=0,
            removal=self.removal,
            prefix=f"pass_{round_index:02d}_",
        )
        safe = bool(
            not result["interrupted"]
            and result["last_phase"] == "home"
            and self.sim.data.eq_active[self.sim.fixture_weld]
            and not self.sim.data.eq_active[self.sim.gripper_weld]
        )
        receipt = {
            **{
                key: result[key]
                for key in (
                    "simulation_steps",
                    "simulated_seconds",
                    "simulation_start_s",
                    "tracking_trace_p95_mm",
                    "surface_tracking_p95_mm",
                    "unexpected_contact_count",
                    "unexpected_contacts",
                    "joint_positions_teleported_during_execution",
                )
            },
            "round_index": round_index,
            "plan_index": planning["plan_index"],
            "motion_gate_passed": result["unexpected_contact_count"] == 0
            and all(
                result[key] is not None
                and result[key]
                < self.sim.cell_config["planning"]["tracking_p95_limit_mm"]
                for key in (
                    "tracking_trace_p95_mm",
                    "surface_tracking_p95_mm",
                )
            ),
            "execution_complete": safe,
            "safe_retracted": safe,
            "new_motion_executed": True,
            "replay_only": False,
            "truth_used_for_control": False,
        }
        self.executions.append(receipt)
        write_json(
            self.output / f"pass_{round_index:02d}_receipt.json", receipt
        )
        return receipt

    def _scan_depth(self, prefix: str) -> tuple[dict, list[dict]]:
        """Measure current geometry without consulting generated defect metadata."""
        import numpy as np
        from PIL import Image

        from .thin_reference import detect_thin_reference
        from .workstation_inspection import (
            BOUNDS,
            CELL_DETECTOR_CONFIG,
            MAX_REINSPECTION_DEPTH_FRAMES,
            Inspection,
            observed_normal_height_mm,
            sample_depth,
            surface_normals,
        )
        from .workstation_model import write_json
        from .workstation_quality import Reinspection

        tracker = Reinspection(
            self.targets,
            protected_zones=self.sim.workpiece_package.protected_zones,
            coordinate_frame=self.sim.workpiece_package.coordinate_frame,
            exclusion_radius_m=max(
                self.sim.tool.footprint_radius + 0.008, 0.015
            ),
        )
        rotation = Inspection(self.sim, SEED)
        sensor = self.sim.cell_config["camera"]
        signals, views = [], []
        frame_count = MAX_REINSPECTION_DEPTH_FRAMES
        tolerance = self.sim.cell_config["planning"][
            "target_remaining_height_mm"
        ]
        for index, angle in enumerate(
            self.sim.cell_config["turntable"]["angles_deg"]
        ):
            rotation.rotate(angle)
            rgb = self.sim.render()
            rendered_depth = self.sim.render(mode="depth")
            reference = self.sim.render(mode="depth", reference=True)
            segmentation = self.sim.render(mode="segmentation", reference=True)
            nominal_ids = [
                identity
                for identity in range(self.sim.model.ngeom)
                if self.sim.model.geom(identity).name.startswith("wp_")
            ]
            reference_mask = np.isin(segmentation[..., 0], nominal_ids)
            intrinsics, camera = self.sim.camera_info()
            depth, _, counts = sample_depth(
                rendered_depth,
                np.random.default_rng(
                    SEED + 15191 + (self.revision + index) * 991 + index * 33
                ),
                sensor["depth_noise_sigma_mm"] / 1000,
                sensor["dropout_probability"],
                frame_count,
            )
            detections, observation = detect_thin_reference(
                rgb,
                depth,
                reference,
                intrinsics,
                camera,
                inspection_bounds=BOUNDS,
                reference_object_mask=reference_mask,
                allow_sloped_surface=True,
                config=CELL_DETECTOR_CONFIG,
            )
            observation["normals"] = surface_normals(
                observation["reference_xyz"], camera
            )
            valid_counts = counts[observation["surface"]]
            if len(valid_counts):
                observation["noise_sigma_mm"] *= np.sqrt(
                    frame_count / valid_counts.min()
                )
            observation["depth_sample_counts"] = counts
            observation["depth_frame_count"] = frame_count
            excluded = np.zeros(depth.shape, dtype=bool)
            for detection in detections:
                excluded[tuple(detection.pixels.T)] = True
                height = observed_normal_height_mm(detection, observation)
                if height is not None and height > tolerance:
                    signals.append(
                        {
                            "view": index,
                            "kind": detection.kind,
                            "normal_height_mm": height,
                        }
                    )
            tracker.observe(observation, index, excluded_mask=excluded)
            name = f"{prefix}view_{index:02d}"
            Image.fromarray(rgb).save(self.output / f"{name}_rgb.png")
            np.savez_compressed(
                self.output / f"{name}_observation.npz",
                rgb=rgb,
                depth=depth.astype(np.float32),
                reference_depth=reference,
                K=intrinsics,
                T_workpiece_camera=camera,
                surface=observation["surface"],
                selection=observation["selection"],
                depth_sample_counts=counts,
                depth_frame_count=frame_count,
                measured_noise_sigma_mm=observation["noise_sigma_mm"],
                encoder_angle_deg=float(
                    np.rad2deg(self.sim.data.qpos[self.sim.table_qadr])
                ),
            )
            views.append(
                {
                    "index": index,
                    "simulation_time_s": float(self.sim.data.time),
                    "encoder_angle_deg": float(
                        np.rad2deg(self.sim.data.qpos[self.sim.table_qadr])
                    ),
                    "depth_frame_count": frame_count,
                    "observation_file": str(
                        self.output / f"{name}_observation.npz"
                    ),
                    "rgb_file": str(self.output / f"{name}_rgb.png"),
                }
            )
        rotation.rotate(360)
        self.revision += len(views)
        quality = tracker.report(tolerance, whole_workpiece_scan=True)
        quality["independent_geometric_signals"] = signals
        quality["observational_release"] &= not signals
        quality["source"] = "fresh fixed-camera RGB-D and nominal CAD reference"
        write_json(self.output / f"{prefix}quality.json", quality)
        write_json(self.output / f"{prefix}views.json", views)
        return quality, views

    def reinspect(self, *, round_index: int) -> dict:
        """Use new signed depth evidence to measure removal and bound follow-up."""
        quality, views = self._scan_depth(
            f"reinspection_{round_index + 1:02d}_"
        )
        self.reinspections.append(
            {
                "round_index": round_index,
                "quality": quality,
                "measured_removal": observed_removal(
                    self.last_quality, quality
                ),
                "views": views,
            }
        )
        self.last_quality = quality
        return quality

    def request_extra_views(
        self, *, stage: GrindingStage, round_index: int, count: int
    ) -> dict | None:
        """Keep this fixed six-view demonstration's acquisition contract."""
        return None

    def save_state(self) -> dict:
        """Save opaque plant geometry and integration state at a safe boundary."""
        import mujoco
        import numpy as np

        self.snapshot_index += 1
        path = self.output / f"plant_checkpoint_{self.snapshot_index:02d}.npz"
        state = np.empty(
            mujoco.mj_stateSize(
                self.sim.model, mujoco.mjtState.mjSTATE_INTEGRATION
            )
        )
        mujoco.mj_getState(
            self.sim.model,
            self.sim.data,
            state,
            mujoco.mjtState.mjSTATE_INTEGRATION,
        )
        np.savez_compressed(
            path,
            mj_state=state,
            mesh_vert=self.sim.model.mesh_vert,
            **{
                f"vertices_{index}": part["vertices"]
                for index, part in enumerate(self.removal.parts)
            },
        )
        return _json_data(
            {
                "schema": ADAPTER_SCHEMA,
                "seed": SEED,
                "case": "thin",
                "removal_rate_mm_s": self.removal_rate_mm_s,
                "snapshot_file": str(path),
                **{
                    key: getattr(self, key)
                    for key in (
                        "perception",
                        "targets",
                        "baseline_quality",
                        "last_quality",
                        "plans",
                        "executions",
                        "reinspections",
                        "revision",
                        "snapshot_index",
                    )
                },
            }
        )

    def restore_state(self, value: dict) -> None:
        """Restore the live plant and observations without executing a command."""
        import mujoco
        import numpy as np

        if (
            value.get("schema") != ADAPTER_SCHEMA
            or value.get("seed") != SEED
            or value.get("case") != "thin"
            or value.get("removal_rate_mm_s") != self.removal_rate_mm_s
        ):
            raise ValueError("The checkpoint belongs to a different plant")
        with np.load(value["snapshot_file"], allow_pickle=False) as saved:
            if saved["mesh_vert"].shape != self.sim.model.mesh_vert.shape or (
                saved["mj_state"].shape
                != (
                    mujoco.mj_stateSize(
                        self.sim.model, mujoco.mjtState.mjSTATE_INTEGRATION
                    ),
                )
            ):
                raise ValueError("The MuJoCo checkpoint shape changed")
            self.sim.model.mesh_vert[:] = saved["mesh_vert"]
            mujoco.mj_setState(
                self.sim.model,
                self.sim.data,
                saved["mj_state"],
                mujoco.mjtState.mjSTATE_INTEGRATION,
            )
            for index, part in enumerate(self.removal.parts):
                part["vertices"] = saved[f"vertices_{index}"].copy()
        for key in (
            "perception",
            "targets",
            "baseline_quality",
            "last_quality",
            "plans",
            "executions",
            "reinspections",
            "revision",
            "snapshot_index",
        ):
            setattr(self, key, _json_data(value[key]))
        mujoco.mj_forward(self.sim.model, self.sim.data)
        self.removal.changed = True
        self.removal.upload()

    def close(self) -> None:
        """Release EGL renderers after the caller finishes the locked run."""
        self.sim.close()


def _write_summary(output: Path, summary: dict) -> None:
    from .workstation_model import write_json

    write_json(output / "summary.json", summary)
    quality = summary["reinspections"][-1]["quality"]
    removal = summary["measured_removal"]
    rows = [
        "# MuJoCo 可编程磨削闭环",
        "",
        "可编程会话以新采集的 RGB-D 识别薄批缝，记录有限规划候选的拒绝原因，"
        "执行完整预检的实时运动，并在进给干预、暂停和检查点恢复后完成深度复检。",
        "",
        "| 项目 | 结果 |",
        "| --- | --- |",
        f"| 工况 / 种子 | thin / {summary['seed']} |",
        f"| 初始视角 / 区域 / 路径 | {summary['perception']['view_count']} / "
        f"{len(summary['perception']['regions'])} / "
        f"{len(summary['perception']['paths'])} |",
        f"| 有限材料去除速率 | {summary['removal_rate_mm_s']} mm/s |",
        f"| 实际执行轮数 / 回磨预算 | {summary['session']['completed_rounds']} / "
        f"{summary['session']['regrind_budget']} |",
        f"| 积分步数 | {sum(row['simulation_steps'] for row in summary['executions'])} |",
        f"| 确认材料减少的锚点 | {removal['confirmed_removed_anchors']} |",
        f"| 最大观测去除量 / 保守下界 | {removal['maximum_removed_mm']:.6f} / "
        f"{removal['maximum_removal_lower_bound_mm']:.6f} mm |",
        f"| 复检已验证 / 需回磨 / 不确定 / 缺观测区域 | "
        f"{quality['verified']} / {quality['needs_rework']} / "
        f"{quality['uncertain']} / {quality['insufficient']} |",
        f"| 终止原因 | {summary['session']['stop_reason']} |",
        f"| 仿真运动通过 | {summary['simulation_motion_passed']} |",
        f"| 磨后观测放行 | {summary['session']['observational_release']} |",
        "| 企业实测 | 待完成 |",
        "",
        "| 规划 | 执行轮 | 有限候选 / 拒绝 | 完整覆盖 | 后端 |",
        "| --- | --- | --- | --- | --- |",
        *[
            f"| {plan['plan_index']} | {plan['round_index']} | "
            f"{plan['candidate_count']} / {plan['rejected_candidates']} | "
            f"{plan['source_coverage_ratio']:.6f} | {plan['backend']} |"
            for plan in summary["plans"]
        ],
        "",
        "进给缩放在规划后与回磨前的安全边界生效，每次参数改变均重新规划。"
        "暂停检查点恢复保持相同积分时间，恢复动作本身不执行运动。",
        "",
        "## 产物",
        "",
        f"- 实时运行目录：`{summary['run_directory']}`",
        f"- 会话轨迹：`{summary['trace_file']}`",
        f"- 暂停检查点：`{summary['paused_checkpoint_file']}`",
        f"- 终态检查点：`{summary['terminal_checkpoint_file']}`",
        "- 运行目录保存每次规划的候选诊断、可执行命令、积分反馈、RGB-D 和有符号复检报告。",
        "",
        "## Limitations",
        "",
        "工况为人工生成的薄批缝，使用名义 CAD 配准、虚拟相机噪声和未标定的"
        "有限材料去除速率。观测放行覆盖六视角中的已注册区域；遮挡表面不构成"
        "全工件计量保证。企业真实工件、材料参数、力控和表面质量仍需实测。",
        "",
    ]
    (output / "summary.md").write_text("\n".join(rows), encoding="utf-8")


def run_demo(output: Path = DEMO_OUTPUT, *, regrind_budget: int = 1) -> dict:
    """Run fresh perception, intervened motion and bounded measured regrinding.

    Args:
        output: Destination under the current experiment directory. Each call
            retains its own new simulation directory.
        regrind_budget: Follow-up limit accepted by the programmable session.

    Returns:
        A finite summary separating motion, observational release and real
        enterprise acceptance. The caller must already hold the MuJoCo lock.
    """
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="simulation_", dir=output))
    adapter = MujocoGrindingAdapter(directory)
    try:
        session = ProgrammableGrindingSession(
            adapter, regrind_budget=regrind_budget
        )
        session.queue_directive(
            InterventionDirective(
                "adjust_feed_scale",
                {"feed_scale": 1.25},
                actor="demo",
                reason="Exercise fresh planning after a feed intervention",
            ),
            stage=GrindingStage.POST_PLANNING,
            round_index=0,
        )
        session.queue_directive(
            InterventionDirective(
                "pause", actor="demo", reason="Persist a safe live boundary"
            ),
            stage=GrindingStage.PRE_EXECUTION,
            round_index=0,
        )
        session.queue_directive(
            InterventionDirective(
                "adjust_feed_scale",
                {"feed_scale": 0.8},
                actor="demo",
                reason="Slow the bounded follow-up selected by signed depth",
            ),
            stage=GrindingStage.PRE_REGRIND,
            round_index=0,
        )
        paused = session.run()
        if paused["status"] != "PAUSED" or (
            paused["stage"] != GrindingStage.PRE_EXECUTION
        ):
            raise RuntimeError(
                f"The live plan did not reach its pause boundary: {paused}"
            )
        paused_checkpoint = directory / "paused_checkpoint.json"
        session.save_checkpoint(paused_checkpoint)
        before_reload = float(adapter.sim.data.time)
        session = ProgrammableGrindingSession.load_checkpoint(
            paused_checkpoint, adapter=adapter
        )
        reload = {
            "simulation_time_before_s": before_reload,
            "simulation_time_after_s": float(adapter.sim.data.time),
            "status": session.status,
            "executions_before_resume": len(adapter.executions),
        }
        session.resume(actor="demo", reason="Resume the restored live plant")
        result = session.run()
        trace = directory / "session_trace.json"
        session.write_trace(trace)
        terminal_checkpoint = directory / "terminal_checkpoint.json"
        session.save_checkpoint(terminal_checkpoint)
        summary = {
            "schema": "daiyi-live-closed-loop-demo-v1",
            "seed": SEED,
            "case": "thin",
            "simulator": "live MuJoCo ESTUN iER220-2700 carrying CAD 097",
            "replay_only": False,
            "removal_rate_mm_s": adapter.removal_rate_mm_s,
            "run_directory": str(directory),
            "session": result,
            "perception": adapter.perception,
            "plans": adapter.plans,
            "checkpoint_reload": reload,
            "executions": adapter.executions,
            "reinspections": adapter.reinspections,
            "measured_removal": observed_removal(
                adapter.baseline_quality, adapter.last_quality
            ),
            "simulation_motion_passed": bool(adapter.executions)
            and all(row["motion_gate_passed"] for row in adapter.executions),
            "enterprise_acceptance_pending": True,
            "truth_used_for_control": False,
            "trace_file": str(trace),
            "paused_checkpoint_file": str(paused_checkpoint),
            "terminal_checkpoint_file": str(terminal_checkpoint),
        }
        _write_summary(directory, summary)
        _write_summary(output, summary)
        return summary
    finally:
        adapter.close()


def main() -> None:
    """Run the fixed reproducible example under the caller's MuJoCo lock."""
    summary = run_demo()
    print(
        json.dumps(
            {
                "summary_file": str(DEMO_OUTPUT / "summary.json"),
                "session": summary["session"],
                "measured_removal": summary["measured_removal"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
