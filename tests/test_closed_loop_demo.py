"""Real rendered-depth, motion and intervention integration under mujoco.lock."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from daiyi_grinding.closed_loop_demo import (
    MujocoGrindingAdapter,
    run_demo,
)
from daiyi_grinding.programmable_grinding import ProgrammableGrindingSession


class PartialAdmissionTests(unittest.TestCase):
    def test_omitted_source_blocks_motion_and_preserves_diagnostic(self):
        from daiyi_grinding import planning_alternatives as alt
        from daiyi_grinding.workstation_model import DEFAULT_WORKPIECE_PACKAGE

        with tempfile.TemporaryDirectory() as directory:
            adapter = object.__new__(MujocoGrindingAdapter)
            adapter.output = Path(directory)
            adapter.plans = []
            adapter.sim = SimpleNamespace(
                tool=None, workpiece_package=DEFAULT_WORKPIECE_PACKAGE
            )
            sources = [
                {"segment_id": k, "recipe": {"feed_mm_s": 4.0}} for k in (1, 2)
            ]
            retained = [{**sources[0], "source_segment_id": 1}]
            checks = {
                "passed": True,
                "all_paths_passed": False,
                "source_coverage_ratio": 0.5,
                "rows": [
                    {
                        "segment_id": 2,
                        "status": "blocked",
                        "reason": "segment time limit",
                    }
                ],
            }
            rejected = alt.PlanningAlternativesResult(
                "rejected", None, None, (), alt.PlanningRejectionSummary(), True
            )
            with (
                patch.object(
                    alt, "generate_approach_candidates", return_value=[]
                ),
                patch.object(alt, "WorkstationAlternativePlanner"),
                patch.object(
                    alt, "evaluate_planning_alternatives", return_value=rejected
                ),
                patch(
                    "daiyi_grinding.workstation_planning.build_plan",
                    return_value=([{"segment_id": 1}], retained, checks),
                ),
            ):
                receipt = adapter.plan(sources, round_index=0)
                self.assertFalse(receipt["preflight"]["passed"])
                self.assertEqual(receipt["commands"], [])
                self.assertEqual(receipt["preflight"]["rows"], checks["rows"])
                retained[0]["recipe"] = {"feed_mm_s": 8.0}
                with self.assertRaisesRegex(
                    ValueError, "changed the requested CAD path or recipe"
                ):
                    adapter.plan(sources, round_index=0)


class BudgetStopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory(prefix="daiyi-budget-stop-")
        cls.addClassCleanup(directory.cleanup)
        cls.summary = run_demo(Path(directory.name), regrind_budget=0)

    def test_measured_excess_stops_at_the_budget_without_a_second_execution(
        self,
    ):
        summary = self.summary
        self.assertEqual(summary["session"]["status"], "DONE")
        self.assertEqual(
            summary["session"]["stop_reason"], "pass_budget_exhausted"
        )
        self.assertEqual(summary["session"]["completed_rounds"], 1)
        self.assertEqual(len(summary["executions"]), 1)
        self.assertFalse(summary["session"]["observational_release"])
        self.assertGreater(
            summary["reinspections"][0]["quality"]["needs_rework"], 0
        )
        trace = json.loads(Path(summary["trace_file"]).read_text())
        self.assertFalse(
            any(row["stage"] == "PRE_REGRIND" for row in trace["checkpoints"])
        )


class LiveClosedLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory(prefix="daiyi-loop-test-")
        cls.addClassCleanup(directory.cleanup)
        cls.output = Path(directory.name)
        cls.summary = run_demo(cls.output)
        cls.trace = json.loads(Path(cls.summary["trace_file"]).read_text())

    def test_perception_uses_new_rendered_rgb_depth_and_observed_cad_paths(
        self,
    ):
        summary = self.summary
        self.assertFalse(summary["replay_only"])
        self.assertEqual(summary["perception"]["view_count"], 6)
        self.assertGreater(len(summary["perception"]["paths"]), 0)
        self.assertTrue(
            all(
                row["kind"] == "seam" and row["normal_height_mm"] > 0.3
                for row in summary["perception"]["regions"]
            )
        )
        directory = Path(summary["run_directory"])
        with np.load(
            directory / "initial_view_00_observation.npz", allow_pickle=False
        ) as observation:
            self.assertEqual(observation["rgb"].shape, (768, 1024, 3))
            self.assertEqual(observation["depth"].shape, (768, 1024))
            self.assertGreater(
                np.count_nonzero(
                    observation["reference_object_mask"]
                    & np.isfinite(observation["depth"])
                    & (
                        observation["reference_depth"] - observation["depth"]
                        > 0.0003
                    )
                ),
                0,
            )
        self.assertFalse(summary["perception"]["truth_used_for_inference"])

    def test_real_candidate_rejections_recover_to_complete_motion_plans(self):
        plans = self.summary["plans"]
        self.assertGreaterEqual(len(plans), 3)
        self.assertTrue(any(plan["rejected_candidates"] for plan in plans))
        self.assertTrue(
            any(plan["backend"] == "segmented_recovery" for plan in plans)
        )
        for plan in plans:
            with self.subTest(plan=plan["plan_index"]):
                self.assertTrue(plan["passed"])
                self.assertAlmostEqual(plan["source_coverage_ratio"], 1)
                diagnostics = json.loads(
                    Path(plan["diagnostics_file"]).read_text()
                )
                self.assertEqual(len(diagnostics["attempts"]), 8)
                self.assertTrue(
                    any(
                        attempt["minimum_clamp_belt_clearance_mm"] is not None
                        for attempt in diagnostics["attempts"]
                    )
                )
                receipt = json.loads(Path(plan["commands_file"]).read_text())
                self.assertTrue(receipt["preflight"]["fresh_motion_plan"])
                self.assertTrue(
                    receipt["preflight"]["requested_contract_preserved"]
                )
                self.assertGreater(len(receipt["commands"]), 0)
                requested = {
                    path["segment_id"]: path for path in receipt["paths"]
                }
                self.assertEqual(
                    {
                        path["source_segment_id"]
                        for path in receipt["admitted_paths"]
                    },
                    set(requested),
                )
                for admitted in receipt["admitted_paths"]:
                    source = requested[admitted["source_segment_id"]]
                    self.assertEqual(admitted["recipe"], source["recipe"])
                    self.assertEqual(
                        admitted["material_allowance_mm"],
                        source["material_allowance_mm"],
                    )
                    self.assertAlmostEqual(admitted["source_coverage_ratio"], 1)

    def test_feed_edits_replan_and_checkpoint_loading_executes_no_motion(self):
        plans = self.summary["plans"]
        self.assertEqual(plans[0]["round_index"], 0)
        self.assertEqual(plans[1]["round_index"], 0)
        self.assertEqual(plans[0]["path_ids"], plans[1]["path_ids"])
        np.testing.assert_allclose(
            plans[1]["feed_mm_s"], np.asarray(plans[0]["feed_mm_s"]) * 1.25
        )
        self.assertEqual(self.summary["executions"][0]["plan_index"], 1)
        reload = self.summary["checkpoint_reload"]
        self.assertEqual(reload["status"], "PAUSED")
        self.assertEqual(reload["executions_before_resume"], 0)
        self.assertEqual(
            reload["simulation_time_before_s"],
            reload["simulation_time_after_s"],
        )
        self.assertEqual(
            sum(
                event["action"] == "intervention_applied"
                and event["directive"]["action"] == "pause"
                for event in self.trace["events"]
            ),
            1,
        )
        self.assertEqual(self.summary["session"]["feed_scale"], 0.8)

    def test_mujoco_integration_removes_material_measured_by_new_depths(self):
        summary = self.summary
        self.assertTrue(summary["simulation_motion_passed"])
        for execution in summary["executions"]:
            self.assertGreater(execution["simulation_steps"], 0)
            self.assertGreater(execution["simulated_seconds"], 0)
            self.assertTrue(execution["new_motion_executed"])
            self.assertTrue(execution["execution_complete"])
            self.assertTrue(execution["safe_retracted"])
            self.assertEqual(execution["unexpected_contact_count"], 0)
            self.assertLess(execution["surface_tracking_p95_mm"], 1.0)
            self.assertFalse(
                execution["joint_positions_teleported_during_execution"]
            )
            self.assertNotIn("removal", execution)
        removal = summary["measured_removal"]
        self.assertGreater(removal["confirmed_removed_anchors"], 0)
        self.assertGreater(removal["maximum_removal_lower_bound_mm"], 0.05)
        self.assertFalse(removal["truth_used_for_measurement"])
        before = (
            Path(summary["run_directory"]) / "baseline_view_00_observation.npz"
        )
        after = summary["reinspections"][-1]["views"][0]["observation_file"]
        with (
            np.load(before, allow_pickle=False) as initial,
            np.load(after, allow_pickle=False) as final,
        ):
            self.assertFalse(np.array_equal(initial["rgb"], final["rgb"]))

    def test_signed_reinspection_triggers_one_bounded_regrind_then_verifies(
        self,
    ):
        summary = self.summary
        self.assertGreater(
            summary["reinspections"][0]["quality"]["needs_rework"], 0
        )
        followup = next(
            row
            for row in self.trace["checkpoints"]
            if row["stage"] == "PRE_REGRIND"
        )
        self.assertTrue(followup["controller_decision"]["can_regrind"])
        self.assertGreater(len(followup["candidate_path_ids"]), 0)
        self.assertEqual(summary["session"]["completed_rounds"], 2)
        self.assertLessEqual(
            len(summary["executions"]), summary["session"]["regrind_budget"] + 1
        )
        self.assertEqual(summary["session"]["status"], "DONE")
        self.assertEqual(
            summary["session"]["stop_reason"], "observed_regions_verified"
        )
        self.assertTrue(summary["session"]["observational_release"])
        self.assertTrue(summary["enterprise_acceptance_pending"])
        for reinspection in summary["reinspections"]:
            quality = reinspection["quality"]
            self.assertFalse(quality["truth_used_for_decision"])
            self.assertFalse(quality["overgrind"])
            self.assertFalse(quality["negative_limit_risk"])
            self.assertFalse(quality["invalid_observations"])
            self.assertTrue(
                all(
                    row["observed_anchors"] == row["anchors"]
                    for row in quality["regions"]
                )
            )

    def test_restored_live_reinspection_cannot_access_ground_truth(self):
        class UnavailableTruth:
            def __iter__(self):
                raise AssertionError("Reinspection read generated defect truth")

            def get(self, *args):
                raise AssertionError("Reinspection read stock truth")

        directory = Path(
            tempfile.mkdtemp(prefix="truth_free_", dir=self.output)
        )
        adapter = MujocoGrindingAdapter(directory)
        try:
            restored = ProgrammableGrindingSession.load_checkpoint(
                self.summary["terminal_checkpoint_file"], adapter=adapter
            )
            self.assertEqual(restored.status, "DONE")
            adapter.sim.private_defects = UnavailableTruth()
            adapter.sim.evaluation_stock = UnavailableTruth()
            adapter.removal = UnavailableTruth()
            quality = adapter.reinspect(round_index=2)
            self.assertTrue(quality["observational_release"])
            self.assertFalse(quality["truth_used_for_decision"])
            self.assertEqual(
                quality["verified"],
                len(self.summary["perception"]["registered_targets"]),
            )
        finally:
            adapter.close()


if __name__ == "__main__":
    unittest.main()
