"""Counterexamples for complete offline workstation motion acceptance."""

import copy
import unittest
from types import SimpleNamespace

from daiyi_grinding.workstation_receipts import (
    check_motion_receipt,
    check_station_motion,
    recorded_motion_passed,
)


class MotionReceiptTests(unittest.TestCase):
    def setUp(self):
        self.feedback = {
            "tracking_trace_p95_mm": 0.2,
            "surface_tracking_p95_mm": 0.3,
            "unexpected_contact_count": 0,
            "interrupted": False,
            "last_phase": "home",
        }
        self.terminal_state = {
            "fixture_attached": True,
            "grasp_attached": False,
        }

    def test_complete_measured_motion_and_fixture_return_pass(self):
        result = check_motion_receipt(self.feedback, self.terminal_state, 1.0)
        self.assertTrue(result["passed"])
        self.assertEqual(result["failed_checks"], [])

    def test_only_legacy_records_can_omit_the_entire_motion_receipt(self):
        self.assertIsNone(recorded_motion_passed({}))
        for value in (None, {}, {"passed": 1}, {"passed": "false"}):
            with self.assertRaises(ValueError):
                recorded_motion_passed({"motion_receipt": value})

    def test_surface_p95_does_not_hide_failed_trace_tracking(self):
        self.feedback["tracking_trace_p95_mm"] = 1.1
        result = check_motion_receipt(self.feedback, self.terminal_state, 1.0)
        self.assertFalse(result["passed"])
        self.assertEqual(
            result["failed_checks"],
            ["trace_tracking_p95_valid_and_below_limit"],
        )

    def test_reinspection_uses_live_hold_and_both_measured_errors(self):
        sim = SimpleNamespace(
            fixture_weld=1,
            gripper_weld=0,
            data=SimpleNamespace(eq_active=[0, 1]),
            cell_config={"planning": {"tracking_p95_limit_mm": 0.5}},
        )
        self.assertTrue(check_station_motion(sim, self.feedback)["passed"])
        self.feedback["tracking_trace_p95_mm"] = 0.5
        self.assertFalse(check_station_motion(sim, self.feedback)["passed"])
        sim.data.eq_active[:] = [1, 0]
        self.assertIn(
            "fixture_attached",
            check_station_motion(sim, self.feedback)["failed_checks"],
        )

    def test_equal_missing_and_nonfinite_p95_are_rejected(self):
        for field in ("tracking_trace_p95_mm", "surface_tracking_p95_mm"):
            for value in (1.0, None, float("nan"), float("inf"), -0.1):
                feedback = {**self.feedback, field: value}
                with self.subTest(field=field, value=value):
                    self.assertFalse(
                        check_motion_receipt(
                            feedback, self.terminal_state, 1.0
                        )["passed"]
                    )

    def test_tracking_success_does_not_hide_incomplete_motion_or_contact(self):
        for field, value in (
            ("interrupted", True),
            ("unexpected_contact_count", 1),
            ("unexpected_contact_count", False),
            ("last_phase", "trace"),
        ):
            with self.subTest(field=field):
                feedback = {**self.feedback, field: value}
                self.assertFalse(
                    check_motion_receipt(feedback, self.terminal_state, 1.0)[
                        "passed"
                    ]
                )

    def test_clearance_requires_explicit_zero_tool_contact_steps(self):
        for steps in (None, False, 1):
            feedback = {**self.feedback, "tool_contact_steps": steps}
            result = check_motion_receipt(
                feedback, self.terminal_state, 1.0, clearance=True
            )
            self.assertEqual(result["failed_checks"], ["no_tool_contact"])

    def test_home_requires_measured_fixture_hold_and_grasp_release(self):
        for state in (
            {"fixture_attached": False, "grasp_attached": False},
            {"fixture_attached": True, "grasp_attached": True},
            {},
        ):
            with self.subTest(state=state):
                self.assertFalse(
                    check_motion_receipt(self.feedback, state, 1.0)["passed"]
                )

    def test_receipt_and_terminal_state_are_not_modified(self):
        feedback = copy.deepcopy(self.feedback)
        state = copy.deepcopy(self.terminal_state)
        check_motion_receipt(feedback, state, 1.0)
        self.assertEqual(feedback, self.feedback)
        self.assertEqual(state, self.terminal_state)


if __name__ == "__main__":
    unittest.main()
