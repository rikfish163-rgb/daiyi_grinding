"""Offline acceptance of integrated workstation motion and terminal hold."""

import math
from numbers import Real


def valid_tracking_error(value, limit):
    """Only measured finite, nonnegative errors strictly below the limit pass."""
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0 <= value < limit
    )


def recorded_motion_passed(execution):
    """Read an optional station gate for archives predating motion receipts."""
    if "motion_receipt" not in execution:
        return None
    receipt = execution["motion_receipt"]
    if not isinstance(receipt, dict) or not isinstance(
        receipt.get("passed"), bool
    ):
        raise ValueError("Invalid motion_receipt.passed")
    return receipt["passed"]


def check_station_motion(sim, feedback, *, mode=None):
    """Assess the new receipt and measured hold before any new scan or motion."""
    terminal = {
        "fixture_attached": bool(sim.data.eq_active[sim.fixture_weld]),
        "grasp_attached": sim.gripper_weld is not None
        and bool(sim.data.eq_active[sim.gripper_weld]),
    }
    return check_motion_receipt(
        feedback,
        terminal,
        sim.cell_config["planning"]["tracking_p95_limit_mm"],
        clearance=mode == "clearance",
    )


def check_motion_receipt(
    feedback: dict,
    terminal_state: dict,
    tracking_limit_mm: float,
    *,
    clearance: bool = False,
) -> dict:
    """Check both measured P95 values and the completed fixture return.

    Args:
        feedback: Original integrated execution receipt, without recomputing
            its measured tracking or contact statistics.
        terminal_state: Measured workstation state at the end of execution.
        tracking_limit_mm: Existing positive workstation P95 limit in mm.
        clearance: Require a measured zero count of tool contact steps.

    Returns:
        Acceptance and named failed checks. Missing or nonfinite tracking,
        equality with the limit, incomplete motion or an unverified fixture
        return is rejected. This function creates no simulation or commands.
    """
    if (
        not isinstance(tracking_limit_mm, Real)
        or isinstance(tracking_limit_mm, bool)
        or not math.isfinite(tracking_limit_mm)
        or tracking_limit_mm <= 0
    ):
        raise ValueError("Motion tracking limit must be finite and positive")

    def zero_count(field):
        count = feedback.get(field)
        return type(count) is int and count == 0

    checks = {
        "trace_tracking_p95_valid_and_below_limit": valid_tracking_error(
            feedback.get("tracking_trace_p95_mm"), tracking_limit_mm
        ),
        "surface_tracking_p95_valid_and_below_limit": valid_tracking_error(
            feedback.get("surface_tracking_p95_mm"), tracking_limit_mm
        ),
        "no_unexpected_contact": zero_count("unexpected_contact_count"),
        "not_interrupted": feedback.get("interrupted") is False,
        "last_phase_home": feedback.get("last_phase") == "home",
        "fixture_attached": terminal_state.get("fixture_attached") is True,
        "grasp_released": terminal_state.get("grasp_attached") is False,
    }
    if clearance:
        checks["no_tool_contact"] = zero_count("tool_contact_steps")
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "failed_checks": [
            name for name, passed in checks.items() if not passed
        ],
        "tracking_limit_mm": float(tracking_limit_mm),
        "tracking_comparison": "finite and 0 <= P95 < existing limit",
        "tracking_trace_p95_mm": feedback.get("tracking_trace_p95_mm"),
        "surface_tracking_p95_mm": feedback.get("surface_tracking_p95_mm"),
        "simulation_or_commands_created": False,
    }
