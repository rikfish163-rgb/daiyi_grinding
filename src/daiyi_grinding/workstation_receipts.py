"""Offline acceptance of integrated workstation motion and terminal hold."""

import math
from numbers import Real


def check_station_motion(sim, feedback):
    """Assess the new receipt and measured hold before any new scan or motion."""
    terminal = {
        "fixture_attached": bool(sim.data.eq_active[sim.fixture_weld]),
        "grasp_attached": bool(sim.data.eq_active[sim.gripper_weld]),
    }
    return check_motion_receipt(
        feedback, terminal, sim.cell_config["planning"]["tracking_p95_limit_mm"]
    )


def check_motion_receipt(
    feedback: dict, terminal_state: dict, tracking_limit_mm: float
) -> dict:
    """Check both measured P95 values and the completed fixture return.

    Args:
        feedback: Original integrated execution receipt, without recomputing
            its measured tracking or contact statistics.
        terminal_state: Measured workstation state at the end of execution.
        tracking_limit_mm: Existing positive workstation P95 limit in mm.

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

    def valid_p95(value):
        return (
            isinstance(value, Real)
            and not isinstance(value, bool)
            and math.isfinite(value)
            and 0 <= value < tracking_limit_mm
        )

    checks = {
        "trace_tracking_p95_valid_and_below_limit": valid_p95(
            feedback.get("tracking_trace_p95_mm")
        ),
        "surface_tracking_p95_valid_and_below_limit": valid_p95(
            feedback.get("surface_tracking_p95_mm")
        ),
        "no_unexpected_contact": feedback.get("unexpected_contact_count") == 0,
        "not_interrupted": feedback.get("interrupted") is False,
        "last_phase_home": feedback.get("last_phase") == "home",
        "fixture_attached": terminal_state.get("fixture_attached") is True,
        "grasp_released": terminal_state.get("grasp_attached") is False,
    }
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
