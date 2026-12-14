"""Versioned job presets for supported CAD, fixture and sensor combinations."""

import argparse
import hashlib
import json
import math

from . import project
from .workpiece_packages import load_workpiece_package

JOB_FILE = project.ROOT / "config/workstation_jobs.json"
JOB_FIELDS = ("case", "detector", "tool", "views")


def positive_removal_rate(value):
    """Decode a finite, positive synthetic normal-depth rate in mm/s."""
    rate = float(value)
    if not math.isfinite(rate) or rate <= 0:
        raise argparse.ArgumentTypeError("去除率必须是有限正数，单位 mm/s")
    return rate


def station_parser(description, *, mode, max_passes, removal_rate):
    """Share station options while keeping each fixture's defaults explicit."""
    from .workstation_defects import WORKSTATION_CASES

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--seed", type=int, default=7007)
    parser.add_argument("--case", choices=WORKSTATION_CASES, default="mixed")
    parser.add_argument(
        "--mode", choices=("removal", "clearance"), default=mode
    )
    parser.add_argument("--views", choices=("single", "multi"), default="multi")
    parser.add_argument(
        "--max-passes", type=int, choices=(1, 2, 3), default=max_passes
    )
    parser.add_argument(
        "--removal-rate-mm-s",
        type=positive_removal_rate,
        default=removal_rate,
        help="仿真假定法向去除率（mm/s），按实际工具足迹与积分时长累积",
    )
    return parser


def job_profiles():
    return json.loads(JOB_FILE.read_text())


def job_profile(name):
    if name is None:
        return None
    if not isinstance(name, str):
        raise ValueError("工件配置须为已登记的名称")
    row = job_profiles().get(name)
    if row is None:
        raise ValueError("当前工作站未登记该工件和工装组合")
    load_workpiece_package(row["cad_id"])
    digest = hashlib.sha256(
        json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return {**row, "id": name, "sha256": digest}
