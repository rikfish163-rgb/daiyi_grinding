"""Shared CPU settings and exclusive MuJoCo access."""

import fcntl
import os
from contextlib import contextmanager

from . import project

RUN_ROOT = project.RUNS / "enterprise_offline_20261123"
MUJOCO_LOCK = RUN_ROOT / "mujoco.lock"
CPU_ENVIRONMENT = {
    "MUJOCO_GL": "egl",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}


def require_cpu_environment():
    """Check launch settings before creating a reproducible trial."""
    for name, expected in CPU_ENVIRONMENT.items():
        if os.environ.get(name) != expected:
            raise RuntimeError(f"Expected {name}={expected}")


@contextmanager
def simulation_lock(*, already_held=False, wait=False):
    """Serialize simulation unless the caller explicitly owns the lock."""
    os.environ.update(CPU_ENVIRONMENT)
    if already_held:
        yield
        return
    MUJOCO_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with MUJOCO_LOCK.open("a+") as stream:
        mode = fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB
        fcntl.flock(stream, mode)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)
