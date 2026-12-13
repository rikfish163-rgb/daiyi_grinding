#!/usr/bin/env python3
"""在项目已安装环境中训练与评测 DefectUNet v2.1。"""

import os


def main():
    """先限制 CPU 数值库线程，再加载离线训练入口。"""
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):
        os.environ.setdefault(variable, "1")
    os.environ.setdefault("MUJOCO_GL", "egl")

    from daiyi_grinding import v2_1_microburr

    v2_1_microburr.main()


if __name__ == "__main__":
    main()
