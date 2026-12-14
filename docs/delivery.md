# 离线打磨仿真交付说明

交付日期为 2026 年 12 月 14 日。代码版本以当前 Git 提交为准，历史结果各自保留原始配置与来源。面向演示可直接打开[视频和结果目录](../artifacts/README.md)，面向开发先读[工程结构](architecture.md)和[复现命令](../README.md#快速开始)。

## 交付范围

- 清点 `runs/` 和 `results/` 下的 17 个 MP4 文件。周报和工作报告中的一段回放内容相同，共保留 16 段，含 9 段主要演示和 7 段历史导出、试拍或中断片段。新增的 15 段放在 `artifacts/videos/`，由 Git LFS 管理。原 FR5 演示保持原路径。
- 清点两目录下的 `result.json` 和 `summary.json`，排除 `runs/verification-*` 临时自检目录。957 份有效文件对应 562 种不同内容。采集任务 `company_expansion_20261202/acquisition/matrix_02` 的汇总为空，清单的 `excluded` 保留中断说明。重复运行、调参和失败记录均不能用来推算独立工件成功率。
- 另收录 `scores.json`、`benchmark.json`、`comparison.json` 等评测结果。早期缺陷实验的 [966 份逐样本指标](../artifacts/results/perception/defect_study_20261118/metrics_by_sample.json)按原路径汇总，每项保留原文件摘要。`learning/new_data_smoke_benchmark/report.json` 也是空文件，没有计入评测。
- [交付清单](../artifacts/manifest.json)索引 1,050 个文件，包含结果、视频、配置、轨迹、部分反馈、历史基线、测试样本与冻结模型。键为仓库相对路径，`source` 为原始位置，`also_from` 指向同内容副本。`bytes` 和 `sha256` 用于核对下载内容。原始记录内部的绝对路径保持不变。
- 本地保留全量 RGB-D、训练集、逐步回放、临时日志和实验辅助脚本。新克隆可以运行两个工位和核验已发布记录。依赖历史数据的训练、诊断与视频重新渲染仍需要原实验盘。`attachments/` 和 `feishu_docs/` 中的参考资料不计入自研仿真视频。

## 下载与检查

在安装 Git LFS 并按首页创建 `.venv` 后，从仓库根目录执行。若 MP4 只有百余字节，请先拉取 LFS 对象。校验程序检查文件列表、长度、SHA-256 和 JSON 可解析性，`--decode` 额外逐帧读取全部视频并核对帧数。

```bash
git lfs pull --include="artifacts/videos/**,assets/cad/**"
.venv/bin/python scripts/verify_artifacts.py --decode
.venv/bin/python -m ruff check src tests scripts/verify_artifacts.py
.venv/bin/python -m ruff format --check src tests scripts/verify_artifacts.py
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p runs/enterprise_offline_20261123
flock runs/enterprise_offline_20261123/mujoco.lock bash scripts/verify.sh
```

完整下载后应校验 1,050 个文件、16 段视频和 8,102 帧。感知入口自检固定种子 7，混合件应生成 14 条路径，正常件应生成 0 条。重新运行时创建独立目录，避免覆盖已有证据。

## 核对判据

| 检查 | 复核记录 | 结论 |
| --- | --- | --- |
| 转台 097 空走，种子 7007 | [本次复跑](../artifacts/results/station/delivery_20261214_01/clearance/result.json) · [轨迹](../artifacts/results/station/delivery_20261214_01/clearance/pass_00_paths.json) | 5 处合成缺陷，覆盖 1,139/1,139 个超差顶点，两组磨头接触步数均为零。仅第一阶段轨迹验收通过 |
| 021 换件空走 | [主平面检测](../artifacts/results/station/turntable_20261213/validation_02/021_plane/result.json) | 覆盖 167/167 个超差顶点。适用范围限于可观测水平面 |
| 097 模拟去除 | [首磨](../artifacts/results/station/turntable_20261213/validation_02/097_removal/result.json) · [低去除率回磨](../artifacts/results/station/turntable_20261213/validation_02/097_wear/result.json) | 前者一轮复检通过，后者两轮通过，最终合成余量峰值分别约 0.172 mm 和 0.139 mm |
| 抓件空走 | [毛刺 9202](../artifacts/results/station/framework_check_20261213_01/grasp/result.json) · [薄余量 120483](../artifacts/results/station/framework_check_20261213_01/grasp_thin/result.json) | 毛刺仅 2/3 段通过，第 2 段耗尽 12 秒规划预算。薄余量 4/4 段通过，未验证材料去除 |
| 过早放行 | [精细模式 131205](../artifacts/results/station/precision_20261213_01/holdout_mixed_131205/result.json) | 观测放行，事后几何峰值仍有 0.4385 mm，整件目标未通过 |

`motion_gate_passed` 描述运动检查，`stage_one_passed` 描述转台空走验收，`observational_release` 描述磨后观测放行，`goal_complete` 还要求满足事后仿真评价。`enterprise_validated` 未通过。工具代理几何、相机外参和材料去除率均待现场标定。不得将模拟配方或轨迹直接下发实机。

## 更新交付

新批次保留运行编号和未通过案例。先核对原始结果与对应视频，再按现有目录职责归档。用原始字节计算摘要，登记来源、字节数与视频帧数，更新索引，执行校验并检查 `git lfs ls-files`。代码、模型登记和依赖的样本随同交付，原始运行目录与本机环境文件保持不入库。
