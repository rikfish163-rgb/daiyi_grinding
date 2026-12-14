# 离线打磨仿真交付说明

交付日期为 2026 年 12 月 14 日。代码版本以当前 Git 提交为准，历史结果各自保留原始配置与来源。面向演示可直接打开[视频和结果目录](../artifacts/README.md)，面向开发先读[工程结构](architecture.md)和[复现命令](../README.md#快速开始)。

## 交付范围

- [12 段 ESTUN 视频](../artifacts/README.md)包括 5 段主要演示和 7 段历史导出、试拍或中断片段，全部由 Git LFS 管理。原始相机观测和视频回放不等于企业现场实测。
- [模型目录](../assets/ier220_workstation/README.md)包含两个完整工位快照、四个基础装配和五个独立工件。XML 使用相对路径，需保留配套网格。
- [CAD 逐样本指标](../artifacts/results/perception/defect_study_20261118/metrics_by_sample.json)涵盖 280 条初次对照与 336 条细缝对照。每条保留源记录摘要。重复采集和同一零件的不同视角不能累加为独立工件数。
- [交付清单](../artifacts/manifest.json)按仓库路径记录来源、字节数与 SHA-256。`selection` 描述筛选范围，`source_sha256` 对应筛选前的原件，`sha256` 对应交付内容。历史目录摘要只统计保留的 35 个来源。早期统计的审计回执仅适用于原始运行。`excluded` 记录两个空文件。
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

完整下载后应校验 1,024 个文件、12 段视频和 3,223 帧。ESTUN 抓件工位自检采用种子 7007，混合件检出 4 个信号并生成 8 条路径，正常件为 0 个信号和 0 条路径。两项只做感知和规划。重新运行时创建独立目录，避免覆盖已有证据。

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
