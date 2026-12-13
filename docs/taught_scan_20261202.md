# 单件随臂示教扫描与根部原始观测验证

本入口实现 097 单工件的随臂 3D 相机示教采集、实得相机位姿融合、
根部局部缺测切段、原几何识别和现有可介入会话接续。采集和加工均为
MuJoCo 离线仿真，`enterprise_measured=false`。默认固定相机与转盘入口保持原行为。

阶段一和 2026-11-26 组会要求先用几何方法跑通单件流程，并支持人工确认微调。
2026-11-24 缺测实验区分“截面有点”和“根部有原始支持”：54 个局部缺测条件
中，全截面检查均跨过缺口，根部检查均得到两段；9 个完整条件保持连续。
本次只复用该记录的轴向半窗 0.25 mm、截面半径 0.65 mm 和根部采样间隔
0.25 mm，不调整已有几何识别或运动验收门限。这些参数来自样件 01 的局部
窗口，尚未在真实 097 工件标定。

只读获取的正文和日期证据保存在
[`sources_134146_167398`](../runs/enterprise_offline_20261123/taught_scan_20261202/sources_134146_167398/)：
`project_meetings.json`、`stage_one.json`、`missing_observations.json`。

## 输入、坐标与拒绝条件

[`src/daiyi_grinding/taught_scan/`](../src/daiyi_grinding/taught_scan/)
为独立模块。`CapturedView` 保存 RGB-D、正常 CAD 参考和掩膜、内参、
实得 `T_workpiece_camera` / `T_world_camera`、请求与实得六轴弧度值和
积分时刻。深度是光学坐标的正 Z，单位为米。`T_parent_camera` 将相机
坐标映射到对应父坐标；外部变换须为有限的刚体矩阵。

仿真安装为夹具侧方的 0.25 kg 相机外壳，`T_gripper_camera` 在 manifest
中保存。这是虚拟安装和标定假设，不能替代实机安装、手眼标定或 TCP 标定。
示教目标来自正常 CAD 和既有工位目标，不读取生成缺陷根部。
每个候选保留 IK 结果、端点碰撞和不可达原因。实际采集复用现有
`Commands`、C1 关节曲线、完整连续预检和伺服积分；端点存在非预期碰撞、
相机反馈位置误差超过 0.4 mm 或姿态误差超过 0.6°时不采集。
夹具保持工件、抓手释放，采集后实际返回 home 才允许接续。

融合使用每帧实得相机变换，不使用示教目标或请求关节替代反馈。
`fused_cloud.npz` 保留每个原始工件点、视角身份、原像素与 voxel 归属；
voxel 均值只作展示。NaN、缺测和 CAD 投影不补成支持点。
每个根部内部采样都回查原始点的局部轴向薄片和截面距离，缺支持即切开。
滤波前、滤波后及人工编辑后的规划入口均重新检查原始支持，保留原有
约 1.5 mm 的规划节点间隔。`root_support.json` 保存密集采样和见证索引。

正常结构保护、法向高度判断、ROI 工具边距、review 足迹和整站运动预检
复用既有实现。人工 ROI 也经过这些判断。有限示教视角没有全件覆盖证明，
本入口的 `observational_release` 保持 false；运动通过和企业实物验收分开报告。

## 运行与会话接续

每条命令使用新输出目录。CLI 默认不阻塞取锁；`--wait-for-lock` 加入共享
MuJoCo 队列。已经由外层运行器持锁时使用 `--mujoco-lock-held`，避免重复取锁。
离线识别和原始支持对照在采集释放锁后运行。

```bash
MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m daiyi_grinding.taught_scan \
  --wait-for-lock --case thin --seed 120483 \
  --view-count 6 --width 1536 --height 1152 \
  --output runs/enterprise_offline_20261123/taught_scan_20261202/thin_example_new

MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m daiyi_grinding.taught_scan \
  --wait-for-lock --case normal --seed 120483 \
  --view-count 6 --width 1536 --height 1152 \
  --output runs/enterprise_offline_20261123/taught_scan_20261202/normal_example_new

MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m daiyi_grinding.taught_scan \
  --acquisition runs/enterprise_offline_20261123/taught_scan_20261202/thin_example_new \
  --execute --wait-for-lock \
  --output runs/enterprise_offline_20261123/taught_scan_20261202/continuous_example_new
```

`--acquisition` 重放保存的原始测量；`--execute` 通过
`create_taught_session` 恢复该采集的积分和余料网格检查点，进入既有
`step_next()` / `approve_regions()` / `split_segment()` /
`set_segment_params()` 接口。CLI 示例的批准、几何切段、进给系数 0.9 和
正法向偏置 0.02 mm 均标为 scripted offline operator，
`actual_person_reviewed=false`；介入日志保存前后参数，不声称真人完成审核。
示例在审核后重载持久会话，实际执行后对同一磨后几何重新按示教位采集。
`reload_taught_session` 从 `taught_scan_input.json` 重建相同采集来源和后端。

完整输入先选观测中最长受支持路径，再沿该观测路径删除 1.0 mm 的局部
轴向窗口和半径 1.1 mm 内的原始返回；稀疏输入每视角保留 2.0 mm 网格中
的一个原始点。三种条件保持相同相机反馈。对照同时保存
全截面支持诊断和八个展示 voxel 起点；全截面诊断不进入加工判断。

主要产物：

| 文件或目录 | 核对内容 |
| --- | --- |
| `invocation.json` | 命令、单线程环境、源码 SHA-256 |
| `teaching.json` | 候选位姿、IK 与端点可达 / 拒绝原因 |
| `capture/pose_*/motion.json` | 实际走位、反馈误差、原始观测路径 |
| `capture/pose_*/observation.npz` | RGB-D、实得相机位姿与关节反馈 |
| `capture/*execution.csv`、`replay.json` | 积分运动和实得相机状态 |
| `manifest.json`、`acquisition_state.npz` | 同工件状态接续输入 |
| `complete/`、`occluded/`、`sparse/` | 几何识别、受支持路径和保护结果 |
| `root_comparison/` | 同根线三条件原始支持及八个网格起点对照 |
| `operator_session/` | 持久会话、介入、规划、实际执行与同点终检 |
| `result.json`、`failure.json` | 通过结果或实际失败，均保留 |

## 已实测的小样与问题

首次非阻塞采集
[`probe_135225_428073/failure.json`](../runs/enterprise_offline_20261123/taught_scan_20261202/probe_135225_428073/failure.json)
因共享锁忙而退出。随后一次阻塞 flock 的
[`probe_141114_982722/teaching.json`](../runs/enterprise_offline_20261123/taught_scan_20261202/probe_141114_982722/teaching.json)
实际取得锁：front_upper IK 收敛，但旧相机安装侵入 `rob_link4_col`，
端点拒绝，采到 0 帧。修复将安装移到夹具侧方，没有排除碰撞对。

[`probe_mount_side_v1/result.json`](../runs/enterprise_offline_20261123/taught_scan_20261202/probe_mount_side_v1/result.json)
在 640×480 单视角下完成真实走位和采集：front_upper 到位，
相机位置反馈误差 0.029960 mm，90001 个原始工件点，返回 home 成功。
几何登记 4 个候选，24 条受支持短片；最长片约 0.249822 mm。
该分辨率和距离下的沿根部原始采样不足以保持长根线连续，本次保留碎片结果，
没有放宽 0.25 mm 轴向半窗。此小样的局部删除只去掉 1 个返回，
不能充当完整的长根部缺口对照；后续多视角验证使用相同门限和更密原始采样。

会话示例曾调用不存在的 `advance()`。覆盖无可批准路径的行为测试先复现
`AttributeError`，改为公开 `step_next()` 后，11 项本模块测试通过。
测试覆盖实得位姿融合、NaN 不补支持、voxel 起点、非刚体输入、
粗节点内部缺测、正常结构与人工 ROI 保护、缺口不桥接和无候选不伪造执行。

## 五个实际视角与三条件对照

正式薄批缝输入位于
[`thin_multiview_v1`](../runs/enterprise_offline_20261123/taught_scan_20261202/thin_multiview_v1/)；
正常工况位于
[`normal_multiview_v1`](../runs/enterprise_offline_20261123/taught_scan_20261202/normal_multiview_v1/)。
两者均使用 seed 120483、1536×1152、同一虚拟安装和六个 CAD 示教候选。
rear 按既有 IK 门限拒绝，位置残差 18.90 mm、姿态残差 34.41°，
没有用该请求姿态制造观测。其余五位经过实际积分后采集，
各位非预期接触数均为 0，返回 home 反馈误差为 0.026200 mm。

| 实际视角 | 原始工件点 | 相机反馈位置误差 mm | 姿态误差 ° |
| --- | ---: | ---: | ---: |
| front_upper | 518390 | 0.029960 | 0.001682 |
| front_lower | 1048355 | 0.029894 | 0.000865 |
| front_left | 615376 | 0.028053 | 0.000457 |
| front_right | 903343 | 0.027730 | 0.001469 |
| top | 958632 | 0.032675 | 0.001545 |

薄批缝在五视角登记为 1 个 seam，法向高度分位数为 0.365060 mm，
识别长度为 82.185444 mm，接纳的三条原始支持路径长度分别为
32.961548、32.961552 和 23.972044 mm。正常工况得到 0 个候选、
0 条路径和 0 个非法观测，没有创建加工候选。

以下使用同一条 32.961552 mm 观测根线，内部检查 133 个根部采样：

| 条件 | 原始点 | 支持 / 缺支持采样 | 连续根段 | 全截面诊断支持 |
| --- | ---: | ---: | ---: | ---: |
| 完整 | 4044096 | 133 / 0 | 1 | 133 / 133 |
| 局部根部缺测 | 4044052 | 130 / 3 | 2 | 133 / 133 |
| 2 mm 稀疏 | 318258 | 79 / 54 | 22 | 118 / 133 |

局部缺测从实际原始返回中删除 44 个点，两段各长 15.981359 mm；
完整输入没有缺支持，未发生同样切段。全截面诊断在缺口处仍有点，
本次根部判断拒绝用那些点跨过缺口。重新跑原几何检测得到完整 3 条路径、
局部缺测 4 条路径、稀疏 15 条路径；同根线支持表用于区分几何检测重新
分组与原始根部连续性，不能把两种段数混成一项。
八个 voxel 起点在每一条件下均得到相同原始见证索引和同样的支持判断。

原始对照、融合点与根段保存在
[`root_comparison/comparison.json`](../runs/enterprise_offline_20261123/taught_scan_20261202/thin_multiview_v1/root_comparison/comparison.json)。
汇总为
[`input_comparison.json`](../runs/enterprise_offline_20261123/taught_scan_20261202/analysis_evidence_v1/input_comparison.json)，
下图及 PDF 从保存的原始支持报告生成：

![同一根线的原始观测支持与缺口切段](../runs/enterprise_offline_20261123/taught_scan_20261202/analysis_evidence_v1/raw_root_support_v2.png)

```bash
.venv/bin/python \
  runs/enterprise_offline_20261123/taught_scan_20261202/analysis_evidence_v1/reproduce_root_plot.py \
  --input runs/enterprise_offline_20261123/taught_scan_20261202/thin_multiview_v1/root_comparison/comparison.json \
  --output runs/enterprise_offline_20261123/taught_scan_20261202/analysis_evidence_v1/root_plot_new.png
```

连续会话的首次材料检查点与采集结束的 `mj_state`、`mesh_vert` 逐元素相同，
最大状态差为 0；五帧初始测量的全部字段与原始采集逐项相同。核对结果保存在
[`same_state_initial_audit.json`](../runs/enterprise_offline_20261123/taught_scan_20261202/analysis_evidence_v1/same_state_initial_audit.json)。
该检查核对输入接续身份，不从生成根部或缺陷标签作检测和控制判断。
30 项相关感知 / 复拍 / 原始支持测试、两项选定文件 Ruff 检查、
模块编译和 `/tmp` 下 CLI 导入均通过，命令与日志位于
[`verification_v1/checks.json`](../runs/enterprise_offline_20261123/taught_scan_20261202/verification_v1/checks.json)。

## 同件确认、实际加工与两种终检

[`continuous_thin_v1/operator_session`](../runs/enterprise_offline_20261123/taught_scan_20261202/continuous_thin_v1/operator_session/)
从 `thin_multiview_v1` 的实际采集检查点开始。初始 1 个区域、3 条路径；
脚本批准区域 1，将路径 2 按弧长 0.5 切为子段 4、5，再将子段 4 的
进给系数设为 0.9、正法向偏置设为 0.02 mm。审核后重载，同状态重规划、
连续预检和实际伺服积分完成四段，父段 2 保留 `superseded` 历史。
审批、切段和微调是离线脚本操作，`actual_person_reviewed=false`。

| 实际执行段 | 积分步数 | trace 跟踪 P95 mm | 工件表面跟踪 P95 mm | 非预期接触 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 61175 | 0.072259 | 0.112969 | 0 |
| 4 | 60324 | 0.083860 | 0.119638 | 0 |
| 5 | 59100 | 0.080032 | 0.115629 | 0 |
| 3 | 60965 | 0.078384 | 0.117819 | 0 |

四段合计 241564 步，仿真运动门通过。各段几何余料接触计时为
8.54、6.49、6.08、7.20 s；前三段工具力接触时长为 0，第四段为 0.002 s、
峰值 17.994566 N。此例使用既有几何扫掠去除，未设置有限材料去除率，
这些几何接触时间与工具力采样不能认定实机接触工艺或力控已经验证。
本次未修改接触工艺、换夹或砂带控制。

磨后五个示教位重新实际采集当前几何，共 4044102 个原始点。
初始登记的 96 个 CAD 锚点全部可测，区域为 `verified`，
有符号区间范围为 [-0.263992, 0.243016] mm；没有回磨、不确定、过磨、
负边界风险或非法观测。因范围为 `limited_view_or_roi`，五视角
`observational_release=false` 保持不变。

此长进程在 `RESCANNED` 后曾遇到共享模块滚动修改造成的懒导入错误：
已加载旧 `workstation_quality`，再加载更新后的 `workstation_run` 时找不到
`register_scan_paths`。原
[`failure.json`](../runs/enterprise_offline_20261123/taught_scan_20261202/continuous_thin_v1/failure.json)
和四段实际回执保留。共享模块匹配后，新进程从已持久化 `RESCANNED` 只执行
终检判定，进入 `DONE / reinspection_requires_review`；材料检查点及 SHA、
执行历史、已完成段和两次扫描均未变化，没有重复加工。恢复记录为
[`continuous_thin_resume_v1/result.json`](../runs/enterprise_offline_20261123/taught_scan_20261202/continuous_thin_resume_v1/result.json)。

```bash
MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python \
  runs/enterprise_offline_20261123/taught_scan_20261202/analysis_evidence_v1/resume_session.py \
  --session runs/enterprise_offline_20261123/taught_scan_20261202/continuous_thin_v1/operator_session \
  --output runs/enterprise_offline_20261123/taught_scan_20261202/resume_decision_new
```

该恢复命令仅适用于仍处于 `RESCANNED` 的持久状态；已完成的 `DONE` 保持不变。
独立复跑正常连续示例使用前述 `--execute` 新目录，不需要故意制造导入错误。

随后新增独立的标准固定相机整件终检入口：

```bash
MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m daiyi_grinding.taught_scan.full_reinspection \
  --session runs/enterprise_offline_20261123/taught_scan_20261202/continuous_thin_v1/operator_session \
  --wait-for-lock \
  --output runs/enterprise_offline_20261123/taught_scan_20261202/full_reinspection_new
```

[`full_reinspection_same_state_v1`](../runs/enterprise_offline_20261123/taught_scan_20261202/full_reinspection_same_state_v1/)
加载原磨后 `material_000041.npz`，保留随臂相机安装与物料状态，
不把新初始化的未磨几何当作复检输入。采集前核对 `mj_state`、
`mesh_vert` 和全部余料部件逐项相同，最大状态差为 0，
仿真时刻为 622.676 s，工件仍由夹具保持。

标准固定相机实际编码器角度为约 0、59.999306、119.999306、
179.999306、239.999306、299.999306°；每视角采 9 个独立深度帧，共 54 帧。
既有六视角门、原登记点 [-0.3, 0.3] mm 门限和独立几何信号共同判定，
没有新候选、路径或独立超差信号。原 96 锚点全部可测，区域 `verified`，
最终区间 [-0.075218, 0.073271] mm，整件观测放行。
`source_preserved=true`；源示教会话仍为原 `DONE` 和五视角未放行，
没有回写或将有限视角改称整件。

| 同一登记区域 | 初始示教观测 | 磨后示教观测 | 同磨后状态固定相机整件观测 |
| --- | ---: | ---: | ---: |
| 登记 / 可测锚点 | 96 / 96 | 96 / 96 | 96 / 96 |
| 状态 | needs_rework | verified | verified |
| 最小有符号下界 mm | -0.085989 | -0.263992 | -0.075218 |
| 最大有符号上界 mm | 0.681404 | 0.243016 | 0.073271 |
| 覆盖范围 | limited_view_or_roi | limited_view_or_roi | six_view |
| 整件观测放行 | false | false | true |

初始列是对原始初扫测量用同一登记锚点重放量测，未重新生成工件。
三份报告的全部 96 个 CAD 点逐项相同；
[`same_point_registration.json`](../runs/enterprise_offline_20261123/taught_scan_20261202/chain_evidence_v1/same_point_registration.json)
和同目录 CSV 保存每个点的坐标、法向、三次估计与区间。
[`continuous_chain_summary.json`](../runs/enterprise_offline_20261123/taught_scan_20261202/chain_evidence_v1/continuous_chain_summary.json)
汇总实际回执、原始支持重新核对和两种终检口径；
`executed_path_original_support.json` 明确标为运行后对相同原始点云的核对，
四个已执行路径均无缺支持。

![同一 96 锚点的加工前后与整件有符号区间](../runs/enterprise_offline_20261123/taught_scan_20261202/chain_evidence_v1/same_point_intervals.png)

```bash
.venv/bin/python \
  runs/enterprise_offline_20261123/taught_scan_20261202/analysis_evidence_v1/reproduce_anchor_plot.py \
  --input runs/enterprise_offline_20261123/taught_scan_20261202/chain_evidence_v1/same_point_registration.json \
  --output runs/enterprise_offline_20261123/taught_scan_20261202/chain_evidence_v1/anchor_plot_new.png
```

该完整链为离线仿真。虚拟手眼安装、深度不确定度、实物法向余量、
材料去除率与企业型面验收仍需要现场独立测量。

最终检查为 34 项相关测试（其中本模块 15 项）和 4 项默认 mock 会话回归，
选定源码与测试的 Ruff check / format、模块编译、从 `/tmp` 导入两个 CLI
全部通过。缺失磨后检查点拒绝创建新工件、有限视角 `DONE` 保留原结论、
人工编辑后的原始支持规划检查均有覆盖。检查期间源码哈希不变，命令、
单线程环境、退出码和日志保存于
[`verification_v3/checks.json`](../runs/enterprise_offline_20261123/taught_scan_20261202/verification_v3/checks.json)。
15 项示教测试也在全仓验证中通过。[全仓验证日志](../runs/enterprise_offline_20261123/integration_20261202/verify_01.log)
整件终检实跑后只补充了新入口的环境和源码哈希元数据；原
`full_reinspection_same_state_v1/invocation.json` 保留实跑时版本，
没有回填后来新增字段。最终数据入口和同件状态核对为
[`运行索引`](../runs/enterprise_offline_20261123/taught_scan_20261202/README.md)。
