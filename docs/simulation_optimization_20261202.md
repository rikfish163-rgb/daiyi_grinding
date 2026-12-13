# 单工件采集与打磨仿真实验（2026-12-02）

11 月 24 日组会要求在一件工件上走完采集、规划和轨迹执行，复核工装尺寸及相机干涉。11 月 26 日把阶段目标定为随臂 3D 相机示教采集、点云融合、几何检测、人工确认和路径微调。12 月 2 日查阅的两个会议索引中，11 月 26 日为最近一次。实验使用企业 CAD、合成缺陷和离线 MuJoCo 工位。[会议原文与版本](../runs/enterprise_offline_20261123/integration_20261202/meeting_sources.json)

## 磨削与复检

主站为 ESTUN iER220-2700 携件到固定砂带。环境为 Python 3.12.7、MuJoCo 3.17.0、EGL，CPU 数值库各用一条线程。位置和轨迹用米计算，表中余量与跟踪误差用毫米表示。登记点用新采的 RGB-D 深度复测，以有符号余量区间是否落在 ±0.30 mm 内判定。下表两件的余料均按实际积分位姿和有限去除率更新。

| 工件与输入 | 运动实跑 | 磨后观测 |
| --- | --- | --- |
| 097 断续批缝，种子 97101，首次登记 2 区、34 点 | 转台依次到 90°、80°、82°，携同一工件到固定砂带。三次运动共 276,495 步、552.990 s，表面跟踪 P95 分别为 0.0377、0.0919、0.0894 mm，意外接触均为 0 | 终检六视角测到 51/51 个登记点，4/4 区合格，无新增超限信号。终检区间总包络 [−0.12691, 0.29884] mm，整件观测放行 |
| 021 企业底座，顶面 2 mm 轨迹，3 个加工点、2 个两侧对照点 | 正常件加工指令 0 条。模拟凸起首磨 58,320 步、回磨 164,482 步，表面跟踪 P95 分别为 0.1263、0.0969 mm，意外接触均为 0 | 终检 5/5 点可测。加工区区间 [−0.0315, 0.0305] mm，两侧对照区 [−0.0349, 0.0242] mm，2/2 区通过 |

097 的首条轨迹长 1.044 mm，首磨后原 34 个点全部合格，最高上界由 0.4061 降至 0.1398 mm。整件复扫又在两处发现 7 次超限信号，高分辨率复测确认 13 个正余量点。原 90° 转运姿态会使机械臂第 4、6 连杆相碰。80° 和 82° 夹姿分别加工 3.337、4.729 mm 两段，中间重新采深度。最终最接近上限的区域距 0.30 mm 仅 0.00116 mm。将原始登记点、轨迹和夹姿单独打包后再次运行，三次积分步数和 51 点终检记录逐项相同。[样例输入](../config/registered_regrind_097.json) · [原转运点回放](../runs/enterprise_offline_20261123/registered_regrind_20261202/transfer_01/source_1.json) · [独立复跑](../runs/enterprise_offline_20261123/registered_regrind_20261202/portable_07/summary.json) · [六视角终检](../runs/enterprise_offline_20261123/registered_regrind_20261202/portable_07/survey_02_quality.json)

![四个区域加工前与六视角终检的有符号余量区间](../runs/enterprise_offline_20261123/integration_20261202/registered_stock.png)

两件均用 0.009 mm/s 的模拟去除率。097 三趟实际位姿扫到余料分别为 45.58、52.69、72.09 s，首趟求解器记录力接触 0 s。021 两轮扫到余料 157.32 s，开口 STL 的动力学沿用来源场景给定的 65 kg 负载与三个 1.5 kg·m² 主惯量。去除率、负载和夹姿待实物标定。[021 同率复现实验](../runs/enterprise_offline_20261123/cad021_20261202/common_rate_02/report.md)

### 随臂相机示教与人工确认

097 薄批缝，种子 120483。相机随臂按 6 个示教位移动，5 个实际到位，后方视角因逆解误差 18.90 mm、34.41° 停止。5 个可达视角在 1536 × 1152 分辨率下采得 4,044,096 个工件点，几何检测得到 1 个候选、3 条路径。同条件正常件生成 0 个候选和 0 条路径。

在同一条 32.962 mm 根线上，完整观测的 133 个位置都有原始点支持，得到 1 段。局部删除 44 个点后，有 3 个位置缺测，路径断成 2 段。按 2 mm 体素下采样后，有 54 个位置缺测，路径断成 22 段。

脚本通过人工审核接口确认候选，切开最长段，将其中一段的进给调到原来的 90%，沿法向偏移 +0.02 mm。实际执行 4 段，共积分 241,564 步，意外接触 0 次，表面跟踪 P95 为 0.1130–0.1196 mm。本例按磨具扫过的几何范围去除余料。磨后五视角复测通过原登记区。终检时曾因模块版本不一致中断，从同一磨后状态恢复后完成判定，执行记录仍为 4 段。[示教采集与复现命令](taught_scan_20261202.md) · [同件恢复回执](../runs/enterprise_offline_20261123/taught_scan_20261202/continuous_thin_resume_v1/result.json)

随后恢复同一工件的磨后网格、关节和余料状态，用固定相机独立完成六视角终检，每个视角采 9 帧深度。原 96 个登记点全部测到，余量区间总包络 [−0.0752, 0.0733] mm，独立超限信号 0 个，新加工路径 0 条，整件观测放行。[同件六视角终检与检查点比对](../runs/enterprise_offline_20261123/taught_scan_20261202/full_reinspection_same_state_v1/result.json)

### 9501 三段轨迹的砂带和小磨轮加工

三段轨迹共 28.85976 mm。270° 夹姿下，固定砂带走完第 3 段和第 2 段的前 6.18017 mm，合计 16.62834 mm，覆盖 57.62%。复测原 25 点，第 2、3 段对应区合格，第 1 段仍有 8 点超限。[砂带单独加工](../runs/enterprise_offline_20261123/coverage9501_20261202/admitted270_motion_reinspection_02/report.md)

将同一工件转回原夹姿，用工位已有的 Ø45 × 18 mm 固定小磨轮走完第 1 段和第 2 段尾部。第 2 段重叠的 3 mm 只计一次，三段实际覆盖 28.85976/28.85976 mm。无限速几何去除对照中，两道工序分别积分 81,950、86,093 步，表面跟踪 P95 为 0.111、0.563 mm，意外接触均为 0。原 25 点全部合格，本次对照的复检范围为三处登记区。[几何去除对照](../runs/enterprise_offline_20261123/coverage9501_20261202/same_workpiece_multihead_unlimited_01/report.md)

**有限去除率 0.009 mm/s。** 从相同初态独立运行，根据各道工序开始前的深度量测设定进给。砂带积分 673,703 步，小磨轮积分 298,951 步，两道工序共 1,945.308 s。表面跟踪 P95 分别为 0.0893、0.0488 mm，均完成回位，意外接触 0 次。按位姿计算的去料时间分别为 885.58、390.22 s，求解器记录的力接触时间分别为 78.924、0.002 s。[逐工序运动与进给结果](../runs/enterprise_offline_20261123/coverage9501_20261202/same_workpiece_multihead_rate0009_01/summary.json) · [两道工序原始回执复核](../runs/enterprise_offline_20261123/coverage9501_20261202/same_workpiece_multihead_rate0009_receipt_audit_01/audit.json)

| 原轨迹 | 实际覆盖 mm | 磨前余量最高上界 mm | 砂带后最高上界 mm | 两道工序后六视角终检区间 mm | 已测点 |
| --- | ---: | ---: | ---: | --- | ---: |
| 第 1 段 | 9.05126 | 2.6081 | 2.6082 | [−0.10294, 0.11957] | 8/8 |
| 第 2 段 | 9.36033 | 3.8001 | 0.1078 | [−0.13267, 0.15825] | 8/8 |
| 第 3 段 | 10.44817 | 3.6609 | 0.0736 | [−0.11730, 0.11424] | 9/9 |

同一磨后工件经固定相机六视角复扫，25/25 点通过 ±0.30 mm 判据，独立超限信号和新增路径均为 0，整件观测放行，追加回磨 0 轮。[逐点有符号区间](../runs/enterprise_offline_20261123/coverage9501_20261202/same_workpiece_multihead_rate0009_01/whole_original_25_anchors.json) · [整件终检](../runs/enterprise_offline_20261123/coverage9501_20261202/same_workpiece_multihead_rate0009_01/whole_workpiece_reinspection.json)

### 固定与自适应进给

097 薄批缝种子 120483 的四组共用初态、145 个登记点和首磨命令。自适应进给根据首磨前后的同视角量测估计去除率，再决定回磨速度。四组均在两轮后通过运动检查与观测复检，意外接触和观测过磨均为 0。

| 模拟去除率 mm/s | 工艺 | 运动时间 s | 位姿扫到余料 s | 力接触 s | 最终观测余量 mm |
| ---: | --- | ---: | ---: | ---: | --- |
| 0.00900 | 固定 | 320.80 | 57.12 | 0.008 | [−0.0807, 0.0863] |
| 0.00900 | 自适应 | 300.23 | 46.12 | 0.018 | [−0.0794, 0.1401] |
| 0.00405 | 固定 | 603.62 | 130.12 | 1.734 | [−0.0813, 0.0817] |
| 0.00405 | 自适应 | 609.65 | 130.05 | 1.600 | [−0.0813, 0.0816] |

名义工况缩短 20.57 s，去除率降到 45% 时增加 6.03 s。相对去除率估计分别为 0.9565、0.4195。四组在装夹基准保护区的扫掠包络重叠均为 0 s，该处光学测点为 0 个。名义自适应组在原批次中断后从同一源码快照补跑，首轮命令与初态已核对。[配对报告与复现命令](../runs/enterprise_offline_20261123/station_process_20261202/pair_02/report.md)

## 飞边形态与点云采样

097 的同一条 79.992 mm 根线生成 40 个新样本，连续和断续各 20 个。取其中一个有 929 个可见余料点的样本，双侧在已知坐标系下融合，可量测 40/41 个截面。2 mm 体素下只剩 160 点，可测截面降到 10/41，0.5 mm 距离门限下的 F-score 从 1.000 降到 0.369。把根线故意移错 20 mm，余料单独评分为 0，混入相同的 10,000 个本体点后整件评分仍达 0.915。

修正小三角面投影的尺度误差后，256 个严格位于 CAD 表面的测试点中，假距离超过 10⁻⁸ mm 的点由 2 个降到 0，最大误差由 0.027084 mm 降到 3.59×10⁻¹¹ mm。加 0.3 mm 配准误差后，用带噪正常件 99.9% 分位标定的阈值仍报错 453/4,096 个正常点。企业同件实采飞边、正常点云和已确认根线仍待取得，合成训练后的实物三维识别指标留待实测。[形态、截面、DTW 与逐点结果](../runs/enterprise_offline_20261123/shape_sampling_20261202/evaluation_02/report.md)

2 mm 下采样的根线定位另做了跨工件对照。在 097 上训练横向修正，用 021 的 6 条合成根线独立评估。162 个参考位置中，横向误差 ≤0.5 mm 的位置由几何法的 23 个增至学习修正后的 41 个，缺失位置分别为 54 和 56 个。原密度下分别有 34 和 66 个位置达标。组会的 165/262 与 226/262 来自 EC06、EC01A 和另一模型，其原始输入尚未取得。[形态与根线实验说明](shape_sampling_20261202.md) · [逐样本误差与负对照](../runs/enterprise_offline_20261123/shape_sampling_20261202/root_localization_01/report.md)

## EC06 与 ED01A 刀具间隙

正式 STEP、逐时刻轨迹缺失，本节采用组内归档的刀盘规格、相对尺寸和代理装配。EC06 原文有 102/1,756 个告警时刻，只能从原文定位拾取 2 个、归架 1 个。

| 代理工序 | 改动与对照 | 连续间隙下界 |
| --- | --- | --- |
| EC06 两条工艺路线 | 保留预接触与转场端点，A2、A1 各 48 段转场通过；加工前名义体预接触门限 40 mm，转运门限 8 mm | A2 为 8.763 mm，A1 为 9.000 mm |
| EC06 抓手架 | 原转运的两个端点距横梁均为 7 mm。对接座和横梁位置固定，将两个转运点各移远 2 mm。带抓手直接穿过横梁仍相交，增加抬离后双向转运和对接均通过 | 带抓手 9.000 mm，空载 8.000 mm |
| ED01A 的 D80 刀盘 | 原端点高度，抬离 10 mm 的路线最小采样间隙 3.513 mm，初始螺旋发生相交。共同起终点抬高 6 mm 后，抬离 10 mm 的路线长 48 mm；同端点螺旋长 390.579 mm，仍相交 | 抬离路线 8.467 mm |

上述间隙来自代理几何扫掠。原 EC06 剩余 99 次告警的具体位置，需原轨迹才能核对。[刀盘原始对照](../runs/enterprise_offline_20261123/tool_clearance_20261202/ec06_ed01a_proxy_02/README.md) · [抓手架改线数据](../runs/enterprise_offline_20261123/tool_clearance_20261202/ec06_rack_03/summary.json)

## 工位尺寸与相机标定

CAD 地面为 4 × 6 m，围栏约 3.92 × 3.94 × 2 m，夹具为 795 × 700 × 133 mm。核对装配与独立工装源文件，刚体配准后的局部表面仍相差最多 6 mm（夹具）和 10 mm（抓手）。现场的工装版本、60 m² 场地基准、工作台高度和相机安装位需要实测。

在虚拟 TCP 上将棋盘翻转 180° 后，30 个 ESTUN 位姿均取得可用的隔离棋盘图，完整工位画面中有 23/30 帧检出。用 24 个训练位姿的实际角点和正运动学记录，联合拟合相机位置与棋盘安装位置。同一批 6 个留出位姿、240 个检查点上，三维误差 P95 从 1.385 降至 0.421 mm，最差误差从 1.598 降至 0.544 mm。只用完整工位可见的 17 个训练位姿，在完整工位留出图上复核，P95 为 0.423 mm，最差 0.699 mm。以上为静态标定仿真，仍达不到 0.1 mm 的企业定位目标。[布局尺寸与实测模板](layout_alignment_20261202.md) · [同一留出集的标定对照](../runs/enterprise_offline_20261123/layout_alignment_20261202/hand_eye_refinement_01/result.json)

现场需要同一件的磨前、磨后点云和独立量具读数，覆盖飞边根部、邻近正常面及保护区。接触力、材料去除率、成品型面和粗糙度目前均缺少实体测量。现场记录格式、采集角度和配对要求见[数据采集需求](field_data_collection_20261127.md)。

## 复现

在仓库根目录执行，输出路径取新目录。MuJoCo 运行器自行获取共享锁。9501 复用 `runs` 中的历史三段轨迹、覆盖计算脚本和本次两道工序配置，迁移时需连同源码一起保留。刀盘实验所用 FCL 版本见刀盘报告。[9501 输入和复现说明](../runs/enterprise_offline_20261123/coverage9501_20261202/README.md)

```bash
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base=runs/enterprise_offline_20261123
.venv/bin/python scripts/run_registered_regrind.py --whole-part --output "$base/registered_regrind_20261202/replay_new"
.venv/bin/python "$base/coverage9501_20261202/execute_multihead.py" --rate-mm-s 0.009 --max-regrinds 2 --output "$base/coverage9501_20261202/replay_new"
.venv/bin/python -m daiyi_grinding.cad021_validation --rate-mm-s 0.009 --output "$base/cad021_20261202/replay_new"
.venv/bin/python -m daiyi_grinding.workstation_process_comparison --condition disturbed --condition nominal --output "$base/station_process_20261202/replay_new"
.venv/bin/python -m daiyi_grinding.taught_scan --wait-for-lock --view-count 6 --width 1536 --height 1152 --execute --output "$base/taught_scan_20261202/replay_new"
.venv/bin/python -m daiyi_grinding.taught_scan.full_reinspection --wait-for-lock --session "$base/taught_scan_20261202/replay_new/operator_session" --output "$base/taught_scan_20261202/whole_replay_new"
.venv/bin/python -m daiyi_grinding.layout_alignment_experiment --output "$base/layout_alignment_20261202/replay_new"
.venv/bin/python -m daiyi_grinding.layout_hand_eye_refinement --input "$base/layout_alignment_20261202/replay_new/camera" --output "$base/layout_alignment_20261202/refinement_new"
.venv/bin/python -m daiyi_grinding.shape_sampling --output "$base/shape_sampling_20261202/replay_new"
.venv/bin/python -m daiyi_grinding.root_sampling --output "$base/shape_sampling_20261202/root_replay_new"
.venv/bin/python scripts/run_engine_tool_clearance.py --replan-rack --output "$base/tool_clearance_20261202/replay_new"
```

全仓验证通过 645 项单测，混合工况的感知入口输出 14 条路径，正常工况输出 0 条。此后补测了 45 项形态与根线测试，以及 6 项运动回执测试。运动回执同时核对轨迹与工件表面的跟踪误差、接触、回位和夹具状态。常规工位入口另用薄批缝种子 120483 实跑，回磨后 145/145 点合格，整件观测放行。[全仓日志](../runs/enterprise_offline_20261123/integration_20261202/verify_01.log) · [形态与根线测试](../runs/enterprise_offline_20261123/shape_sampling_20261202/validation_04/checks.json) · [运动回执测试](../runs/enterprise_offline_20261123/coverage9501_20261202/motion_receipt_counterexamples_01.log) · [常规工位回磨结果](../runs/enterprise_offline_20261123/integration_20261202/standard_followup_01/result.json)
