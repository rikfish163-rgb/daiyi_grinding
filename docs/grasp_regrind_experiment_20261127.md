# 097 工件仿真抓取与局部回磨实验报告

实验日期：2026-11-24，运行编号：`simulation_puu2ldu6`。

## 实验概述

在 MuJoCo 工位完成 097 工件的抓取、持件磨削、回转台复检和一次局部回磨。首磨后两块批缝区域超差；系统根据复检观测生成回磨路径，重新抓取并补磨，终检两区均通过。运动与磨后质量分开判定。

## 实验目的

验证抓取、持件磨削和放回转台复检的连续动作，以及首磨后根据复检数据选择超差局部回磨、达标停止和次数耗尽停止的行为。

## 实验原理

同视角 RGB-D 深度对照名义 CAD，沿 CAD 表面法向计算带符号偏差。正值表示剩余凸起，负值表示低于名义表面。初检固定测点，磨后回到同点做多视角复测，保留测量区间。仅当正超差明确、无过磨或触及下公差风险且无缺测时回磨。回磨决策读取相机观测与运动反馈；仿真几何真值仅用于事后核对。

## 实验环境

| 项目 | 本次配置 |
| --- | --- |
| 仿真工位 | MuJoCo 场景，包含 ESTUN iER220-2700 六轴机械臂、原夹持设置、固定砂带、工件转台和固定虚拟相机，场景文件见 [scene.xml](../runs/enterprise_offline_20261123/dataset_scale_20261124/closed_loop_demo/simulation_puu2ldu6/scene.xml)。 |
| 抓取与运动 | 仿真里用刚性绑定模拟夹紧。机械臂到位后，把工件从转台绑定切到夹爪绑定，放回转台时再切回去。关节按位置伺服连续积分，步长 0.002 s。 |
| 虚拟相机 | 分辨率 1024 × 768，深度噪声标准差设为 0.06 mm，随机丢点率 0.3%。转台按 0°、60°、120°、180°、240°、300° 拍六个视角，记录积分后的实际角度。 |
| 材料去除 | 砂带扫过合成余料时，沿表面法向按 0.009 mm/s 的名义速率削减。这个速率是仿真设定值，还没有经过实物标定。 |
| 判定门槛 | 运动部分要求非预期接触为 0，轨迹和表面跟踪误差的 P95（第 95 百分位）都小于 1.0 mm。复检部分要求所有测点的偏差区间都在 −0.30 至 +0.30 mm 之间。本次最多允许回磨 1 轮。 |
| 运行环境 | Linux x86_64，Python 3.12.7，MuJoCo 3.17.0，使用 EGL 渲染和单线程配置。 |

## 输入数据

| 输入项 | 内容说明 |
| --- | --- |
| 名义工件 | [097 底座工件包](../config/workpieces/wp_097.json) 对应的 CAD 网格，长度单位为 m。 |
| 待磨工件 | 在 097 CAD 表面生成的合成薄批缝（随机种子 120483）。识别阶段输入仿真扫描的 RGB-D、名义 CAD 参考和相机位姿，薄批缝用几何深度差检测出来。 |
| 磨前观测 | 拍 6 个视角。初检每视角用 1 帧深度，检出 2 块批缝区域，生成 4 条候选路径。另外每视角连采 25 帧带噪深度，建立磨前基线。 |
| 固定测点 | 初检锁定了 145 个工件坐标测点，其中区域 1 有 96 个点，区域 2 有 49 个点。磨前基线和两次复检都使用这同一批点。 |
| 数据格式 | 每个视角存一份 NPZ（包含 RGB、深度、CAD 参考深度、相机内参和相机到工件的变换），再配一份视角 JSON 记录转台角度和采样次数，样例见 [磨前观测](../runs/enterprise_offline_20261123/dataset_scale_20261124/closed_loop_demo/simulation_puu2ldu6/initial_view_01_observation.npz)。 |

## 实验内容

1. 扫描定位批缝并规划路径。对抓取、转运、进退刀、磨削和回位做可达性、碰撞与连续运动预检。首磨计划进给由 10.0 mm/s 调到 12.5 mm/s 后重新规划；首磨执行前暂停，重载检查点后从原位置恢复，仿真时钟连续且未重算。
2. 机械臂按通过预检的轨迹抓取、磨削、退刀并放回转台，随后对原测点做六视角复检，每视角取 25 帧采样中的有效深度均值。
3. 首轮复检发现两块区域都还有正超差，系统沿原加工区生成 5 条局部回磨路径，重新预检后再次抓取、补磨并复检。终检确认两块区域全部达标，流程停止。

## 实验结果

下表数值保留 3 位小数，原始数值见文末 JSON。

| 指标 | 首次加工 | 局部回磨 |
| --- | ---: | ---: |
| 通过预检并执行的路径 | 4 / 4 | 5 / 5 |
| 各路径计划进给 / (mm/s) | 12.5（原为 10.0） | 0.118–0.362 |
| 抓取、持件磨削、放回并回待机位 | 完成 | 完成 |
| 仿真积分步数 | 75,435 | 225,065 |
| 运动段仿真时间 / s | 150.870 | 450.130 |
| 非预期接触数 | 0 | 0 |
| 轨迹位置跟踪 P95 / mm | 0.078 | 0.245 |
| 工件表面跟踪 P95 / mm | 0.119 | 0.279 |
| 复检测到的固定测点 | 145 / 145 | 145 / 145 |
| 复检合格区域 | 0 / 2 | 2 / 2 |
| 最大余量上界 / mm | +0.410 | +0.052 |
| 本轮结论 | 两区均有正超差，进入回磨 | 两区均通过，结束 |

两块区域在磨前、首磨后和回磨后的偏差区间如下，每个区间取该区域内所有测点的最低下界和最高上界。

| 区域 | 磨前区间 / mm | 首磨后区间 / mm | 回磨后区间 / mm |
| --- | ---: | ---: | ---: |
| 1（96 点） | [−0.033, +0.517] | [−0.040, +0.410] | [−0.048, +0.052] |
| 2（49 点） | [−0.035, +0.539] | [−0.025, +0.384] | [−0.044, +0.038] |

两轮运动均通过预检与跟踪误差门槛。终检所有登记测点均有观测，两个区域的偏差区间均在 ±0.30 mm 内，以 `observed_regions_verified` 停止。

![两个区域的法向余量区间与双边容差](../runs/enterprise_offline_20261123/experiment_report_20261127_01/paired_residual_intervals.png)

把磨前基线和终检结果按点配对，统计出的材料去除情况如下。

| 磨前与终检的同点对照 | 结果 |
| --- | ---: |
| 可配对测点 | 145 |
| 确认材料减少的测点 | 75 / 145 |
| 最大观测去除量 / mm | 0.511 |
| 最大保守去除下界 / mm | 0.275 |

保守去除下界等于同点磨前区间下界减去终检区间上界，大于 0 才确认材料减少。同工况零回磨对照中，首磨运动通过、两区仍超差，程序以 `pass_budget_exhausted` 停止并保持待复核状态，见 [零回磨对照记录](../runs/enterprise_offline_20261123/dataset_scale_20261124/closed_loop_demo/budget_stop/simulation_o7kpgi34/summary.json)。

![097 磨前缺陷识别](../runs/enterprise_offline_20261123/work_report_20261125_01/assets/detected_view.jpg)

| 磨前（同视角） | 回磨后（同视角） |
| --- | --- |
| ![磨前](../runs/enterprise_offline_20261123/work_report_20261125_01/assets/before_view.jpg) | ![回磨后](../runs/enterprise_offline_20261123/work_report_20261125_01/assets/after_view.jpg) |

[仿真回放 MP4（20 倍速，约 33 秒）](../runs/enterprise_offline_20261123/work_report_20261125_01/assets/estun_closed_loop_replay.mp4) 由已保存的关节、工件位姿和余料状态重建。[原始记录与媒体 ZIP](../runs/enterprise_offline_20261123/feishu_sync_20261127_01/097_simulation_evidence.zip) 随报告保存。

## 思考问题

样本为单件合成薄批缝。夹紧采用刚性绑定，去除率采用未标定的常数；夹紧力、工件滑移、接触力控、粗糙度和温升仍需实物验证。

终检覆盖初检登记且相机可测的区域，整件型面需独立量具复核。表中时长为仿真运动时间，现场节拍待实机测量。

## 经验分享

首磨动作全部通过，复检仍发现两区超差。后续验证继续分开报告运动与质量，用同件同点的正负偏差区间区分局部回磨、补测复核和达标停止。

## 参考资料与复现

- [组内实验报告模板](../feishu_docs/实验报告参考模板__wiki-AtS4wukSmiiluAkNLy6cotudnof.md)、[11.17-11.23 周报](https://hustdian.feishu.cn/wiki/M5uTwaqF2ipzuEkH6KMcJCRMn3c)、[原始运行摘要](../runs/enterprise_offline_20261123/dataset_scale_20261124/closed_loop_demo/simulation_puu2ldu6/summary.json)、[会话事件和检查点记录](../runs/enterprise_offline_20261123/dataset_scale_20261124/closed_loop_demo/simulation_puu2ldu6/session_trace.json)
- [首磨运动回执](../runs/enterprise_offline_20261123/dataset_scale_20261124/closed_loop_demo/simulation_puu2ldu6/pass_00_receipt.json)、[回磨运动回执](../runs/enterprise_offline_20261123/dataset_scale_20261124/closed_loop_demo/simulation_puu2ldu6/pass_01_receipt.json)、[磨前基线](../runs/enterprise_offline_20261123/dataset_scale_20261124/closed_loop_demo/simulation_puu2ldu6/baseline_quality.json)、[首磨复检](../runs/enterprise_offline_20261123/dataset_scale_20261124/closed_loop_demo/simulation_puu2ldu6/reinspection_01_quality.json)、[终检](../runs/enterprise_offline_20261123/dataset_scale_20261124/closed_loop_demo/simulation_puu2ldu6/reinspection_02_quality.json)
- [097 工件现场数据采集需求](https://hustdian.feishu.cn/wiki/DyJJwpiGbibiQgkgj0Hcryh2nve)

在项目目录运行下面的命令，可用相同配置重跑仿真，每次结果单独保存。如果另一项使用同一把锁的仿真正在运行，命令会等它结束。报告中的数字来自上面列出的原始记录。

```bash
MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  flock runs/enterprise_offline_20261123/mujoco.lock \
  .venv/bin/python - <<'PY'
from pathlib import Path

from daiyi_grinding.closed_loop_demo import run_demo

output = Path("runs/enterprise_offline_20261123/closed_loop_097_repro_01")
output.mkdir(exist_ok=False)
print(run_demo(output, regrind_budget=1)["run_directory"])
PY
```
