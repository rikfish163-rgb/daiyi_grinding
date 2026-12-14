# 转台固定工件仿真精度对照

2026 年 12 月 13 日，ESTUN iER220-2700 携带模拟磨头，固定侧相机观测转台上的 097 和 021。097 混合件种子 7007 的顶面、侧面空走跟踪 P95 分别降到 0.0852、0.0740 mm。同件模拟首磨侧面 P95 为 0.0543 mm，几何峰值 0.2967 mm，距 0.30 mm 门槛仅约 0.0033 mm。相机外参、夹具误差和磨具负载都会影响实物结果，目前没有现场精度或同口径公开排名证据。

## 复现

按[工位说明](turntable_20261213.md)准备环境。每次使用新目录，转台入口内部持有共享锁。以下案例按顺序运行，单个完整加工记录约占 150–190 MiB。[结果与配置](../artifacts/results/station/precision_20261213_01/)随仓库分发，原始深度帧、完整回放和辅助诊断脚本保留在本机实验目录。

```bash
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base=runs/enterprise_offline_20261123/precision_repeat_01
.venv/bin/daiyi-turntable --output "$base/default"
.venv/bin/daiyi-turntable --precision --output "$base/clearance"
.venv/bin/daiyi-turntable --precision --sensor-stress --output "$base/stress"
.venv/bin/daiyi-turntable --precision --workpiece-id 021 --seed 121318 --output "$base/swap"
.venv/bin/daiyi-turntable --precision --workpiece-id 021 --case seam --seed 131202 --output "$base/seam"
.venv/bin/daiyi-turntable --precision --mode removal --output "$base/removal"
.venv/bin/daiyi-turntable --precision --sensor-stress --mode removal --output "$base/removal_stress"
.venv/bin/daiyi-turntable --precision --mode removal --case seam --removal-rate-mm-s 0.65 --output "$base/wear"
.venv/bin/daiyi-turntable --precision --seed 131201 --dense-scan --output "$base/dense"
.venv/bin/daiyi-turntable --precision --seed 131201 --camera-height-m 1.16 --output "$base/lower"
.venv/bin/daiyi-turntable --precision --case casting_mixed --seed 9202 --camera-height-m 1.16 --output "$base/casting"
.venv/bin/daiyi-turntable --precision --sensor-stress --seed 131204 --camera-height-m 1.16 --output "$base/side"
for seed in 131204 131205; do
  .venv/bin/daiyi-turntable --precision --sensor-stress --mode removal \
    --camera-height-m 1.16 --seed "$seed" --output "$base/removal_$seed"
done
.venv/bin/daiyi-turntable --precision --sensor-stress --mode removal \
  --camera-height-m 1.16 --seed 131205 --dense-scan --output "$base/removal_131205_dense"
```

不加参数仍以 1.20 m 侧相机、六视角、关闭主轴空走。以下选项互相独立，`--mode removal` 才开启模拟加工。原抓件工位继续按原配置运行。

| 选项 | 变化 |
| --- | --- |
| `--precision` | 分离拼缝端部附着毛刺，平滑同面法向，加密轨迹和碰撞预检，加关节摩擦前馈，按磨头局部线速度与压入量模拟去除 |
| `--sensor-stress` | 模拟距离、掠射角、边缘掉点和帧偏差，初扫每角 5 帧，复检 9 帧，必要时累计到 25 帧 |
| `--dense-scan` | 每 30° 一幅，共 12 个角度，须包含原六个方位，不能与 `--views single` 合用 |
| `--camera-height-m` | 在世界系选择 1.12、1.16、1.20、1.28、1.40 m，瞄准点不变，每次实验只用一个固定机位 |

## 轨迹和识别

表中数值为 `trace` 阶段实际刀尖相对工件坐标系下插值目标的三维距离 P95，单位 mm，按转台角度逐组计算。覆盖按 7 mm 外偏后的目标距离实际轨迹不超过磨头半径 5 mm 统计。覆盖、类别匹配和跟踪误差分别评分。原始种子 7007 和 121318 参与开发，不能据此推算新工件成功率。

| 空走样例 | 同类匹配 | 超差顶点覆盖 | 各分度 P95 | 空走验收 |
| --- | ---: | ---: | --- | --- |
| [097 混合 7007，基线](../artifacts/results/station/turntable_20261213/validation_02/mixed/result.json) | 5/5 | 1139/1139 | 0° 0.1653，240° 0.3315 | 通过 |
| [同件，法向与插值改进](../artifacts/results/station/precision_20261213_01/refine_01/result.json) | 5/5 | 1139/1139 | 0° 0.0929，240° 0.1004 | 通过 |
| [同件，增加摩擦前馈及预检细分](../artifacts/results/station/precision_20261213_01/refine_02/result.json) | 5/5 | 1139/1139 | 0° 0.0855，240° 0.0718 | 通过 |
| [同件，进退刀与跟踪交界处速度归零](../artifacts/results/station/precision_20261213_01/verified_clearance/result.json) | 5/5 | 1139/1139 | 0° 0.0852，240° 0.0740 | 通过 |
| [同件，叠加传感器扰动与重复采集](../artifacts/results/station/precision_20261213_01/precise_sensor/result.json) | 5/5 | 1139/1139 | 0° 0.0847，240° 0.0747 | 通过 |
| [021 混合 121318，基线](../artifacts/results/station/turntable_20261213/limits_01/swap_021/result.json) | 4/5 | 1190/1190 | 0° 0.1664，60° 0.1413，210° 0.4042 | 未通过 |
| [021 混合 121318，分离端部毛刺并调整进退刀](../artifacts/results/station/precision_20261213_01/precise_swap/result.json) | 5/5 | 1190/1190 | 0° 0.0874，60° 0.0442，210° 0.0558 | 通过 |
| [021 拼缝 131202，基线](../artifacts/results/station/precision_20261213_01/baseline_021/result.json) | 1/1 | 130/130 | 0° 0.1301 | 通过 |
| [021 拼缝 131202，独立对照](../artifacts/results/station/precision_20261213_01/precise_holdout/result.json) | 1/1 | 130/130 | 0° 0.0887 | 通过 |

097 种子 7007 两组运动累计时间从 131.510 s 变为 131.596 s，调整进退刀后空走最大误差分别为 0.1323、0.1236 mm。021 种子 131202 从 31.022 s 变为 32.012 s。时间取仿真时钟，未计入相机采集与求解耗时。[正常件 131203](../artifacts/results/station/precision_20261213_01/holdout_normal/result.json)在传感器扰动下未规划动作，未计为加工通过。

对长于或等于 32 mm 的拼缝，沿主方向比较端部 6 mm 和相邻 6–14 mm 位置的横向宽度。侧向凸起须有足够高度、面积和同面法向支持，且旁边仍有拼缝像素。分离只重新分配观测像素，复核区保持原状。[首轮回放](../artifacts/results/station/precision_20261213_01/split_audit.json)新增的 250 个毛刺像素中有 59 个来自弯曲拼缝。[修订后 96 幅回放](../artifacts/results/station/precision_20261213_01/split_audit_02.json)仅在 021 换件的六幅图中分出 191 个像素，均与毛刺标签相符。两次回放的边界和参考掩膜设置有变化，且多视角会重复观测同一物体。该数字只反映新增分离像素。

## 外参与观测误差

模拟深度标准差取配置值与 `0.045 mm × (深度 / 0.45 m)²` 中的较大值，每帧叠加标准差 0.015 mm 的公共偏差。掠射与深度突变处增加掉点。复检按各像素有效帧数估计平均深度的不确定度，以观测噪声为下限，再投影到表面法向。帧间独立假设无法消除固定外参偏移。

[外参敏感性试验](../artifacts/results/station/precision_20261213_01/extrinsic_sensitivity.json)对各转台角度施加相同的相机坐标系偏转。097 混合件 124 个路径点绕相机横轴偏转 0.01° 和 0.05° 时，位置偏移 P95 分别为 0.1065、0.5326 mm，后者法向投影为 0.3877 mm。这里只传播已有目标点的坐标变化，没有重新识别或执行。

[离线外参拟合](../artifacts/results/station/precision_20261213_01/fit_camera.json)复用项目的稳健点到平面配准。用 0°、120°、240° 的深度和名义 CAD 可见表面估计同一个六自由度偏差，60°、180°、300° 的点只用于评价。四组存档在初始横轴偏差 0.05° 下，留出点的坐标偏移 P95 从 0.6295–0.6330 mm 降到 0.0022–0.0044 mm。零偏对照从 0 增大到同样的误差范围。此处直接扰动配准初值，CAD、编码器及其他几何与渲染器一致，评分只衡量合成位姿偏差的恢复。校正未接入自动控制或覆盖任何标定文件。

## 加工与回磨

沿路径以 2 mm 弧长为尺度平滑法向，剔除夹角大于 12° 的候选。跟踪段插值步长上限为 0.5 mm 和 1°，连续关节曲线预检间隔从 0.012 rad 收紧到 0.003 rad。摩擦前馈在目标关节速度 ±0.002 rad/s 内线性过渡，上限取模型关节干摩擦。刀尖扫掠由每 10 ms 更新一次改为每个 2 ms 积分步更新。

在磨头足迹内，局部去除上限为 `材料响应率 × 时间步 × max(实际模拟角速度, 0) / 180 × 1.5r/R × clip(压入量 / 0.15 mm, 0, 1)`。`r` 为材料点距主轴的径向距离，`R` 为模拟磨头半径。参考半径取 `2R/3`，压入量用于近似接触强弱。去除量受实际几何交叠限制，只修改生成的正余量。磨头为代理几何，尚无标定的接触压力、磨损、温升、母材损伤或粗糙度模型。

短毛刺的可用扫掠长度有限。以路径长度的一半与磨头半径的较小值为 `a`，将首磨进给估算中的去除能力乘以 `min(1, 1.5(a/R)²)`。回磨只使用复检确认正超差的区域，按观测高度与复检上界的比值调整原回磨进给，比例限制在 0.4–1。无映射、保护区、缺测、区间不确定和运动失败仍停止，最多三轮，0.30 mm 门槛不变。真值只做事后评价。

| 097 种子 7007 | 仿真几何峰值变化，mm | 终检最大观测上界，mm | 运动时间 | 结果 |
| --- | --- | ---: | ---: | --- |
| [混合件，未补偿短路径](../artifacts/results/station/precision_20261213_01/removal_02/result.json) | 3.398 → 1.657 | 1.465 | 152.604 s | 超差点无法映射到许可补磨段，停止 |
| [混合件，补偿短路径](../artifacts/results/station/precision_20261213_01/removal_03/result.json) | 3.398 → 0.249 | 0.215 | 156.258 s | 一轮，5 区、1058 个登记点复检通过 |
| [拼缝，低响应率，原回磨进给](../artifacts/results/station/precision_20261213_01/wear_01/result.json) | 2.496 → 1.242 → 0.323 | 0.304 | 149.102 s | 复检不确定，停止 |
| [拼缝，低响应率，观测调速](../artifacts/results/station/precision_20261213_01/wear_02/result.json) | 2.496 → 1.242 → 0.095 | 0.122 | 184.804 s | 两轮，629 个登记点复检通过 |

上表记录调参阶段的对照。低响应率用 0.65 mm/s 模拟，控制器不读取该速率。调速增加了 35.702 s 运动时间。新旧去除模型采用不同物理假设，不能用残高单项判定哪个更符合真实材料。

## 磨头边缘与侧壁接触

混合件早期首磨通过观测复检，侧面跟踪最大误差仍达 0.4833 mm。[逐积分步复跑](../artifacts/results/station/precision_20261213_01/contact_01/contacts.json)定位到 `head_abrasive` 与 `wp_proxy_61` 的短时接触，最大穿透 0.00544 mm。10 个积分步累计 20 ms，常规 10 ms 间隔的轨迹 CSV 在该次运行中均未采到正接触力。精细模式现按每个积分步保存 `*_tool_contacts.json`。同一时刻可能有多个接触点，将其法向力相加后再取最大值才与 `max_contact_force_n` 可比。

| 097 混合件 7007 的首磨版本 | 侧面 P95，mm | 刚性接触步数 | 求解器峰值，N | 观测上界，mm | 几何峰值，mm | 整件模拟目标 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [按中心点沿法向偏置](../artifacts/results/station/precision_20261213_01/contact_01/result.json) | 0.2870 | 10 | 1106.97 | 0.2150 | 0.2494 | 通过 |
| [整段统一避让](../artifacts/results/station/precision_20261213_01/footprint_01/result.json) | 0.0870 | 3 | 850.00 | 0.2399 | 0.3149 | 未通过 |
| [逐点避让，进退刀交界处速度归零](../artifacts/results/station/precision_20261213_01/footprint_02/result.json) | 0.2337 | 5 | 1001.25 | 0.2226 | 0.2852 | 通过 |
| [再检查名义工件碰撞几何](../artifacts/results/station/precision_20261213_01/footprint_03/result.json) | 0.0543 | 0 | 0 | 0.2264 | 0.2967 | 通过 |
| [同版叠加传感器扰动](../artifacts/results/station/precision_20261213_01/footprint_03_stress/result.json) | 0.0702 | 0 | 0 | 0.2961 | 0.2975 | 通过 |

最终版本在每个轨迹点投影磨头端面半径内同面的登记点，保留 0.08 mm 名义余量。在独立的仿真工作区内，用圆柱端面和名义工件碰撞几何计算有符号距离，对需要额外避让的点在 0.30 mm 限值内二分搜索，间隔小于等于 0.001 mm 时停止。无支持或无可行间隙时拒绝该段。`preflight.rows[].recipe.offset_profile_mm` 为逐点偏置。跟踪段进出口关节速度归零，预检与运动使用同一条分段三次曲线。轨迹点之间仍依赖有限步长检查。

整段统一避让时，登记点复检放行却漏掉两个超差顶点。叠加传感器扰动的[同版对照](../artifacts/results/station/precision_20261213_01/removal_stress/result.json)也出现观测放行但几何峰值为 0.3161 mm 的现象。保留这两次不利结果。优化后的单次通过无法排除其他样本上的漏检。合成余料按几何扫掠更新，不参与母材的刚体碰撞求解。零刚性接触表示该次没有磨头撞到名义工件模型，不能推断真实磨削力为零或力控通过。

最终版本中，常规与扰动观测分别登记 1058 和 1047 个点，均为 5 个区域，首磨复检全部通过，运动时间分别为 156.258 s 和 156.818 s。[低响应率拼缝复跑](../artifacts/results/station/precision_20261213_01/precise_wear/result.json)的几何峰值从 2.4964 mm 降至 1.2422 mm，第二轮降至 0.0977 mm，629 个点复检通过，观测上界 0.1270 mm，运动时间 184.806 s。

## 仍未通过的案例

- [新种子 131205，1.16 m，六视角，叠加扰动](../artifacts/results/station/precision_20261213_01/holdout_mixed_131205/result.json)初扫匹配 5/5，997 个登记点全部通过复检，仍有 3 个外壁拼缝顶点超过 0.30 mm。该拼缝仅在一个初扫角度登记，区域观测上界 0.2417 mm，事后几何峰值 0.4385 mm。控制器依据观测停止，`observational_release=true`，合成评分 `goal_complete=false`。未将真值回传给控制器补磨。
- [131205 十二视角对照](../artifacts/results/station/precision_20261213_01/holdout_dense_131205/result.json)中，0° 第一段在允许偏置范围内无法取得足够间隙，未执行该组。30°、60° 组完成后，整件运动验收失败，没有取得终检结果。不能据此判断十二视角能否解决复检漏判。
- 097 混合件 131201 的[原配置](../artifacts/results/station/precision_20261213_01/baseline_097/result.json)和[十二视角](../artifacts/results/station/precision_20261213_01/dense_097/result.json)均匹配 4/5，覆盖 1083/1144。侧壁缺少足够的连续表面支持，保留深度边缘保护。
- 097 新种子 131204 在传感器扰动下，[六视角](../artifacts/results/station/precision_20261213_01/final_stress/result.json)和[十二视角](../artifacts/results/station/precision_20261213_01/stress_dense/result.json)均匹配 4/5，覆盖 863/1104，遗漏一处外壁毛刺。[1.16 m 机位](../artifacts/results/station/precision_20261213_01/stress_lower/result.json)匹配 5/5，覆盖 1104/1104，空走通过。降机位是单独试验，未自动重定位相机。
- [131204 低机位加工](../artifacts/results/station/precision_20261213_01/verified_side_removal/result.json)在 3 组运动中未发生刚性磨头接触。4 区复检通过，外壁拼缝观测上界为 0.3204 mm，处于不确定状态，未获准继续回磨。事后几何峰值为 0.3168 mm，剩余 2 个超差顶点。
- [相机降至 1.16 m](../artifacts/results/station/precision_20261213_01/lowered_097/result.json)后匹配 5/5。90° 第 6 段接近时，磨头轴与 `wp_proxy_480` 预检穿透约 1.219 mm，四个腕部转角均失败。该组未执行，整件未通过。[额外姿态诊断](../artifacts/results/station/precision_20261213_01/axis_search/summary.json)中 131201 有 39 个干涉、2 个逆解失败，121317 有 41 个干涉。有限角度搜索不能证明所有姿态均不可达。
- [机位预实验](../artifacts/results/station/precision_20261213_01/height_ablation/summary.json)对三个种子逐一比较五个高度。1.12 和 1.16 m 均匹配 14/15，1.20 m 匹配 12/15。预实验统一使用 0.06 mm 噪声和 0.003 掉点率，未走完整分类流程。[铸件 9202 完整入口](../artifacts/results/station/precision_20261213_01/casting_097/result.json)在 1.16 m 匹配 5/5，仍因宽面差异要求复核。

[外壁拼缝几何诊断](../artifacts/results/station/precision_20261213_01/side_envelope.json)对存档轨迹每段插值 500 个刀位，在合成根部顶点处估算圆盘扫掠包络。假设局部去除能力无限、不含跟踪误差，131205 的残高峰值估计仍有 0.4346 mm。这个估算只用于事后定位，没有参与规划，也不构成严格的物理下界。端点对照脚本（本地 `runs/enterprise_offline_20261123/precision_20261213_01/endpoint_probe.py`）仅在原采样窗内恢复实测支持的侧壁拼缝端点，未并入正式入口。[131205 复跑](../artifacts/results/station/precision_20261213_01/endpoint_131205/result.json)的几何峰值仍为 0.4385 mm。现有证据不支持仅通过增加相同轨迹的加工次数解决该例。

[131204 端点对照](../artifacts/results/station/precision_20261213_01/endpoint_131204/result.json)将几何峰值降到 0.2928 mm，复检仍有 1 个区域不确定，整件未放行。该结果与 131205 共同说明仅靠一处端点改动不能同时解决覆盖不足和观测不确定。

## 结果核验

加入磨头端面避让前，全仓验证（本地 `runs/enterprise_offline_20261123/precision_20261213_01/verify.log`）通过 854 项测试和两个感知入口检查。加入逐点间隙、关节过渡和接触记录后，复跑转台和工作站测试（本地 `runs/enterprise_offline_20261123/precision_20261213_01/regression_final.log`），126 项通过。两组测试有重叠。

各运行目录保存配置、源码哈希、观测、预检、轨迹及复检。`motion_gate_passed`、`stage_one_passed`、`observational_release`、`goal_complete` 分别表示运动、空走验收、观测放行和模拟加工目标。`real_calibration_verified`、`enterprise_validated` 均为假。项目内样例尚未构成多工件盲测、公开同口径对照或企业实测，不能据此认定达到 SOTA。

记录复核脚本（本地 `runs/enterprise_offline_20261123/precision_20261213_01/audit_trials.py`）按各分度的 `execution.csv` 重新计算跟踪 P95 和最大值，核对有逐步接触日志的接触步数及峰值，保留未执行与被拒绝记录。[复核表](../artifacts/results/station/precision_20261213_01/summary.json)包含 43 份记录、85 组已执行运动、131022 个轨迹采样点。包含历史基线、同件多版和试验脚本的重复运行，不能合并计算独立工件成功率。外参敏感性脚本（本地 `runs/enterprise_offline_20261123/precision_20261213_01/extrinsic_sensitivity.py`）和拟合脚本（本地 `runs/enterprise_offline_20261123/precision_20261213_01/fit_camera.py`）只读取本机归档，输出路径须尚不存在。

```bash
trial=runs/enterprise_offline_20261123/precision_20261213_01
.venv/bin/python "$trial/audit_trials.py"
.venv/bin/python "$trial/extrinsic_sensitivity.py" "$trial/sensitivity_repeat.json" refine_02 stress_01 holdout_021 split_02
.venv/bin/python "$trial/fit_camera.py" "$trial/fit_repeat.json" refine_02 stress_01 holdout_021 split_02
```
