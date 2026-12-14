# 侧相机与转台固定工件仿真

按 2026 年 12 月 11 日现场交流的第一阶段要求，先看换件后能否沿毛边和拼缝空走。ESTUN iER220-2700 的法兰安装模拟主轴，工件由转台固定。扫描和换面时转台分度，沿轨迹走时转台保持目标角。原抓件到砂带或小磨轮的流程继续使用 `daiyi-workstation`。

## 运行

需要复现更密轨迹、传感器扰动和局部去除模型时，见[精细模式与误差分析](turntable_precision_20261213.md)。下文未加 `--precision` 的命令保留原行为。

在工程根目录使用可编辑安装的环境。入口自行持有 `runs/enterprise_offline_20261123/mujoco.lock`，不要再套 `flock`。每个 `--output` 都必须是该实验根目录下尚不存在的子目录。尚未刷新命令入口的环境可以用 `.venv/bin/python -m daiyi_grinding.turntable`。

```bash
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base=runs/enterprise_offline_20261123/turntable_repeat_01
.venv/bin/daiyi-turntable --output "$base/mixed"
.venv/bin/daiyi-turntable --workpiece-id 021 --case seam --seed 1211 \
  --detector plane --output "$base/021_plane"
.venv/bin/daiyi-turntable --mode removal --output "$base/097_removal"
.venv/bin/daiyi-turntable --case seam --mode removal \
  --removal-rate-mm-s 0.65 --output "$base/097_wear"
```

默认 `097 / mixed / 7007 / clearance / multi / cad`。固定侧相机在世界坐标 `(-0.40, -1.25, 1.20) m`，朝向 `(-0.428, -1.80, 0.87) m`，到瞄准点约 642 mm。每隔 60° 采一幅 RGB-D，利用相机外参和编码器位姿统一到工件坐标。`--views single` 只采零度视图，用于排查遮挡，不能取得六视角验收或整件放行。

`cad` 在同一姿态渲染名义参考，计算法向余量。`plane` 从可见深度拟合工位范围内的主水平面，仅允许空走。换件时仍需指定仿真工件包来生成场景和检查碰撞，检测器不读取该件的名义深度。主平面支持不足时拒绝推断。此项只验证给定装夹范围内的水平面，未覆盖任意未知曲面。

## 轨迹与停止判据

- 侧视检测按拼缝法向高度的第 95 百分位、毛刺的第 80 百分位判断是否超过 0.30 mm。相邻、细长且方向一致的断续短段分别走刀，保留缺口。区域中心线经滤波、表面投影和分段后，用邻域法向定刀轴，搜索腕部转角，逐段检查可达性、保护区与碰撞。过大凸起和形状不确定区域转复核。
- `clearance` 关闭主轴，刀尖沿名义面法向外偏 7 mm，不修改余料。每组都要通过预检和积分跟踪，刀尖相对目标轨迹及伺服参考的 P95 误差分别小于 1 mm，非预期接触为零，磨头接触步数为零。`stage_one_passed` 还要求六视角、全部合成缺陷按类别匹配、每个超差顶点对应的偏置点都在实际轨迹采样点 5 mm 内。该覆盖半径等于模拟磨头半径，不能当成实机定位公差。
- `removal` 根据测得高度、缺陷类别和磨头直径选择进给、主轴角速度和 0.08 mm 名义余量。`preflight.rows[].recipe` 给出每段目标值，实际时长由关节限速、插值和已有时间缩放共同决定。去除模型仅在轨迹跟随阶段按实测刀尖、工件位姿、模拟主轴反馈和足迹内停留时间更新合成余料网格。`--removal-rate-mm-s` 只改模拟材料的响应，默认 2.0，控制器不会读取真实残高。
- 每轮加工后重新采集六视角，在登记点检查带不确定度的有符号区间及新检出的异常。确认有正超差时，重新规划新观测轨迹和已许可路径上的局部补磨段。缺测、区间不确定、过磨风险、无法映射的超差或运动失败均不放行。`--max-passes` 可设 1、2、3，包含首轮，默认 3。最后一轮仍复检，未达标时保留停止原因。无待加工目标不会启动主轴，也不计为加工通过。

## 读取结果

新运行的 `passes[][]` 按轮次和转台角度分组。先查 `preflight` 和 `executed`，已执行组的 `motion_receipt.failed_checks` 会列出未通过项。两个 P95 都须为有限非负数且严格低于配置上限，末段须为 `home`，执行未中断，夹具保持固定。旧记录可查 `execution` 里的原始反馈。本文指向 `runs/` 的链接需要本地归档。

每个目录的 `config.json`、`source_hashes.json` 和 `scene.xml` 保存参数、输入版本及场景。`scan_*_view_*_observation.npz` 保存观测深度、采样次数及坐标变换，复检保存平均深度。`scan_*_view_*_paths.png` 为检测轨迹叠图。`pass_*_paths.json` 保存工件坐标路径和刀轴，`pass_*_angle_*_preflight.json` 保存最终配方与拒绝原因，`*_execution.csv` 和 `*_trace_tcp_workpiece_m.npy` 为实际积分反馈，`replay.json` 保存位姿与余料变化。

`result.json` 分开给出 `motion_gate_passed`、`stage_one_passed`、`observational_release` 和 `goal_complete`。`stop_reason` 说明为什么停止。只有磨后观测放行、初始识别完整且事后几何峰值不超过 0.30 mm 时，完整模拟加工才通过。`evaluation_stock` 和 `clearance_evaluation` 是合成真值评分，不能作为控制输入。`enterprise_validated` 和 `real_calibration_verified` 均为 `false`。

## 2026-12-13 实跑

[空走视频](../artifacts/videos/turntable/097-clearance.mp4) · [回磨视频](../artifacts/videos/turntable/097-regrind.mp4) · [17 份记录核对表](../artifacts/results/station/turntable_20261213/validation_02_audit.json) · [各工况结果](../artifacts/results/station/turntable_20261213/validation_02/)

两个视频从 `replay.json` 的积分反馈取帧，左侧看整站，右侧扫描时看固定相机，走刀时切到展示机位。视频采用变速回放，`frames.json` 保留原帧索引。核对轨迹时可查看[顶面检测](../artifacts/results/station/turntable_20261213/validation_02/mixed/scan_00_view_01_paths.png)和[侧面检测](../artifacts/results/station/turntable_20261213/validation_02/mixed/scan_00_view_03_paths.png)。

097 的 14 个工况各跑一个种子，9 个通过空走，2 个正常对照不执行，3 个停止复核。初扫按同类别像素重叠匹配到 27/28 个合成对象，包含应复核的异常。通过空走的 9 个样例合计覆盖 7,356/7,356 个超差顶点。未执行的样例不计入顶点覆盖分母。样例用于功能回归，部分种子用于调试，不能推算现场成功率。

| 097 工况 | 种子 | 初扫匹配 / 生成 | 空走超差点覆盖或处置 |
| --- | ---: | ---: | --- |
| `normal` | 7007 | 0/0 | 未执行 |
| `seam` | 9202 | 1/1 | 114/114 |
| `burr` | 9202 | 3/3 | 943/943 |
| `mixed` | 7007 | 5/5 | 1,139/1,139 |
| `thin` | 9202 | 1/1 | 64/64 |
| `coarse` | 7007 | 2/2 | 观测高度约 7.14 mm，超过自动处理范围 |
| `noisy` | 9202 | 5/5 | 1,120/1,120 |
| `casting_normal` | 9202 | 0/0 | 未执行 |
| `casting_flash` | 9202 | 1/1 | 751/751 |
| `casting_interrupted` | 9202 | 1/1 | 302/302 |
| `casting_curled` | 9202 | 1/1 | 存在宽面差异，转复核 |
| `casting_torn` | 9202 | 1/1 | 2,585/2,585 |
| `casting_burr` | 9202 | 2/2 | 338/338 |
| `casting_mixed` | 9202 | 4/5 | 存在宽面差异，转复核。另有一处毛刺在六视角均未达到可见判据 |

`casting_mixed` 中 `added_defect_4` 的生成峰高为 2.423 mm。六幅图都未达到该对象至少 6 个有效可见像素的评分门槛，见[逐视角记录](../artifacts/results/station/turntable_20261213/validation_02/casting_mixed/scan_00_views.json)。停止依据来自宽面差异，隐藏对象仅用于事后统计。首次薄拼缝漏走、断续拼缝误分类的记录仍存于 matrix_01（本地 `runs/enterprise_offline_20261123/turntable_20261213/matrix_01`）。

- [097 混合空走](../artifacts/results/station/turntable_20261213/validation_02/mixed/result.json) 在 0° 和 240° 执行 9 段，两个角度的刀尖相对工件轨迹误差 P95 分别为 0.165 和 0.332 mm。[021 换件](../artifacts/results/station/turntable_20261213/validation_02/021_plane/result.json) 用主平面法覆盖 167/167 个超差点，P95 为 0.147 mm。两例非预期接触均为零。
- [097 混合首磨](../artifacts/results/station/turntable_20261213/validation_02/097_removal/result.json) 用两个转台角度完成一轮，复检 5/5 区、1,058/1,058 个登记点通过，最大观测上界 0.181 mm。事后几何峰值由 3.398 降至 0.172 mm。
- [097 低去除率拼缝](../artifacts/results/station/turntable_20261213/validation_02/097_wear/result.json) 首轮复检有 49 个登记点确认正超差，最大观测上界 0.628 mm。第二轮重新规划 4 段，其中 3 段来自局部回磨。终检 629/629 点通过，最大观测上界 0.147 mm。事后几何峰值依次为 2.496、0.774、0.139 mm。两例模拟加工均通过运动检查和磨后观测。

## 追加边界测试

下列四次独立运行使用相同的仿真入口，未计入前述 17 份记录。各目录的 `config.json` 记录完整参数。

- [轮次耗尽](../artifacts/results/station/turntable_20261213/limits_01/budget_one/result.json) 使用相同低去除率拼缝，改为 `--max-passes 1`。首轮后复检仍有一区超差，控制器以 `pass_budget_exhausted` 停止，运动通过、质量未放行。
- [单视角对照](../artifacts/results/station/turntable_20261213/limits_01/one_view/result.json) 将 097 混合件 7007 改为 `--views single`。匹配 3/5，覆盖 845/1,139 点，已见区域空走完成，整件未通过。
- [097 混合件 121317](../artifacts/results/station/turntable_20261213/limits_01/new_mixed/result.json) 匹配 5/5，覆盖 906/1,127 点。90° 的第 6 段受阻，未执行该组。另用这段观测路径单独排查，转台每隔 30° 检查一次，每处尝试四个腕部转角，均因干涉或不可达未获准。[12 个角度的预检结果](../artifacts/results/station/turntable_20261213/index_check_01/index_checks.json) 只反映当前磨头与候选姿态，不能推断所有刀具都不可达。
- [021 混合件 121318](../artifacts/results/station/turntable_20261213/limits_01/swap_021/result.json) 使用 CAD 参考，覆盖 1,190/1,190 点，非预期接触为零。但可见毛刺 `added_defect_1` 未达到同类别匹配要求，仅匹配 4/5，第一阶段判定未通过。

## 软件验证

`ruff check src tests`、`ruff format --check src tests` 和 `git diff --check` 通过。全仓验证（本地 `runs/enterprise_offline_20261123/turntable_20261213/verify_03.log`） 运行 836 项，829 项通过，7 项因默认环境缺少 `python-fcl` 跳过。这 7 项使用项目已有的 `python-fcl==0.7.0.10` 单独补跑通过（本地 `runs/enterprise_offline_20261123/turntable_20261213/clearance_fcl.log`）。原 CLI 的混合件和正常件分别生成 14 和 0 条路径。首次全仓运行内存不足，第二次发现离线感知回放与法向高度规则不同步，修正后重跑通过。首次日志（本地 `runs/enterprise_offline_20261123/turntable_20261213/verify.log`） · 第二次日志（本地 `runs/enterprise_offline_20261123/turntable_20261213/verify_02.log`）

## 适用边界

六个分度视角不能保证看到工件六面。底面、夹具遮挡、深内腔及未登记工件仍需独立验证。当前只有一套转台分度与固定侧相机，没有双转台联动、翻面换夹、自动换刀或实机控制。直径 10 mm、法兰至刀尖 320 mm 的替代磨头待供应商数模替换。相机外参、转台轴线、夹具和工具中心点待现场标定。材料去除只更新正余量，不模拟损伤母材、恒力、温升或表面质量，不能凭本实验推定实物合格或直接下发参数。
