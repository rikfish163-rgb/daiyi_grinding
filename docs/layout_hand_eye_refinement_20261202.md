# 存档 ESTUN 手眼标定的纯 CPU 重投影改进

2026-12-02 完成运行为 [hand_eye_refinement_01/result.json](../runs/enterprise_offline_20261123/layout_alignment_20261202/hand_eye_refinement_01/result.json)。原 24 帧联合像素优化将同一六帧、240 点留出的 P95 从 1.384945312 mm 降到 0.421425908 mm，最大值从 1.597548030 mm 降到 0.544346233 mm。另用完整场景可见的 17 个原训练帧拟合，在相同隔离图留出上得到 P95 0.364450006 mm、最大值 0.486067768 mm。两项结果全部保存，未据评价真值选择部署模型。

输入仍是 [verification_05/camera/](../runs/enterprise_offline_20261123/layout_alignment_20261202/verification_05/camera/) 的实际渲染角点、已知内参、棋盘尺寸和存档的理想 ESTUN FK。本次没有创建 MuJoCo 模型、重新渲染、执行 FK/IK、积分机器人或采集现场数据。`enterprise_measured=false`，未改原数据、默认模型、相机配置、真实门限或历史运行。

## 拟合与评价边界

复用 `calibration.py` 的棋盘点定义、原像素检测/PnP、几何手眼求解与坐标约定；新增入口为 `src/daiyi_grinding/layout_hand_eye_refinement.py`。`T_A_B` 把 B 坐标系的米制列向量变换到 A。

固定棋盘为 8×5 个内角点，每格 0.020 m，40 个点；K 保持为：

```text
[[950.4333517118577, 0, 511.5],
 [0, 950.4333517118577, 383.5],
 [0, 0, 1]]
```

对存档 FK `G_i = T_base_gripper_i`，共同未知量为 `X = T_base_camera` 和 `Y = T_gripper_board`：

```text
T_camera_board_i = inverse(X) @ G_i @ Y
minimize sum_i sum_j || project(K, T_camera_board_i @ board_point_j)
                       - observed_corner_ij ||²
```

两个刚体各有 3 个旋转及 3 个平移修正参数，旋转为弧度，平移为米。用原 24 个 fit 位姿的几何解初始化；从存档 PnP/FK 重新计算该几何解，两个矩阵均与原值一致。SciPy `least_squares` 使用 TRF、三点数值雅可比、线性平方损失和 `x_scale=jac`，三项停止容差均为 `1e-12`，最多 100 次函数评价。没有优化逐帧 PnP、K、畸变、棋盘尺寸或 FK，没有按留出误差调节损失或剔除角点。

原分组固定：check 为 **0、5、10、15、20、25**，其余 24 帧为 fit。完整场景第二项对照只取检测成功且原 split 为 fit 的 **1、2、3、4、7、8、9、11、12、14、17、18、19、21、23、24、29**，仍从同一原几何解初始化。六个 check 均不参与拟合。

`fit_inputs_isolated.json` 和 `fit_inputs_full_scene.json` 是完整优化输入：仅允许训练角点、FK、K、已知棋盘尺寸和几何初值。优化边界拒绝 check 行、逐帧 PnP 和真值字段。两个估计先写入 `estimates_before_truth.json`，随后才打开 `evaluation_only_truth.json` 作评分。

像素留出和逐帧 PnP 闭合指标不依赖真值。毫米留出严格沿用原评价：原存档 PnP 生成固定相机坐标点；存档 FK、世界基座与评价专用棋盘安装矩阵生成固定世界参考点。优化后的棋盘安装矩阵不能改变这两组参考点。240 个角点来自六个姿态，不能当作 240 次独立实物采集。

## 同一隔离图留出的定量结果

以下三个模型都使用原六帧、240 个点评分：

| 指标 | 原几何解，24 fit | 联合像素，24 fit | 完整场景联合像素，17 fit |
|---|---:|---:|---:|
| 相机平移误差，mm | 1.589046140 | 0.242157446 | 0.195588165 |
| 相机旋转误差，° | 0.146877243 | 0.018179679 | 0.018297607 |
| 棋盘安装平移误差，mm | 1.112590960 | 0.165673880 | 0.160931153 |
| 棋盘安装旋转误差，° | 0.132302275 | 0.028852627 | 0.042529403 |
| 留出点 RMS，mm | 1.187494693 | 0.245685741 | 0.199316282 |
| 留出点 P95，mm | 1.384945312 | 0.421425908 | 0.364450006 |
| 留出点最大值，mm | 1.597548030 | 0.544346233 | 0.486067768 |
| 联合预测的留出像素 RMS，px | 0.324558328 | 0.083559449 | 0.084534523 |
| 联合预测的留出像素 P95，px | 0.467031429 | 0.160825340 | 0.156123273 |
| 联合预测的留出像素最大值，px | 0.521896595 | 0.286711089 | 0.284617846 |
| 留出 PnP 闭合平移 RMS，mm | 0.221157232 | 0.098921984 | 0.089327812 |
| 留出 PnP 闭合旋转 RMS，° | 0.153232016 | 0.159770903 | 0.162763220 |

24 帧方案相对原几何解的留出点 P95 降低 69.570935%，17 帧方案降低 73.684881%。它们都只通过原 **相机平移 <2 mm、相机旋转 <0.3°、留出点最大值 <2 mm** 的离线诊断。毫米指标含渲染评价真值，不是企业实测；仍没有支持现场 0.1 mm 精度的证据。

原逐帧 PnP 平均 RMS 保持 **0.057730051 px**。它是逐帧板位姿各自拟合的像素误差，和上述共同相机/安装矩阵预测的联合重投影误差分别记录。

## 完整场景与未改善项

CPU 重检测沿用原算法、已知 K 和已存 PNG，实际检出仍为 **23/30**，逐帧成功支持与历史记录一致。缺测的 **6、13、16、22、26、27、28** 均为原 fit 帧，仍记 `checkerboard_not_detected`，未用隔离图填补。

原六个留出在完整场景均可见，其实际角点和单帧 PnP 独立评分：

| 完整场景六帧留出指标 | 原几何解 | 联合像素，24 fit | 完整场景联合像素，17 fit |
|---|---:|---:|---:|
| 点 RMS，mm | 1.116038714 | 0.232170459 | 0.209849861 |
| 点 P95，mm | 1.384945312 | 0.443856727 | 0.422971201 |
| 点最大值，mm | 1.597548030 | 0.643390136 | 0.699037325 |
| 联合像素 RMS，px | 0.444889046 | 0.303415469 | 0.304067837 |
| 联合像素最大值，px | 4.580123863 | 4.399584617 | 4.404310853 |

完整场景的最大角点残差始终位于留出 **姿态 25、角点 23（从 0 编号）**。该角点与对应隔离图的检测位置相差 **4.394682402 px**；该帧 40 个配对角点的差异 RMS 为 **0.709252104 px**。它没有进入拟合，也没有从评分中移除。这里只定位到实际检测差异，未把它归因于未经验证的物理遮挡或镜头问题。

17 个可见训练帧的配对角点最大差异仅 **0.000854492 px**，见 `paired_image_corner_comparison.json`。完整场景方案的训练支持也从 24 帧变成了 17 帧，因此不能仅凭较小 P95 断言完整背景改善了标定。

不利变化同时保留：

- 24 帧训练的联合像素 RMS 从 **0.256877676** 降到 **0.089275305 px**，但最大值从 **0.526866105** 增到 **0.540029320 px**。17 帧方案对应 RMS 从 **0.249672469** 降到 **0.087553452 px**，最大值从 **0.526866105** 增到 **0.533273803 px**。平方和最小化没有保证每个点的最大误差减少。
- 隔离图留出的 PnP 闭合旋转 RMS 从 **0.153232016°** 增至 **0.159770903° / 0.162763220°**。
- 17 帧方案相对 24 帧方案的相机旋转、安装旋转、共同留出像素 RMS 和完整场景最大点误差均没有更好；完整场景最大点误差为 **0.699037325 mm**。
- 完整场景缺测仍为 7 帧，留出最大像素残差仍约 4.4 px。拟合改善没有补齐可见性或真实数据。

## 可观测性、执行与回归

原 `motion_excitation` 的判据不变：至少两个相对转动大于 0.1°，归一化旋转轴的第二奇异值大于第一的 5%。24 帧训练轴奇异值仍为 `[3.861773093, 2.243907595, 1.746879298]`，相对旋转范围 **2.320413°–41.131747°**。17 帧为 `[3.091664953, 2.033056352, 1.519305660]`、**2.320413°–35.755564°**。

两项联合优化的列归一化雅可比秩都为 12，条件数分别 **78.060863 / 74.807272**。这是局部数值可辨识性诊断，没有将其当作物理标定不确定度。两项均在 10 次函数评价后以 `ftol` 停止，数值雅可比带来的实际残差调用各为 251 次；优化自身耗时分别 **0.080343 / 0.079092 s**，含进程启动、图像重检测、记录和评分的整次命令耗时 **3.181464 s**。

原 30 帧存档 PnP 的 RMS 重算最大差异为 **1.5168422e-14 px**。33 个拟合/图像来源文件的前后 SHA-256 一致，评价阶段另行哈希的真值文件也不变，共保护 **34 个输入文件**。源码快照和四个代码文件的哈希已保存。本进程 OpenCV 线程数为 1，OMP、MKL、OpenBLAS 均为 1；没有申请 MuJoCo 锁。

在工程根目录复现，输出目录必须从未存在：

```bash
env MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m daiyi_grinding.layout_hand_eye_refinement \
  --input runs/enterprise_offline_20261123/layout_alignment_20261202/verification_05/camera \
  --output runs/enterprise_offline_20261123/layout_alignment_20261202/hand_eye_refinement_new
```

相关回归：

```bash
env MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m unittest \
  tests.test_layout_hand_eye_refinement tests.test_layout_alignment tests.test_calibration -v
.venv/bin/python -m ruff check \
  src/daiyi_grinding/layout_hand_eye_refinement.py tests/test_layout_hand_eye_refinement.py
.venv/bin/python -m ruff format --check \
  src/daiyi_grinding/layout_hand_eye_refinement.py tests/test_layout_hand_eye_refinement.py
```

实际 **31 项相关单测、Ruff check、Ruff format check** 通过，命令与退出码见 `targeted_checks.json`，日志见 `targeted_tests.log`。9 个新 CPU 测试覆盖同时恢复两未知位姿、check 像素/FK 污染不影响优化输入、truth/PnP/check 字段拒绝、单位与尺寸错、缺角点/非刚体矩阵、PnP 距离单位错、原 split 改动、单轴退化、17 帧支持保留、评价参考不随拟合安装矩阵移动及历史目录保护；合成恢复测试显式阻断 MuJoCo 创建、渲染、FK 和积分边界。

这 9 项新增测试已纳入全仓验证，645 项单测全部通过。[验证日志](../runs/enterprise_offline_20261123/integration_20261202/verify_01.log)

## 产物与现场待采

| 产物 | 内容 |
|---|---|
| `result.json`、`execution.json`、`status.json` | 汇总、实际退出码/耗时、CPU 环境 |
| `fit_inputs_isolated.json`、`fit_inputs_full_scene.json` | 两项完整训练输入，排除 check、PnP 与真值 |
| `fit_isolated.json`、`fit_full_scene.json`、`estimates_before_truth.json` | 几何初值修正后的矩阵、代价、支持、可观测性与求解状态 |
| `evaluation_without_truth.json` | 全部角点残差、固定 PnP 闭合、原分组 |
| `evaluation_only_scores.json` | 原固定参考下的每点毫米误差及位姿评价 |
| `full_scene_observations.json`、`full_scene_visibility_cpu.json` | CPU 实际重检测角点/PnP、23 成功及 7 缺测 |
| `paired_image_corner_comparison.json` | 同姿态隔离/完整场景角点的观测差异 |
| `input_hashes.json`、`evaluation_only_input_hashes.json`、`source_snapshot/` | 来源身份与拟合/评价阶段分离 |
| `comparison.html`、`comparison.png` | 可切换两套留出观测的比较图、静态图 |
| `targeted_checks.json`、`targeted_tests.log` | 31 项相关回归与两项 Ruff 的实际记录 |

现场 CAD 配准、夹具/抓手版本差异和相机光心缺测继续按[原布局报告的待采表](layout_alignment_20261202.md#复现与真实待采项)处理。本次未改变 60 m² 现场是否与 CAD 对齐的结论，也没有把拟合矩阵写入站内相机配置。

手眼实测至少还需设备序列号、真实 K/畸变和棋盘尺寸原始读数，实际板安装与 TCP 基准，带时间戳的原始 RGB/深度和同步编码器/FK，多轴标定姿态、预先固定的独立留出姿态及可见性记录。还需把相机标定、FK、TCP、装夹重复性和深度误差共同带入真实误差预算，并在磨后同点复测尺度上独立验证。当前的渲染改善不能代替这些采集与验收。
