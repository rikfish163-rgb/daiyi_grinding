# 主工程结构

主包为 `src/daiyi_grinding/`。使用仓库独立的 `.venv` 和可编辑安装。两个 ESTUN 工位共用观测与运动检查，分别维护工件装夹方式、工具运动学和复检策略。

## ESTUN 工位

| 模块 | 职责 |
| --- | --- |
| `turntable.py` | 固定工件流程、分度扫描、轮次管理与结果发布 |
| `fixed_station/model.py`、`inspection.py` | 机械臂持磨头、固定侧相机和工件坐标观测 |
| `fixed_station/planning.py`、`precision.py` | 工艺选择、进退刀、法向修正与工具避让 |
| `workstation_run.py`、`workstation_session.py` | 抓件仿真主流程与分段会话 |
| `workstation_jobs.py`、`workstation_runtime.py` | 工位选项、CPU 设置与共享仿真锁 |
| `workstation_motion.py`、`workstation_receipts.py` | 关节曲线、预检、积分执行与逐轮运动判定 |
| `workstation_quality.py`、`workstation_regrind.py` | 登记点复检、异常停止与许可段补磨 |
| `file_io.py`、`project.py` | 原子写入、文件哈希、仓库路径与分包源码快照 |

控制流程从观测、标定和许可区域生成路径。执行失败时记录拒绝原因。模拟去除后只根据新观测选择回磨区域，达到轮次上限即停止。合成真值仅用于事后评价。输出按照[交付说明](delivery.md)分成完整本地运行与可分发记录。

## FR5 与历史实验

| 模块 | 职责 |
| --- | --- |
| `project.py` | 主源码、项目资源、固定结果和新运行的路径 |
| `robot_model.py`、`assets.py` | FR5 关节原点、质量和碰撞代理参数、固定版本官方网格 |
| `geometry.py`、`sim.py` | 合成工件、MuJoCo 场景、相机与 FR5 IK |
| `calibration.py` | 图像角点、PnP、手眼变换和外参加载 |
| `perception.py` | RGB-D 几何检测、正常结构分类和 ROI |
| `planning.py`、`execution.py` | 工具路径、姿态、关节命令、预检查和动力学推进 |
| `evaluation.py`、`benchmark.py` | 事后评分、固定种子协议与配对评估 |
| `run.py`、`serve.py` | CLI 主链、运行记录、网页与子进程 |
| `vla_experiment.py` | 本机 prepare/audit、服务器 infer |
| `build_delivery.py` | 独立目录中的 PDF 和可运行源码演示包 |

## FR5 数据流

```mermaid
flowchart LR
  scene[合成场景与 MuJoCo 相机] --> observation[RGB / 深度 / K / 外参]
  observation --> detection[几何检测与 ROI]
  detection --> path[轨迹与工具姿态]
  path --> execution[FR5 IK 与 MuJoCo 动力学]
  execution --> record[runs 独立运行记录]
  scene --> truth[事后评分真值]
  record --> score[评分与审计]
  truth --> score
  observation --> input[本机 VLA 输入]
  input --> gpu[4090 影子推理]
  gpu --> audit[本机候选审计]
```

检测和规划接收观测及标定参数。生成标签只在事后评分使用。`paths.json` 使用世界坐标米和 3×3 工具旋转矩阵；CSV 转为机器人基座毫米与 XYZ 欧拉角，仅用于接口审阅。

## 文件与环境

资源由项目位置定位。主源码可从任意工作目录导入；网页子进程使用 `sys.executable`，视频编码器通过 `imageio_ffmpeg` 定位。FR5 参数和网格读取均在本包内完成。

`results/` 中的演示、标定和评估是固定证据。新运行创建 `runs/` 下的独立目录，记录真实仿真观测、下发给 MuJoCo 的关节命令、反馈和当前源码副本。网页在计算模型变化后要求重新规划，比较实际源码文件。

基础依赖在 `pyproject.toml` 声明，本机已安装的精确版本在 `requirements.lock.txt`。CPU/MuJoCo 环境与 GPU 模型环境独立。双机文件交换只同步主源码或一个明确 run ID 的输入输出，服务器完整模型工程保留原位。
