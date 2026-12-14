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

## 感知、标定与模型

`calibration.py` 提供角点检测、PnP 和手眼变换求解。`layout_alignment_experiment.py` 用 ESTUN 关节模型采集模拟标定图像。`cad_defects.py` 生成带缺陷的 CAD 观测，`defect_study.py` 对同一观测运行算法，`study_audit.py` 独立核对评分与留出划分。

`workstation_model.py` 从基础装配和工件配置构造工位。`fixed_station/model.py` 把抓手换为模拟磨头，工件随转台分度。直接查看两种装配时使用[场景与工件索引](../assets/ier220_workstation/README.md)。

## 文件与环境

`serve.py` 只接受 ESTUN 抓件工位，网页子进程使用 `sys.executable`。重新执行前会比对源文件、工件和模型哈希。完整观测、关节命令、反馈及源码快照保存到 `runs/`，交付摘要进入 `artifacts/results/`。

基础依赖在 `pyproject.toml` 声明，本机已安装的精确版本在 `requirements.lock.txt`。CPU/MuJoCo 环境与 GPU 模型环境独立。可选的 GPU 同步脚本仅传输源码与项目说明，服务器模型保留原位。
