# 戴屹视觉打磨

用 RGB-D 观测识别铸件毛刺和拼缝，生成工具轨迹，在 MuJoCo 中验证运动、模拟去除、复检与有限轮次的局部补磨。当前版本只用于离线研究和仿真，没有接入实机控制。

**先看演示**　[转台空走 · 22 秒](artifacts/videos/turntable/097-clearance.mp4)　[复检与局部回磨 · 25 秒](artifacts/videos/turntable/097-regrind.mp4)　[抓件双视角 · 48 秒](artifacts/videos/grasp/097-dual-view.mp4)

[全部视频与实验结果](artifacts/README.md) · [交付与验收](docs/delivery.md) · [代码结构](docs/architecture.md) · [实验记录与历史命令](docs/experiment_guide.md) · [开发约定](CONTRIBUTING.md) · [工程交接](HANDOFF.md)

## 直接打开 MuJoCo 场景

下载完整的 [ier220_workstation](assets/ier220_workstation/) 目录，保留 XML、网格和碰撞目录之间的相对路径。在 MuJoCo 查看器中打开 [097 转台持磨头](assets/ier220_workstation/scene_turntable_097.xml) 或 [097 抓件工位](assets/ier220_workstation/scene_grasp_097.xml)。两者都带 `scan_start` 扫描起点。单独查看工件可打开 [097](assets/ier220_workstation/meshes/workpiece/wp_097.xml) 或 [021](assets/ier220_workstation/meshes/workpiece/wp_021.xml)。

[全部场景、工件和部件索引](assets/ier220_workstation/README.md)列出文件用途。XML 加载模型和初始状态，完整识别、规划及执行流程由下方命令启动。

## 选择仿真工位

| 场景 | 入口 | 默认行为 | 结果判据 |
| --- | --- | --- | --- |
| [转台固定工件，机械臂持磨头，侧相机扫描](docs/turntable_20261213.md) | `daiyi-turntable` | 主轴关闭，空走一轮 | `stage_one_passed` 检查识别、运动与整件覆盖 |
| [机械臂抓件，固定砂带或磨轮](docs/workstation_simulation.md) | `daiyi-workstation` | 模拟去除，最多两轮 | 检查全部路径、执行反馈与复检 |

转台加 `--mode removal` 可模拟加工，默认最多三轮。`--precision` 启用[精细模式](docs/turntable_precision_20261213.md)。余量不确定、存在过磨风险或无法规划时停止并记录原因。观测放行与仿真几何达标分开统计，现场精度、材料响应和表面质量仍需实测。

## 快速开始

在仓库根目录执行。环境需要 Linux、Python 3.12 或更高版本、Git LFS 和可用的 EGL。Ubuntu 还需要 `libegl1`、`libgl1` 和 `fonts-noto-cjk`。仅查看视频可以直接从上方链接下载。

```bash
git lfs install --local
git lfs pull --include="artifacts/videos/**,assets/cad/**"
bash scripts/bootstrap.sh
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base=runs/enterprise_offline_20261123
mkdir -p "$base"
.venv/bin/python scripts/verify_artifacts.py --decode
```

每次运行使用新的输出目录。转台入口自行持锁，抓件入口由调用方持锁。下列两条命令均为空走。

```bash
.venv/bin/daiyi-turntable --output "$base/turntable_demo_01"
flock "$base/mujoco.lock" .venv/bin/daiyi-workstation \
  --mode clearance --case thin --seed 120483 --realtime-factor 0 \
  --output "$base/grasp_demo_01"
```

查看输出目录中的 `result.json` 和 `source_hashes.json`。抓件工位可用 `.venv/bin/daiyi-serve --port 8848` 启动[本地演示](http://127.0.0.1:8848/)。完整检查命令与失败样例见[交付说明](docs/delivery.md)。

## 目录

| 路径 | 用途 |
| --- | --- |
| [src/daiyi_grinding](src/daiyi_grinding/) · [web](web/) | Python 主包、工位入口和本地网页 |
| [config](config/) · [assets](assets/) | 工件与工位配置、CAD 源件、仿真网格、冻结模型 |
| [tests](tests/) · [scripts](scripts/) | 测试与固定样本、安装、验证、导入和导出工具 |
| [artifacts](artifacts/) | 本次交付的视频、结果、配置样例和 SHA-256 清单 |
| [docs](docs/) · [硬件资料](docs/hardware/) | 实验方法、局限、复现命令和设备资料 |
| `runs/` · `external/` | 本地完整运行记录与独立外部项目，均不入库 |

原始资料索引见 [INDEX_LOCAL.md](INDEX_LOCAL.md)。历史实验中记录的本机路径用于追溯，交付文件以[清单](artifacts/manifest.json)中的仓库相对路径为准。
