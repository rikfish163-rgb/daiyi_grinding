# ESTUN iER220-2700 场景与工件

将整个 `ier220_workstation/` 目录复制到目标电脑，在 MuJoCo 查看器中打开 XML。所有网格按相对路径引用。长度单位为米，关节角单位为弧度。

## 完整工位

| 场景 | 文件 | 用途 |
| --- | --- | --- |
| 097 固定在转台，机械臂持模拟磨头 | [scene_turntable_097.xml](scene_turntable_097.xml) | 固定侧相机 `inspection`、转台、夹具、主轴和工具中心点 `tool_tcp` |
| 097 由机械臂抓持，磨具固定 | [scene_grasp_097.xml](scene_grasp_097.xml) | 含抓手、固定砂带、夹具和转台。初始由夹具固定，抓手约束尚未启用 |

这两份快照来自 `mixed`、种子 `7007` 的空走配置，共用[五处合成缺陷](meshes/defects/097_mixed_7007/)。在查看器载入 `scan_start` 关键帧可恢复扫描起点的关节位置与控制量。选择 `cell_overview` 看整站，`inspection` 看扫描视角，`process_closeup` 看局部。磨头是仿真简化几何，尚无供应商刀具数模。

XML 不包含控制程序。按[首页命令](../../README.md#快速开始)运行识别、规划、空走或模拟加工。每次运行的 `scene.xml` 包含该次的装夹和缺陷，依赖原实验路径。此处发布的两个快照把所有网格改为目录内引用，并用 `replay.json` 首帧的机械臂角度设置 `scan_start`，不改变默认工位配置。

## 单独查看工件

| 工件 | MuJoCo 模型 | 网格 | 来源 |
| --- | --- | --- | --- |
| 097 底座 | [XML](meshes/workpiece/wp_097.xml) | [STL](meshes/workpiece/wp_097_c0.stl) | [CAD 工件配置](../../config/workpieces/wp_097.json) |
| 021 底座 | [XML](meshes/workpiece/wp_021.xml) | [STL](meshes/workpiece/wp_021_c0.stl) | [CAD 工件配置](../../config/workpieces/wp_021.json) |
| s01 杯壳 | [XML](meshes/workpiece/wp_s01.xml) | [STL](meshes/workpiece/wp_s01_c0.stl) | 照片近似 |
| s02 方盘 | [XML](meshes/workpiece/wp_s02.xml) | [STL](meshes/workpiece/wp_s02_c0.stl) | 照片近似 |
| s03 侧腔壳体 | [XML](meshes/workpiece/wp_s03.xml) | [STL](meshes/workpiece/wp_s03_c0.stl) | 照片近似 |

单件 XML 与同名编号的 STL 放在一起即可加载。照片近似件只能用于形状研究，不能据此确认尺寸、夹持或加工精度。

## 基础装配和部件

- [scene.xml](scene.xml) 和 [scene_workpiece_021.xml](scene_workpiece_021.xml) 是 097 和 021 的基础装配，供程序生成工位。需要换件空走时使用[021 转台命令](../../docs/turntable_20261213.md)。
- [scene_grasp_sim.xml](scene_grasp_sim.xml) 给 097 增加自由关节。[subassembly_tooling.xml](subassembly_tooling.xml) 用于查看抓手、定位夹具与工件的装配关系。
- [机械臂](meshes/robot/) · [整站设备](meshes/station/) · [抓手](meshes/gripper/) · [夹具](meshes/fixture/) · [原始 CAD](../cad/)
- `collision_*` 保存碰撞计算使用的凸分块，完整场景需要这些目录。`assets/models/` 保存缺陷识别权重。
