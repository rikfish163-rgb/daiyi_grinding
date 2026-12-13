# 公司离线扩产数据契约

本轮入口为 `python -m daiyi_grinding.company_dataset`。生产目录为
`runs/enterprise_offline_20261123/company_expansion_20261202/scale/`。
本入口不修改旧 v2、冻结测试或训练权重，也不调用 MuJoCo 或机器人。

## 单位、来源和隔离

`plan.json` 先固定请求、种子、图像大小、家族分配和生成状态。
`sources/*.json` 固定工件包及网格内容哈希。当前计划使用生产专用
`2027000000` 起的互不重叠种子；诊断冒烟使用独立目录和种子。

- 训练：097、p01–p06、s01/s02 的名义模型与全部参数变体。
- 验证：p07/p08，整个源家族仅出现在验证。
- 测试：企业 CAD 021、样品 s03 的整个家族及全部参数变体。

来源分别为企业 CAD、研究程序化几何、公司照片及约尺寸近似。不能把
程序化模型或照片近似计作新增实物。样品 s03 仅使用已独立验证能联合生成
三类缺陷的 +X、+Y 方向；+Z 根部不支持和 -Y 联合构造失败均保留原结果。
新计划在提交前逐变体检查三类缺陷的支持曲线。s03v001 的 +Y 没有飞边支持，
本轮 revision 1 保留原八个请求并以不同 case ID、新种子和已验证的 +X 替代；
原始计划和修订依据位于 `scale/plan_revisions/`，未复用旧请求身份。

一个 `case_id` 对应一件独立尺寸变体：在母 CAD 上使用可逆的逐轴缩放与
小剪切，不改变母件拓扑。每件保存实际变形后的网格和内容哈希。三处独立
缺陷为飞边、毛刺、浇冒口残根；三者同时存在于磨前实体中。各缺陷拥有独立
根线和身份，不能把多个机位或中间状态重计为独立铸件。计划数与成功数分开；
实际完成数量见 `summary.json` 和独立审计。

## 同一实体、状态和机位

每件有 3 个缺陷目标，每个目标取 overview/local_fov/oblique_fov 三个真实
针孔机位。每个机位固定相机内外参、传感器参数与随机种子，渲染同一实体的
磨前、粗磨残余、薄余量和配对正常参照，共 36 条记录。

状态使用原闭合缺陷网格的顶点对应关系，沿其 CAD 支撑位移收缩正余量：
粗磨保留 45%，薄余量为 `min(18% 原余量, 0.16 mm)`；嵌入母材的壳底保留。
根线不变，各状态体积必须单调减少并为正。正常参照保留同一尺寸变体和同一
机位，去掉全部缺陷。它是配对反事实正常件，不是另一个实测铸件。

本轮曲面回归发现，分别回投紧凑毛刺/残根的上下壳顶点可能选到不同邻接 CAD 面，
造成薄余量壳体负体积。修复后复用生成时共享 CAD chart 的上下顶点对应；参数
`stock_support_policy=shared_synthesis_chart` 明确记录支撑来源。较早成功分片采用
逐顶点回投，保留各自生成器 SHA 和原始实体；所有交付分片均须通过正体积、
状态体积单调及实际文件审计。两种支撑策略不冒充相同版本。

S02 seed 2027110010 还揭示了另一类问题：嵌入壳为正体积，但正余量 chart
塌缩，三个状态没有有效去除。该原分片隔离于
`scale/rejected_compact_support_01/`。新公司入口通过生成器已有的有界候选选择
检查正余量区有向 Jacobian、翻折/塌缩及实际三态去除，不用体积容差改写数字。
公司入口允许在 CAD 各高度的实面采样（`flat_surface_top_band_mm=None`），旧
入口默认仍为顶部 12 mm。可选 `geometry_validator` 只在本入口启用，保留候选
拒绝原因和原种子；不以任意覆盖比例排除有效边缘毛刺。

侧面或曲面根部的法向不必等于全局抽模轴。新机位绕目标法向采样；预设视点
不可观测时，先以保存实体验证，再几何构造包围球外机位并记录原始相机与
成像像素数。原无效机位和失败仍保留，没有更换种子或传感器参数重试。

旧 v2 的磨前使用真实投影；旧中间态仅为重新采样的局部 chart。新数据使用
保存的完整实体投影中间态，不能将两种中间态机制混写为同一个等级。

## 每条记录

`manifest.json` 的 `samples[].directory` 可直接交给现有
`scaled_training.load_scaled_bundle`；`train.jsonl/val.jsonl/test.jsonl` 提供同样的行。
每条记录具有 `case_id/geometry_id/source_family_id/defect_instance_id/trajectory_id/
state_id/view_id/reference_id`，身份按组隔离，不按帧随机切分。

每个样本目录包含：

- `rgb.png`、`semantic.png`、`defect_mask.png`、`protection.png`。
- `arrays.npz`：观测深度、理想深度、母 CAD 配准参照、同尺寸正常参照、
  语义/实例/余量/禁磨邻域、噪声与缺测标记、观测源像素身份。
- `points.npz`：每个有效观测像素反投影得到的 XYZ、normal、原像素行列、
  语义/实例/缺陷 Mask、根部距离/切向和 sigma。它与 RGB-D Mask 一一对应。
- `roots.npz`：全部实际缺陷的根线 XYZ、切向、法向与实例 ID；正常件为空。
- `meta.json`：K、正反两个明确命名的相机变换、传感器参数、来源哈希、状态和范围。
- `trajectory.json`：目标缺陷的名义根部路径 XYZ、法向、固定砂带类别假设；
  正常件为空路径。名义工艺倾角 0°、假设上限 2°，工件包有声明时写入禁磨区数值。

坐标均为米、工件坐标系。`T_A_from_B` 把 B 系列向量映射到 A 系；新 schema
同时写 `T_camera_from_workpiece` 与 `T_workpiece_from_camera`。旧相机记录存在
名字方向歧义；旧文件不回写。新数据的观测注册重投影保存源像素，标签不直接
套用重投影前的像素索引。光栅器为单线程、透视正确 CPU 核，在运行目录由系统
C 编译器编译，原历史光栅器不变。

`dropout` 是注册前理想像素格上的传感器缺测诊断，不能从注册后幸存点中收集，
否则缺测标记会被丢掉。早期批次的该诊断字段通过
`scripts/repair_company_dropout_masks.py` 按保存实体、同机位/参数/种子重建，
修复前数组与元数据保留于 `scale/post_generation/dropout_mask_v1/`；RGB、深度、
语义、点云和身份不变，修复仅补回缺测诊断并声明像素格。最终独立审计检查
所有记录都具备这个坐标声明和一致计数。

## 生成、恢复和核验

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl \
  .venv/bin/python -m daiyi_grinding.company_dataset \
  --output runs/enterprise_offline_20261123/company_expansion_20261202/scale \
  --workers 12
```

同一命令恢复原计划。改变种子、尺寸或配额会拒绝复用。完成分片写入
`cases/<case_id>/manifest.json` 后原子发布；中断尝试保留在 `partial/`，不会计入
训练 manifest。只有一个生成器应写同一目录；未承诺多个生成器并发写入。
根 manifest 每 14 个完成分片及结束时发布。所有原失败与中断日志保留。

实际环境中断曾留下八个已改名但内容为零的分片；原件保存在
`scale/rejected_interrupted_shards_01/`。发布现先同步文件与子目录，原子改名后
再同步父目录；恢复前验证已有分片的文件、JSON 和 NPZ 容器。损坏分片明确
拒绝，须依据记录隔离后用原请求重建。普通进程中断已实际经历恢复；断电后的
完整保证仍取决于文件系统和存储硬件，不以一次运行宣称认证。

```bash
.venv/bin/python -m daiyi_grinding.company_dataset --mode audit \
  --output runs/enterprise_offline_20261123/company_expansion_20261202/scale
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python scripts/audit_company_dataset.py --workers 8 --full \
  --output runs/enterprise_offline_20261123/company_expansion_20261202/scale \
  --historical-manifest runs/enterprise_offline_20261123/dataset_scale_20261124/dataset_v2/manifest.json
```

快速审计全查所需文件、每件抽查数组；独立审计全查文件、点云计数、Mask、
路径、相机和状态身份，`--full` 再检查每一条 RGB-D 与点云逐像素对应。
回归测试使用 `python -m unittest discover -s tests -p test_company_dataset.py -v`。

## 验证边界

本数据没有新增物理样品或真实扫描。维度扰动是研究假设，不代表企业铸造公差。
点云由观测像素反投影，实际采样间距随距离和机位变化，不冒充均匀亚毫米扫描。
RGB 使用几何着色和领域随机化。材料去除为同网格几何收缩，不是磨削力、磨损或
去除率的实测模型。名义 XYZ 路径只用于监督根部带，不保证覆盖、可达性、
碰撞、TCP 积分或实机执行；对应等级在每条 `trajectory.json` 中明确为 false。
