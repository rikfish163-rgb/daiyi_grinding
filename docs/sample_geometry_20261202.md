# 三件样品的离线参数模型

依据 `feishu_docs/工件样品概况__wiki-PgR0wKBsZitEVtk7LSzchUaKn5c.md`
和其10张照片，新增 `daiyi_grinding.sample_castings.materialize_sample_castings`。
外廓采用文档约尺寸；腔体、孔口、正常唇缘和支承按照片近似。壁厚、内径、
隐藏曲面和坐标基准均为研究假设，没有企业图纸或实物标定依据。

产物根目录为
`runs/enterprise_offline_20261123/company_expansion_20261202/`。

## 数量与来源

| 代号 | 照片所述约外廓/mm | 实际STL面数 | 保留的拓扑 |
| --- | --- | ---: | --- |
| s01 | 直径120，高69 | 2,560 | 开口杯腔、杯底、偏心小孔及杯口凸耳 |
| s02 | 175×175×60 | 2,816 | 方圆外法兰、圆盘、中心贯通孔、连续裙边 |
| s03 | 170×150×150 | 82,196 | 非对称侧腔、大小相对侧口、支承、底脚及顶部凸台 |

`sample_cads/` 已实际生成3个名义包、12个参数变体，共15包。
每族4个变体，编号 `s01v001` 至 `s03v004`；名义包编号为 `s01/s02/s03`。
变体外廓和相关参数各在名义量的±6%内确定性变化，固定采样种子由族号和变体号决定。
它们仍只对应照片所述3件样品的3个来源族，不能计作15件独立实物。

`sample_geometry/nominal_manifest.json` 列3件名义模型；
`sample_geometry/parameter_variant_manifest.json` 列全部15包及绝对路径。
训练、验证和测试按包内 `source_family_id` 或 `split_group` 整族隔离。
名义版和其变体不得分入不同数据集来声称未见工件泛化。

## 接口及加载

```python
from daiyi_grinding import dataset_pipeline as dp
from daiyi_grinding.sample_castings import materialize_sample_castings

# 新目录默认只生成3件名义模型；增加此参数才生成变体。
records = materialize_sample_castings(new_output, variants_per_family=4)
package = dp.load_workpiece_package(records[0]["package_path"])
mesh = dp.load_mesh(package.mesh_path)
```

`wp_s01.json`、`wp_s02.json`、`wp_s03.json` 可被现有 `dataset_pipeline`
和 `scaled_dataset` 加载。包内 `mesh_path` 是相对包目录的文件名；
返回记录的 `mesh_path/package_path/geometry_path/scene_path` 是绝对路径。
网格名保持 `wp_<workpiece_id>_c0.stl`，因此现有CAD身份解析也可读取变体。
使用manifest选择包文件；`wp_*_geometry.json` 是几何说明，并非工件包。

生成器复用内容完全相同的既有产物；遇到同名而内容不同的文件会拒绝覆盖。
导出前、STL float32重载后均检查闭合和一致绕向，并要求一个连通实体。
不引入布尔几何或图形依赖，不导入torch或MuJoCo，不修改默认工位。

## 局部坐标与候选薄边

全部网格坐标单位为米，参数说明中的长度单位为毫米。右手系原点位于
XY外廓包围盒中心、最低点Z=0。s01/s02的+Z分别朝杯口和盘顶，
s03的+Z从底脚朝顶部凸台、+Y朝大腔口、-Y朝小圆口。s01/s02周向零位是人为定义。
这些坐标没有与相机、企业图纸、机器人或实体夹具配准。

各包内 `geometry_notes` 及相应 `wp_*_geometry.json` 提供：

- `normal_structures`：必须保留的正常唇缘、孔口和支承及名义尺寸。
- `parameters_mm_before_envelope_fit` 和 `envelope_fit_scale_xyz`：几何原语参数
  以及逐轴外廓拟合比例；变体的实际尺寸须使用这些数值，文字尺寸为名义版参考。
- `candidate_roots`：49点闭合候选根线、向各轴扩4 mm的 `roi_bounds_m`、
  `normal_stock_at_root=true` 和 `removal_authorized=false`。

s01候选线位于上部外壁与口沿接合处；s02位于环向裙边邻接处；
s03提供大口法兰外周和上接口两条线。点列投影在生成网格的三角面上，
只供合成附着位置、采集可见性和站内研究对照，不是照片中真实缺陷的确认根线。
正常唇缘和裙边本体没有被标为缺陷，照片中的破损、锈蚀和薄片没有伪装成正常结构。

## 独立研究场景

每包附 `wp_*_research.xml`，包含固定工件可视网格和外扩1 mm的AABB碰撞盒。
AABB有意封住空腔，不能用于证明磨头可进入侧腔或孔内；原始可视网格仍保留真实空口。
`research_simulation.fixture` 明确为 `isolated_fixed_body`，实体夹持变换为空，
`real_grasp_calibrated` 和 `physical_changeover_validated` 均为false。

严格工位包加载器只接受三位数字ID，不能把 `s01/s02/s03` 直接登记成工位实物。
站内适配须另行声明研究别名、场景、碰撞分解及夹持假设，不能沿用097的实物基准。
MuJoCo模型创建、渲染和积分仍必须使用
`runs/enterprise_offline_20261123/mujoco.lock`，CPU线程数各设为1、`MUJOCO_GL=egl`。
15 个独立 XML 均已实际编译。编译后相对源 STL 的外廓最大差值为 0.0000136 mm。杯壳、方盘、侧腔壳体另用研究工位包 901–903 完成携件加工。[逐包静态尺寸](../runs/enterprise_offline_20261123/company_expansion_20261202/sample_geometry/research_scene_compilation.json) · [整站运动及磨后复检](../runs/enterprise_offline_20261123/company_expansion_20261202/station/report.md)

## 验证与限制

局部测试覆盖实际STL闭合、单实体、外廓、杯底和偏心孔、中心通孔、大小侧口通道、
现有加载器、包迁移、覆盖保护及同族变体。`sample_geometry/geometry_validation.json`
保存3件重载结果、特征计数和单种缺陷探针。全部15包已通过生成器的STL重载检查。
`sample_geometry/nominal_observations/` 保存9幅192×192几何深度观测及相机参数，
`nominal_geometry_views.png` 是其检查图，均为本地合成，没有真实相机采集。

默认+Z提取下，s01/s02在种子20261202的飞边、毛刺、浇冒口残根单种探针通过；
s03毛刺和浇冒口残根通过，但飞边根部离开CAD，不能宣称此配置支持全部缺陷。
直接重新提取、使用+X方向后，s03在种子20261202、17、31下同时生成三种缺陷通过，
记录见 `sample_geometry/s03_x_draft_joint_probe.json`。这只证明这些离线合成实例的几何支撑。

侧向探针发现现有管线缓存键未含特征配置，以及 `mean_top_access` 混用draft帧法向与
工件帧方向的问题，已由数据负责人修复；本模块未修改这些共享源码。
`s03_draft_probe.json` 是修复前绕开缓存的方向对照。
修复后的独立结果位于 `sample_geometry/post_fix_probe_01/results.json`，
记录实际使用方向的断言、管线源码SHA及原始失败。128×96局部观测中，
s03在+Y大腔口方向的飞边/毛刺/残根可见像素为131/1794/5348，
-Y小口方向为105/2630/3693，+X方向为155/2402/4993，均为种子20261202的单种缺陷。
+Y和+X在种子20261202、17、31下的三种缺陷联合生成均通过；
-Y的三种子联合生成均失败，原因分别为毛刺精确投影离开CAD、毛刺与已有缺陷重叠、
飞边精确投影离开CAD。不能将-Y单种成功说成联合成功；+Z的飞边失败仍然保留。
这些局部观测为合成可见性核对，没有穷尽变体、种子或真实相机条件。

初始STL量化失败及受旧缓存影响的探针
保留在 `sample_geometry/rejected_geometry_01/`，不得作为正式可用几何或方向验证。
首次申请统一仿真锁时有其他实验占用，状态记录在 `sample_geometry/research_scene_validation.json`。随后取得锁，15 个研究模型全部完成编译及尺寸核验。本体运动和磨后观测采用独立工位记录，企业实测仍待采集。[15 个模型的编译结果](../runs/enterprise_offline_20261123/company_expansion_20261202/sample_geometry/research_scene_compilation.json)
