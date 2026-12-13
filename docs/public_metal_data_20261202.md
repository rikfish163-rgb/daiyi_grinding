# 公开金属与工业实拍数据复用（2026-12-02）

本路产物保存于
`runs/enterprise_offline_20261123/company_expansion_20261202/public_data/`。
三源原始包已完整取得，共 **11,119,970,398 字节**，通过归档 SHA-256 核验；MSDD 同时通过发布者 MD5 核验。统一索引为 **20,427 条图像记录**，另完整保留 MSDD **138,585 张原始单光照图**，不将它们重复计为独立工件。`bundle_summary.json`、`asset_audit.json` 和 `msdd_asset_audit.json` 保存最终取得与核验结果。本目录共约 22 GiB。

## 原始来源与用途

| 来源 | 实际取得与索引 | 数据许可与边界 |
| --- | --- | --- |
| [叶轮铸件原发布者](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product)，Ravirajsinh Dabhi / PILOT TECHNOCAST | v2 原始 ZIP，104,965,698 字节；1,300 张 512×512 未增强图（781 defective / 519 ok），另有 7,348 张 300×300 预增强图；实际均编码为 RGB | CC BY-NC-ND 4.0；非商业研究示范单独保存。离线不自动等于非商业，本源及其研究模型不并入企业训练、部署或验收包；不分发数据改编物 |
| [BTAD 原作者仓库](https://github.com/pankajmishra000/VT-ADL)，beanTech / Mishra 等 | [主发布 ZIP](https://avires.dimi.uniud.it/papers/btad/btad.zip)，1,229,193,337 字节；2,540 张图，290 份作者二值掩码；分辨率为 1600×1600、600×600、600×800 | 作者 README、包内 README 及链接明确为数据 CC BY-SA 4.0；企业离线研究可用，数据改编及分发保留署名与相同方式共享条件。产品材料未逐类声明，不能将三类都写成金属铸件 |
| [MSDD 主发布记录](https://doi.org/10.57760/sciencedb.10794)，Lin Wu / 北京航空航天大学 | 完整 `MSDD.rar`，9,785,811,363 字节，发布者 MD5 `26607e725c30f926945061e1bd442efa`；157,065 个成员含 9,239 张实际 640×640 混光图、9,239 份 XML、2 个划分文本和 138,585 张原始光照图 | 原站 JSON-LD 明确 PUBLIC、CC BY 4.0。真实铸造金属表面，可用于企业离线图级研究；混光图是实拍多光照混合的伪彩色图，不是自然 RGB、三维深度或去除量真值 |

原包、下载回执、原站元数据和许可文本均保留。`records.jsonl` 保存图像形状、像素单位、原始分类和划分、路径与 SHA-256；MSDD 另有 `msdd_records.jsonl`，保留原 XML、类别、原始框及文件时间组。路径相对于本目录，掩码与观测不重复计为样本。

## 已发现的数据问题

- 叶轮预增强集有 **64 组完全相同的图跨原 train/test**，均为 ok；字节与解码像素哈希均证实。本轮评测排除全部 7,348 张预增强图，只用 1,300 张未增强图。另检查原图的旋转、镜像及中心 80% 裁切近重复，未发现匹配。此检查不证明任意裁切或同一实物的独立性。
- BTAD 有 **11 张异常图的作者掩码全零**（02 类 1 张、03 类 10 张）；保留原图级标签和空掩码事实，不补画真值。实际 01/02/03 训练目录分别为 400/399/1000 张，与 README 中产品 2、3 的数量对应相反，统计按原文件目录。
- MSDD 的 **4,208 个框全部 `ymax == xmax`**；其中 **2,273 个框**越界或倒置，涉及 **2,031 张图**。另 **8,766 份 XML** 的声明尺寸与实际 640×640 图不一致。全部空间监督停用，原数字保留；不猜测缩放、补齐或修正 `ymax`。
  例如原始 `Annotations/20240204_144153_Gige[1]d.xml` 的框为 `[167, 516, 222, 222]`，直接出现 `ymax < ymin`；可从完整原包及保留的 XML、成员 CRC 和索引逐项复核。
- MSDD 按 XML 的对象存在性实际得到 **5,747 正常 / 3,492 异常**，与发布说明 5,746/3,493 各差 1。八类原始对象计数为 inclusion 1,825、dent 915、parting_line_crack 864、mould_scuffing 187、pockmarks 156、stamp_collapse 133、cut_marks 96、misrun 32。这些类别不是可自动去除的毛刺标签。
- MSDD 原划分为 6,289 train / 2,950 test，跨两者共享 **327 个文件时间组**。本轮重新按时间组划分，合并完全相同像素跨组的情况，排除 33 张完全重复图。1,511 个文件时间组不是 1,511 件已证明独立的实物。

## 固定留出结果

特征为固定 64×64 HOG 与 16×16 灰度，不导入 torch、不使用 GPU。所有归一化只拟合训练集；阈值只由验证集决定。源码快照、固定划分、模型、逐图预测和重放审计保存在 `benchmarks/`。

| 来源 / 方法 | 训练 / 验证 / 测试图数 | TP / FP / FN / TN | 图级 F1 | AUROC |
| --- | --- | --- | --- | --- |
| 叶轮原图：固定 L2 逻辑回归，非商业研究 | 897 / 193 / 210 | 113 / 0 / 1 / 96 | 0.995595 | 0.999635 |
| BTAD 01：正常样本最近邻 | 365 / 35 / 70 | 36 / 1 / 13 / 20 | 0.837209 | 0.896987 |
| BTAD 02：正常样本最近邻 | 355 / 44 / 230 | 85 / 0 / 115 / 30 | 0.596491 | 0.770500 |
| BTAD 03：正常样本最近邻 | 905 / 95 / 441 | 22 / 3 / 19 / 397 | 0.666667 | 0.955122 |
| MSDD：按文件时间组隔离的固定 L2 逻辑回归 | 6,371 / 1,403 / 1,432 | 377 / 359 / 175 / 521 | 0.585404 | 0.692513 |

MSDD 三个划分分别包含 1,047/229/235 个文件时间组。所有来源的固定划分均检查图族、字节与解码像素无跨划分重叠；不声称已证明同实物分离。BTAD 阈值取正常验证分数的第 99 百分位；逻辑回归阈值取验证 F1 最优，测试标签不参与选择。MSDD 初次 500 次迭代未收敛记录保留；相同划分在读取测试分数前仅将求解迭代上限提高到 3,000，实际 1,078 次收敛。

2,383 个留出预测重放最大分数差均为 0，混淆矩阵与所报指标一致。来源、任务、标签和训练方式不同，表中分数不能作为模型优劣的跨数据集排名。

MSDD 冻结评测输入又与完整原包逐图、逐 XML 核对一致，并从完整原包重放 1,432 个预测。准备期协议与原始预测保留原值；最终来源确认见 `msdd_source_finalization.json`。未生成、补画或猜测真实监督。

## 复现与验收范围

使用新的输出目录运行，已有评测目录拒绝覆盖：

```bash
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=runs/enterprise_offline_20261123/company_expansion_20261202/public_data_reproduction
.venv/bin/python -m daiyi_grinding.public_metal_data acquire --output "$out"
.venv/bin/python -m daiyi_grinding.public_msdd_data acquire --output "$out"
.venv/bin/python -m daiyi_grinding.public_msdd_data extract --output "$out"
.venv/bin/python -m daiyi_grinding.public_msdd_data index --output "$out"
.venv/bin/python -m daiyi_grinding.public_metal_data index --output "$out"
.venv/bin/python -m daiyi_grinding.public_metal_baseline --output "$out" --dataset btad
.venv/bin/python -m daiyi_grinding.public_msdd_baseline --output "$out"
.venv/bin/python -m daiyi_grinding.public_metal_data audit --output "$out"
.venv/bin/python -m daiyi_grinding.public_metal_baseline --output "$out" --dataset btad --replay
.venv/bin/python -m daiyi_grinding.public_msdd_baseline --output "$out" --replay
```

叶轮研究示范须另加 `--dataset kaggle_casting --noncommercial-research`，重放用同一模块的 `--replay`。所有许可限制也适用于复现。MSDD 续传先保存原请求和两个精确字节范围，无自动重试，整包发布前核对发布者 MD5 与本地 SHA-256。解码器使用本轮目录下官方 7-Zip 25.01；未修改系统工具。默认只展开全部混光图、标注和划分，原单光素材完整保留于原包与成员清单，避免重复占用磁盘。

MSDD 索引同时给出每张混光图的原始光照成员路径。可按需读取原始 15 光照堆栈，不把它们重复计作独立工件，也不向原始光照图转移有问题的空间标签：

```bash
.venv/bin/python -m daiyi_grinding.public_msdd_data illumination \
  --output "$out" --sample-id '20240204_144153_Gige[1]a'
```

本轮实读这一组得到 `(15, 640, 640)`、`uint8`、单通道像素数组，15 个原始 JPEG 均通过成员 CRC 校验；这是一组读取验证，不将其尺寸外推成全部原始帧的实测统计。

本路 27 项相关单测覆盖解压边界、原字节保留、重复和跨划分泄漏、原始坏框保留、非商业隔离、指标并列分数、分段中断恢复及并发写入拒绝。相关 Ruff 检查通过；全仓验证由主线程统筹。初次索引发现 BTAD 空掩码、旧 p7zip 不支持 RAR5 及未收敛求解的原始日志保留。

本路没有真实金属三维毫米坐标、同件加工前后配对、根线或材料去除边界真值，亦未做实机动作。3D-ADAM 原作者论文明确零件全部为 PLA/FDM；主线程的独立 `public_3d_adam` 下载与塑料深度跨域实验不重复计入这里。CSDD 需联系作者、MVTec 3D-AD 当前需登记、另两项三维候选要求登录；未发送请求或绕过权限。企业三实物仍无自有配对测量，以上公开图级结果不构成企业检测、磨后放行或实机验收。
