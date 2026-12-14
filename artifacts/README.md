# 仿真视频与实验结果

2026 年 12 月 14 日交付。建议先看转台空走和局部回磨，再查同一行的结果与取帧记录。时长按视频播放时间计算，仿真运动时间以执行记录为准。

## 正式演示与历史基线

| 场景 | 视频 | 核对资料 |
| --- | --- | --- |
| 侧相机扫描 097，主轴关闭，沿拼缝和毛刺空走 | [22.0 秒](videos/turntable/097-clearance.mp4) | [结果](results/station/turntable_20261213/validation_02/mixed/result.json) · [帧索引](results/station/turntable_20261213/replay_03/frames.json) |
| 097 低去除率拼缝，复检后局部回磨 | [25.1 秒](videos/turntable/097-regrind.mp4) | [两轮结果](results/station/turntable_20261213/validation_02/097_wear/result.json) · [帧索引](results/station/turntable_20261213/replay_wear_03/frames.json) |
| 机械臂抓持 097，整站与工件双视角 | [47.8 秒](videos/grasp/097-dual-view.mp4) | [逐帧校验](results/company_expansion_20261202/process_video/cad_097_02/verification.json) · [时间表](results/company_expansion_20261202/process_video/cad_097_02/time_map.csv) |
| 抓持 s01 杯壳照片近似模型，双视角 | [46.5 秒](videos/grasp/s01-dual-view.mp4) | [逐帧校验](results/company_expansion_20261202/process_video/company_s01_02/verification.json) · [时间表](results/company_expansion_20261202/process_video/company_s01_02/time_map.csv) |
| 097 抓件闭环回放 | [33.3 秒](videos/grasp/097-closed-loop.mp4) | [实验报告](../docs/grasp_regrind_experiment_20261127.md) |
| FR5 原始演示与基线复现 | [原始 120.9 秒](../results/demo_v3/demo.mp4) · [复现 120.9 秒](videos/fr5/reproduction.mp4) | [复现对照](results/perception/defect_study_20261118/reproduction_comparison.json) |
| FR5 混合缺陷与薄拼缝，种子 6007 | [混合 133.2 秒](videos/fr5/mixed-6007.mp4) · [薄拼缝 31.6 秒](videos/fr5/thin-6007.mp4) | [混合结果](results/perception/defect_study_20261118/selected_robust_local_mixed_6007/result.json) · [薄拼缝结果](results/perception/defect_study_20261118/selected_robust_local_thin_6007/result.json) |

## 历史导出与试拍

- 转台第二版保留[空走](videos/archive/turntable-clearance-02.mp4)与[回磨](videos/archive/turntable-regrind-02.mp4)。正式演示采用第三版。
- [097](videos/archive/097-incomplete.mp4) 和 [s01](videos/archive/s01-incomplete.mp4) 的首次双视角导出中途停止，仅保留片段。原始中断标记见 [097 记录](results/company_expansion_20261202/process_video/cad_097_01/INCOMPLETE.json)和 [s01 记录](results/company_expansion_20261202/process_video/company_s01_01/INCOMPLETE.json)。
- [097 试拍一](videos/archive/probe-097-01.mp4)、[097 试拍二](videos/archive/probe-097-02.mp4)、[s01 试拍](videos/archive/probe-s01-01.mp4)仅用于查看机位与构图。

## 查找结果

| 目录 | 关键记录 |
| --- | --- |
| [工位](results/station/) | [本次空走复跑](results/station/delivery_20261214_01/clearance/) · [转台 17 组核对](results/station/turntable_20261213/validation_02_audit.json) · [精细模式 43 份记录](results/station/precision_20261213_01/summary.json) · [抓件与转台回归](results/station/framework_check_20261213_01/) |
| [感知](results/perception/) | [966 份逐样本指标](results/perception/defect_study_20261118/metrics_by_sample.json) · [整站留出评测](results/station/workstation_upgrade_20261119/holdout_final_9201_9202/benchmark.json) · [薄余量复拍](results/perception/thin_reinspection_20261202/) |
| [工艺](results/process/) | 去除率、刀具间隙、连续加工和配对对照 |
| [验证](results/validation/) | 配准、规划、随臂采集、离线验收和可靠性模拟 |
| [抓件复检](results/functional_resume/) | [薄拼缝两轮放行](results/functional_resume/thin_120483_finite_03/result.json) · [低位毛刺部分完成](results/functional_resume/burr_2026112397_low_camera_02/result.json) |
| [公司样品研究](results/company_expansion_20261202/) | [缺陷坐标](results/company_expansion_20261202/defect_locations_final/defects.csv) · [四种方法留出评测](results/company_expansion_20261202/learning/benchmark_02/report.md) · [分类型召回图](results/company_expansion_20261202/learning/benchmark_02/generated_kind_recall.png) |
| [冻结检测器](results/learned_grinding_20261121/) | [训练回执](results/learned_grinding_20261121/training_01/training_receipt.json) · [冻结测试](results/learned_grinding_20261121/test_01/evaluation.json) · [权重登记](../config/learned_detector.json) |

在[清单](manifest.json)中搜索原始路径或 SHA-256 即可定位文件。历史基线继续从仓库根目录的 `results/` 读取。下载、校验与失败判据见[交付说明](../docs/delivery.md)。
