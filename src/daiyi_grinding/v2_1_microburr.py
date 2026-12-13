"""DefectUNet v2.1 多尺度微毛刺训练及冻结模型配对评测。

复用 v2 的传感器特征与三分类推理契约。微毛刺在正常 RGB-D 上按像素
面积和轴向高度注入，保留原扫描的噪声、漂移及材质；训练与阈值选择按
原有实体分割进行，最终测试单独读取。所有观测均为离线合成数据。
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, OrderedDict
from pathlib import Path

import cv2
import numpy as np

from . import defect_training, project, scaled_training
from .learned_defects import (
    FEATURE_NAMES,
    FEATURE_VERSION,
    LearnedDetector,
    sensor_features,
)
from .real_normal_synthesis import (
    InjectionResult,
    _modulate_shading,
    _placement_geometry,
    _validate_scan,
)
from .thin_reference import _fill_for_geometry

DEFAULT_ROOT = (
    project.ROOT / "runs/enterprise_offline_20261123/dataset_scale_20261124"
)
DEFAULT_DATASET = DEFAULT_ROOT / "dataset_v2"
DEFAULT_INITIAL_CHECKPOINT = DEFAULT_ROOT / "training_v2/model.pt"
DEFAULT_TRAINING = DEFAULT_ROOT / "training_v2_1"
DEFAULT_BENCHMARK = DEFAULT_ROOT / "benchmark_v2_1"
MICRO_HEIGHT_MM = (0.15, 0.60)
MICRO_PIXELS = (5, 60)
CROP_SIZES = (256, 384, 512)
THRESHOLDS = (0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.90, 0.95)


def inject_microburrs(
    rgb,
    depth_m,
    reference_depth_m,
    intrinsics,
    *,
    seed,
    count=2,
    height_range_mm=MICRO_HEIGHT_MM,
    pixel_range=MICRO_PIXELS,
    base_scan_source="synthetic_normal_view",
) -> InjectionResult:
    """在正常扫描上注入局部微毛刺或返回同源正常对照。

    高度为朝向相机的轴向毫米量，面积为当前分辨率下的像素数。几何选址
    与阴影调制复用 ``real_normal_synthesis``；标签和颜色不参与选址。
    同源正常与注入视图必须继承原视图的实体分割。
    """
    rgb = np.asarray(rgb)
    depth = np.asarray(depth_m, dtype=np.float32)
    nominal = np.asarray(reference_depth_m, dtype=np.float32)
    camera = np.asarray(intrinsics, dtype=np.float64)
    _validate_scan(rgb, depth, nominal, camera)
    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, bool)
        or seed < 0
    ):
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(count, (int, np.integer)) or not 0 <= count <= 8:
        raise ValueError("count must be an integer from 0 to 8")
    if (
        len(height_range_mm) != 2
        or not np.isfinite(height_range_mm).all()
        or not 0 < height_range_mm[0] <= height_range_mm[1]
    ):
        raise ValueError(
            "height_range_mm must contain positive ordered heights"
        )
    if (
        len(pixel_range) != 2
        or any(
            not isinstance(value, (int, np.integer)) or isinstance(value, bool)
            for value in pixel_range
        )
        or not 5 <= pixel_range[0] <= pixel_range[1] <= 60
    ):
        raise ValueError("pixel_range must be ordered integers within 5 to 60")
    if not isinstance(base_scan_source, str) or not base_scan_source.strip():
        raise ValueError("base_scan_source must declare the scan origin")
    surface = (
        np.isfinite(depth)
        & (depth > 0.052)
        & (depth < 10)
        & np.isfinite(nominal)
        & (nominal > 0.05)
        & (nominal < 10)
    )
    if not surface.any():
        raise ValueError("scan has no valid registered surface")
    rng = np.random.default_rng(int(seed))
    protrusion = np.zeros(depth.shape, np.float32)
    instance = np.zeros(depth.shape, np.uint16)
    defects = []
    if count:
        score, _, _ = _placement_geometry(depth, nominal, surface)
        weights = np.where(surface, score, 0).ravel().astype(np.float64)
        for identity in range(1, count + 1):
            pixels = int(round(np.exp(rng.uniform(*np.log(pixel_range)))))
            height = float(rng.uniform(*height_range_mm))
            angle = float(rng.uniform(0, np.pi))
            aspect = float(rng.uniform(0.7, 1.4))
            for _ in range(128):
                if weights.sum() <= 0:
                    raise ValueError("insufficient surface for micro-burrs")
                center = int(
                    rng.choice(weights.size, p=weights / weights.sum())
                )
                cy, cx = np.unravel_index(center, depth.shape)
                weights[center] = 0
                # 九像素半径覆盖最大面积，同时禁止跨越遮挡处的深度层。
                top, left = max(0, cy - 9), max(0, cx - 9)
                bottom, right = (
                    min(depth.shape[0], cy + 10),
                    min(depth.shape[1], cx + 10),
                )
                yy, xx = np.indices((bottom - top, right - left))
                dx, dy = xx + left - cx, yy + top - cy
                along = np.cos(angle) * dx + np.sin(angle) * dy
                across = -np.sin(angle) * dx + np.cos(angle) * dy
                distance = along**2 / aspect + across**2 * aspect
                supported = (
                    surface[top:bottom, left:right]
                    & (
                        np.abs(
                            nominal[top:bottom, left:right] - nominal[cy, cx]
                        )
                        < 0.012
                    )
                    & (instance[top:bottom, left:right] == 0)
                )
                available = np.flatnonzero(supported)
                if len(available) < pixels:
                    continue
                chosen = available[
                    np.argsort(distance.ravel()[available])[:pixels]
                ]
                if float(distance.ravel()[chosen].max()) > 81:
                    continue
                local_y, local_x = np.unravel_index(chosen, distance.shape)
                rows, columns = local_y + top, local_x + left
                radius = max(float(distance.ravel()[chosen].max()), 1.0)
                # 有根的浅凸起；边缘高度仍可观测，避免大量近零监督像素。
                profile = height * (1 - 0.4 * distance.ravel()[chosen] / radius)
                protrusion[rows, columns] = profile
                instance[rows, columns] = identity
                weights[rows * depth.shape[1] + columns] = 0
                defects.append(
                    {
                        "instance": identity,
                        "kind": "burr",
                        "center_xy": [int(cx), int(cy)],
                        "height_mm": height,
                        "pixels": pixels,
                        "angle_rad": angle,
                        "length_mm": float(
                            (columns.max() - columns.min() + 1)
                            * nominal[cy, cx]
                            * 1000
                            / camera[0, 0]
                        ),
                        "width_mm": float(
                            (rows.max() - rows.min() + 1)
                            * nominal[cy, cx]
                            * 1000
                            / camera[1, 1]
                        ),
                    }
                )
                break
            else:
                raise ValueError("could not place a localized micro-burr")
    observed = depth.copy()
    observed[surface] -= protrusion[surface] / 1000
    ideal = nominal.copy()
    ideal[surface] -= protrusion[surface] / 1000
    raised = instance > 0
    semantic = np.where(surface, 3, 0).astype(np.uint8)
    semantic[raised] = 2
    return InjectionResult(
        arrays={
            "depth_m": observed,
            "depth_nominal_m": nominal.copy(),
            "depth_ideal_m": ideal,
            "semantic": semantic,
            "instance": instance,
            "residual_mm": np.where(surface, protrusion, np.nan).astype(
                np.float32
            ),
            "surface": surface,
        },
        rgb=(
            _modulate_shading(rgb, nominal, ideal, surface, camera, rng)
            if count
            else rgb.copy()
        ),
        metadata={
            "base_scan_source": base_scan_source,
            "base_scan_group": base_scan_source,
            "injection_seed": int(seed),
            "defects": defects,
            "height_range_mm": list(height_range_mm),
            "pixel_range": list(pixel_range),
            "pixel_distribution": "log_uniform",
            "synthetic_defect_injected": bool(count),
            "real_defect_scan": False,
            "existing_scan_noise_and_registration_retained": True,
            "rgb_source": "base RGB with geometry-only scalar shading",
        },
    )


def crop_multiscale_bundle(
    item, rng, *, tile=256, crop_sizes=CROP_SIZES, focus_probability=0.85
):
    """截取原生或较大的视窗并缩放；选中小毛刺时保留原生像素面积。"""
    labels = item["labels"]
    height, width = labels.shape
    side = min(int(rng.choice(crop_sizes)), height, width)
    center = None
    if rng.random() < focus_probability:
        components = None
        if (labels == 2).any():
            count, components, stats, _ = cv2.connectedComponentsWithStats(
                (labels == 2).astype(np.uint8), connectivity=8
            )
        if components is not None and rng.random() < 0.7:
            identity = int(rng.integers(1, count))
            pixels = np.argwhere(components == identity)
            center = pixels[int(rng.integers(len(pixels)))]
        else:
            pixels = np.argwhere(labels > 0)
            if len(pixels):
                center = pixels[int(rng.integers(len(pixels)))]
        if center is not None and labels[tuple(center)] == 2:
            identity = components[tuple(center)]
            if stats[identity, cv2.CC_STAT_AREA] <= MICRO_PIXELS[1]:
                side = min(tile, height, width)
        if center is None:
            surface = (
                np.isfinite(item["reference_depth"])
                & np.isfinite(item["depth"])
                & (item["depth"] > 0.052)
                & (item["depth"] < 10)
            )
            pixels = np.argwhere(surface)
            if len(pixels):
                center = pixels[int(rng.integers(len(pixels)))]
    if center is None:
        row = int(rng.integers(height - side + 1))
        column = int(rng.integers(width - side + 1))
    else:
        jitter = rng.integers(-side // 5, side // 5 + 1, 2)
        row, column = np.clip(
            center + jitter - side // 2,
            [0, 0],
            [height - side, width - side],
        ).astype(int)
    selection = np.s_[row : row + side, column : column + side]
    feature_reference = (
        item["reference_depth_for_features"]
        if "reference_depth_for_features" in item
        else _fill_for_geometry(
            item["reference_depth"], min_valid_fraction=0.005
        )[0]
    )
    result = {
        key: cv2.resize(
            item[key][selection],
            (tile, tile),
            interpolation=cv2.INTER_LINEAR
            if key == "rgb"
            else cv2.INTER_NEAREST,
        )
        for key in ("rgb", "depth", "reference_depth", "labels")
    }
    # 与完整图像推理相同，先填充 CAD 背景；原始参考仍用于注入表面约束。
    result["reference_depth_for_features"] = cv2.resize(
        feature_reference[selection],
        (tile, tile),
        interpolation=cv2.INTER_NEAREST,
    )
    camera = item["K"].astype(np.float32, copy=True)
    scale = tile / side
    camera[0, 0] *= scale
    camera[1, 1] *= scale
    camera[0, 2] = (camera[0, 2] - column + 0.5) * scale - 0.5
    camera[1, 2] = (camera[1, 2] - row + 0.5) * scale - 0.5
    result["K"] = camera
    result["source_crop_size_px"] = side
    return result


def augment_stratified_chip(x, y, rng, *, gentle, rgb_dropout_prob=0.35):
    """微毛刺与同域正常对照限制残差扰动，大尺度数据保留 v2 增强。"""
    if not gentle:
        return scaled_training.augment_chip(
            x, y, rng, rgb_dropout_prob=rgb_dropout_prob
        )
    x, y = scaled_training.augment_chip(
        x, y, rng, rgb_dropout_prob=rgb_dropout_prob, residual_tilt_prob=0.0
    )
    if rng.random() < 0.4:
        yy = np.linspace(-1, 1, y.shape[0], dtype=np.float32)[:, None]
        xx = np.linspace(-1, 1, y.shape[1], dtype=np.float32)[None, :]
        shift_mm = (
            rng.uniform(-0.02, 0.02)
            + rng.uniform(-0.01, 0.01) * xx
            + rng.uniform(-0.01, 0.01) * yy
        )
        valid = x[10] > 0.5
        for channel in (3, 4):
            x[channel] = np.where(
                valid, np.clip(x[channel] + shift_mm / 6, -2, 4), x[channel]
            )
    return x, y


def training_sources(manifest, legacy_index):
    """只从训练实体建立四个采样域；注入视图继承原视图的分割。"""
    scaled = [row for row in manifest["samples"] if row["split"] == "train"]
    legacy = legacy_index["training"]
    groups = {
        "scaled": (
            scaled,
            [
                1.4
                if row["sample_kind"] == "normal_hard_negative"
                else 1.8
                if row["defect_kind"] == "burr"
                else 1.0
                for row in scaled
            ],
            0.60,
        ),
        "legacy": (
            legacy,
            [
                2.0 if row["case"] in {"casting_burr", "casting_mixed"} else 1.0
                for row in legacy
            ],
            0.20,
        ),
        "micro_scaled": (
            [
                row
                for row in scaled
                if row["sample_kind"] == "normal_hard_negative"
            ],
            None,
            0.05,
        ),
        "micro_legacy": (
            [row for row in legacy if row["case"] == "casting_normal"],
            None,
            0.15,
        ),
    }
    sources, weights = [], []
    for domain, (rows, relative_weights, mass) in groups.items():
        if not rows:
            raise ValueError(f"training domain {domain} has no views")
        relative = np.asarray(
            relative_weights
            if relative_weights is not None
            else np.ones(len(rows)),
            np.float64,
        )
        sources.extend((domain, row) for row in rows)
        weights.extend((relative * mass / relative.sum()).tolist())
    return sources, weights


def microburr_segmentation_loss(logits, labels, gentle):
    """按微毛刺芯片补充正例与困难正常像素，防止稀疏误报被平均掉。"""
    import torch
    from torch.nn import functional

    loss = scaled_training._weighted_segmentation_loss(logits, labels)
    log_probability = logits.float().log_softmax(dim=1)
    if bool(gentle.any()):
        background_ce = -log_probability[:, 0] * (labels == 0)
        hard_negative = (
            background_ce.flatten(1)
            .topk(max(1, labels.shape[1] * labels.shape[2] // 128), dim=1)
            .values.mean(dim=1)
        )
        loss = loss + 0.5 * torch.mean(hard_negative[gentle])
    burr = labels == 2
    pixels = burr.sum(dim=(1, 2))
    micro = gentle & (pixels > 0) & (pixels <= 3 * MICRO_PIXELS[1])
    if not bool(micro.any()):
        return loss
    positive = -(log_probability[:, 2] * burr).sum(
        dim=(1, 2)
    ) / pixels.clamp_min(1)
    ring = (
        functional.max_pool2d(burr[:, None].float(), 15, stride=1, padding=7)[
            :, 0
        ]
        > 0
    ) & (labels == 0)
    negative = -(log_probability[:, 0] * ring).sum(dim=(1, 2)) / ring.sum(
        dim=(1, 2)
    ).clamp_min(1)
    return (
        loss
        + 0.2 * torch.mean(positive[micro])
        + 0.2 * torch.mean(negative[micro])
    )


def select_validation(scaled_sweep, legacy_sweep, micro_sweep):
    """用多 CAD、历史验证和微毛刺验证共同选择模型及阈值。"""
    candidates = []
    for threshold, scaled in scaled_sweep.items():
        legacy = legacy_sweep[threshold]
        micro = micro_sweep[threshold]
        score = (
            0.60 * scaled["macro_class_f1"]
            + 0.25 * legacy["macro_class_f1"]
            + 0.15 * (micro["per_kind"]["burr"]["f1"] or 0)
            - min(scaled["normal_false_positive_pixels"] / 25000, 0.15)
            - min(legacy["normal_false_positive_pixels"] / 2000, 0.10)
        )
        candidates.append((score, float(threshold)))
    score, threshold = max(candidates)
    key = str(threshold)
    return {
        "score": float(score),
        "threshold": threshold,
        "scaled": scaled_sweep[key],
        "legacy": legacy_sweep[key],
        "micro": micro_sweep[key],
    }


def _load_source(dataset_root, domain, row):
    if domain.endswith("scaled"):
        item = scaled_training.load_scaled_bundle(dataset_root, row)
    else:
        item = {
            **defect_training.load_public(row),
            "labels": defect_training.load_labels(row),
        }
    return {
        **item,
        "reference_depth_for_features": _fill_for_geometry(
            item["reference_depth"], min_valid_fraction=0.005
        )[0],
    }


def _injected_item(item, seed, source, count):
    injected = inject_microburrs(
        item["rgb"],
        item["depth"],
        item["reference_depth"],
        item["K"],
        seed=seed,
        count=count,
        base_scan_source=source,
    )
    return {
        "rgb": injected.rgb,
        "depth": injected.arrays["depth_m"],
        "reference_depth": injected.arrays["depth_nominal_m"],
        "reference_depth_for_features": item["reference_depth_for_features"],
        "K": item["K"],
        "labels": np.where(injected.arrays["semantic"] == 2, 2, 0).astype(
            np.uint8
        ),
    }


def _micro_validation_items(dataset_root, scaled_rows, legacy_rows, seed):
    rng = np.random.default_rng(seed)
    sources = [
        ("micro_scaled", row)
        for row in scaled_rows
        if row["sample_kind"] == "normal_hard_negative"
    ][::3] + [
        ("micro_legacy", row)
        for row in legacy_rows
        if row["case"] == "casting_normal"
    ]
    items = []
    for number, (domain, row) in enumerate(sources):
        item = crop_multiscale_bundle(
            _load_source(dataset_root, domain, row),
            rng,
            crop_sizes=(256,),
            focus_probability=1.0,
        )
        source = row.get("sample_id", row.get("public"))
        for control in (True, False):
            items.append(
                _injected_item(
                    item,
                    seed + number,
                    source,
                    count=0 if control else 2,
                )
            )
    return items


def _evaluate_micro_items(detector, items, thresholds):
    matrices = {
        str(threshold): np.zeros((3, 3), np.int64) for threshold in thresholds
    }
    normal_fp = dict.fromkeys(matrices, 0)
    for item in items:
        probabilities = detector.probabilities(
            item["rgb"],
            item["depth"],
            item["reference_depth_for_features"],
            item["K"],
        )
        for threshold in thresholds:
            key = str(threshold)
            confusion = defect_training.confusion_counts(
                item["labels"], probabilities, threshold
            )
            matrices[key] += confusion
            if not item["labels"].any():
                normal_fp[key] += int(confusion[0, 1:].sum())
    return {
        key: {
            **defect_training.score_confusion(matrix),
            "view_count": len(items),
            "normal_false_positive_pixels": normal_fp[key],
            "confusion": matrix.tolist(),
        }
        for key, matrix in matrices.items()
    }


def train_microburr_detector(
    dataset_root=DEFAULT_DATASET,
    output_dir=DEFAULT_TRAINING,
    *,
    initial_checkpoint=DEFAULT_INITIAL_CHECKPOINT,
    width=24,
    steps=2400,
    batch_size=24,
    workers=8,
    lr=3e-4,
    seed=2026112421,
):
    """从 v2 微调；训练域配比、正常对照及 v2 蒸馏共同约束遗忘。"""
    import torch
    from torch.nn import functional
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

    from .defect_network import DefectUNet

    if not torch.cuda.is_available():
        raise RuntimeError("v2.1 training requires the authorized CUDA device")
    if steps < 1 or batch_size < 1 or workers < 0 or lr <= 0:
        raise ValueError(
            "steps, batch_size and lr must be positive; workers nonnegative"
        )
    dataset_root = Path(dataset_root).resolve()
    output = Path(output_dir).resolve()
    manifest = json.loads((dataset_root / "manifest.json").read_text())
    split_plan = json.loads(scaled_training.DEFAULT_V1_SPLIT.read_text())
    legacy_index, legacy_provenance = defect_training.data_index(
        scaled_training.DEFAULT_V1_BATCHES, split_plan
    )
    sources, weights = training_sources(manifest, legacy_index)
    val_rows = [row for row in manifest["samples"] if row["split"] == "val"]
    rng = np.random.default_rng(seed + 77)
    selected_indices = sorted(
        rng.choice(
            len(val_rows), min(180, len(val_rows)), replace=False
        ).tolist()
    )
    selected_val = [val_rows[index] for index in selected_indices]
    micro_val = _micro_validation_items(
        dataset_root, val_rows, legacy_index["validation"], seed + 121
    )
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    teacher_detector = LearnedDetector(initial_checkpoint, device="cuda")
    teacher = teacher_detector.model
    if teacher.config["width"] != width:
        raise ValueError("initial checkpoint width must match the v2.1 model")
    teacher.requires_grad_(False)
    model = DefectUNet(channels=len(FEATURE_NAMES), width=width).cuda()
    model.load_state_dict(teacher.state_dict())
    output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "model_version": "DefectUNet_v2.1_microburr",
        "initial_checkpoint": str(teacher_detector.path),
        "initial_checkpoint_sha256": teacher_detector.sha256,
        "dataset_root": str(dataset_root),
        "width": width,
        "steps": steps,
        "batch_size": batch_size,
        "workers": workers,
        "lr": lr,
        "seed": seed,
        "feature_version": FEATURE_VERSION,
        "source_counts": dict(Counter(domain for domain, _ in sources)),
        "source_sampling_mass": {
            domain: float(
                sum(
                    weight
                    for (kind, _), weight in zip(sources, weights)
                    if kind == domain
                )
            )
            for domain in sorted({domain for domain, _ in sources})
        },
        "normal_control_probability": 0.25,
        "micro_height_mm": list(MICRO_HEIGHT_MM),
        "micro_pixels": list(MICRO_PIXELS),
        "micro_pixel_distribution": "log_uniform",
        "micro_instance_count": [1, 2],
        "crop_sizes_px": list(CROP_SIZES),
        "micro_bias_mm": 0.02,
        "micro_tilt_mm_per_axis": 0.01,
        "v2_distillation_weight": 1.0,
        "micro_positive_loss_weight": 0.2,
        "hard_normal_loss_weight": 0.5,
        "hard_normal_pixel_fraction": 1 / 128,
        "validation_thresholds": list(THRESHOLDS),
        "training_seeds": split_plan["training_seeds"],
        "validation_seeds": split_plan["validation_seeds"],
        "test_seeds": split_plan["test_seeds"],
        "legacy_provenance": legacy_provenance,
        "test_used_for_selection": False,
        "real_scans_used": False,
        "robot_motion_executed": False,
    }
    scaled_training.save_json(output / "protocol.json", protocol)

    class MixedChipDataset(Dataset):
        def __init__(self):
            self.rng = None
            self.cache = OrderedDict()

        def __len__(self):
            return len(sources)

        def __getitem__(self, index):
            if self.rng is None:
                worker_info = torch.utils.data.get_worker_info()
                self.rng = np.random.default_rng(
                    seed if worker_info is None else worker_info.seed % (2**32)
                )
            domain, row = sources[index]
            key = row.get("sample_id", row.get("public"))
            if key not in self.cache:
                self.cache[key] = _load_source(dataset_root, domain, row)
                if len(self.cache) > 4:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(key)
            item = crop_multiscale_bundle(
                self.cache[key],
                self.rng,
                crop_sizes=(256,) if domain.startswith("micro") else CROP_SIZES,
                focus_probability=1.0 if domain.startswith("micro") else 0.85,
            )
            if domain.startswith("micro"):
                item = _injected_item(
                    item,
                    int(self.rng.integers(2**31)),
                    key,
                    count=0
                    if self.rng.random() < 0.25
                    else int(self.rng.integers(1, 3)),
                )
            x = sensor_features(
                item["rgb"],
                item["depth"],
                item["reference_depth_for_features"],
                item["K"],
            )
            gentle = domain != "scaled"
            x, y = augment_stratified_chip(
                x, item["labels"], self.rng, gentle=gentle
            )
            return (
                torch.from_numpy(x),
                torch.from_numpy(y),
                gentle,
                domain == "scaled",
            )

    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=steps * batch_size,
        replacement=True,
        generator=generator,
    )
    loader = DataLoader(
        MixedChipDataset(),
        batch_size=batch_size,
        sampler=sampler,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        drop_last=True,
        generator=generator,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=lr * 0.05
    )
    scaler = torch.amp.GradScaler("cuda")
    history = []
    best_score = -float("inf")
    best_step, best_threshold = 0, 0.65
    started = time.perf_counter()
    losses = []
    optimizer_updates = 0

    def package(step, threshold):
        return {
            "state_dict": {
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            },
            "model_config": model.config,
            "parameter_count": sum(
                parameter.numel() for parameter in model.parameters()
            ),
            "feature_version": FEATURE_VERSION,
            "feature_names": list(FEATURE_NAMES),
            "probability_threshold": float(threshold),
            "training_step": step,
            "training_protocol": protocol,
            "test_used_for_selection": False,
            "real_scans_used": False,
        }

    model.train()
    for step, (x, y, gentle, coarse) in enumerate(loader, 1):
        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        gentle, coarse = gentle.cuda(), coarse.cuda()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            logits = model(x)
            loss = microburr_segmentation_loss(logits, y, gentle)
            if bool(coarse.any()):
                with torch.no_grad():
                    teacher_probability = (
                        teacher(x[coarse]).float().softmax(dim=1)
                    )
                distillation = (
                    functional.kl_div(
                        logits[coarse].float().log_softmax(dim=1),
                        teacher_probability,
                        reduction="none",
                    )
                    .sum(dim=1)
                    .mean()
                )
                loss = loss + distillation
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"nonfinite training loss at step {step}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= previous_scale:
            scheduler.step()
            optimizer_updates += 1
        losses.append(float(loss.detach()))
        if step % 100 == 0:
            print(
                json.dumps(
                    {
                        "step": step,
                        "steps": steps,
                        "loss": round(float(np.mean(losses)), 5),
                        "elapsed_s": round(time.perf_counter() - started, 1),
                    }
                ),
                flush=True,
            )
            losses.clear()
        if step % 600 == 0 or step == steps:
            candidate_path = output / f"candidate_step_{step}.pt"
            torch.save(package(step, 0.65), candidate_path)
            detector = LearnedDetector(candidate_path, device="cuda")
            scaled_sweep = scaled_training.evaluate_scaled_rows(
                detector, dataset_root, selected_val, THRESHOLDS
            )
            legacy_sweep = defect_training.validation_sweep(
                detector, legacy_index["validation"], THRESHOLDS
            )
            micro_sweep = _evaluate_micro_items(detector, micro_val, THRESHOLDS)
            scaled_training.save_json(
                output / f"validation_step_{step}.json",
                {
                    "scaled": scaled_sweep,
                    "legacy": legacy_sweep,
                    "micro": micro_sweep,
                },
            )
            selected = select_validation(
                scaled_sweep, legacy_sweep, micro_sweep
            )
            record = {"step": step, **selected}
            history.append(record)
            scaled_training.save_json(output / "history.json", history)
            print(
                json.dumps(
                    {
                        "validation_step": step,
                        "threshold": selected["threshold"],
                        "score": selected["score"],
                        "scaled_macro_f1": selected["scaled"]["macro_class_f1"],
                        "scaled_normal_fp": selected["scaled"][
                            "normal_false_positive_pixels"
                        ],
                        "legacy_macro_f1": selected["legacy"]["macro_class_f1"],
                        "legacy_burr_recall": selected["legacy"]["per_kind"][
                            "burr"
                        ]["recall"],
                        "micro_burr_f1": selected["micro"]["per_kind"]["burr"][
                            "f1"
                        ],
                    }
                ),
                flush=True,
            )
            if selected["score"] > best_score:
                best_score = selected["score"]
                best_step, best_threshold = step, selected["threshold"]
                torch.save(package(step, best_threshold), output / "model.pt")
                scaled_training.save_json(
                    output / "selected_validation.json", record
                )
            del detector
            model.train()
    receipt = {
        **protocol,
        "trained": True,
        "device": "cuda",
        "device_name": torch.cuda.get_device_name(0),
        "parameter_count": sum(
            parameter.numel() for parameter in model.parameters()
        ),
        "chip_presentations": steps * batch_size,
        "optimizer_updates": optimizer_updates,
        "amp_skipped_updates": steps - optimizer_updates,
        "selected_step": best_step,
        "selected_threshold": best_threshold,
        "best_validation_score": best_score,
        "seconds": round(time.perf_counter() - started, 2),
        "checkpoint": str(output / "model.pt"),
        "validation_scaled_views": len(selected_val),
        "validation_legacy_views": len(legacy_index["validation"]),
        "validation_micro_and_control_views": len(micro_val),
    }
    scaled_training.save_json(output / "training_receipt.json", receipt)
    return receipt


def benchmark_v2_1(
    dataset_root=DEFAULT_DATASET,
    checkpoint=DEFAULT_TRAINING / "model.pt",
    output_dir=DEFAULT_BENCHMARK,
    *,
    v1_checkpoint=scaled_training.DEFAULT_V1_CHECKPOINT,
    v2_checkpoint=DEFAULT_INITIAL_CHECKPOINT,
):
    """在全部未见 021 与冻结历史 097 上重新运行三模型同口径推理。"""
    import torch

    dataset_root = Path(dataset_root).resolve()
    output = Path(output_dir).resolve()
    if (output / "benchmark_v2_1.json").exists():
        raise FileExistsError(output / "benchmark_v2_1.json")
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((dataset_root / "manifest.json").read_text())
    rows = [row for row in manifest["samples"] if row["split"] == "test"]
    if len(rows) != 600 or {row["workpiece_id"] for row in rows} != {"021"}:
        raise ValueError("benchmark requires all 600 held-out 021 views")
    report = {
        "dataset_root": str(dataset_root),
        "unseen_real_cad_021_views": len(rows),
        "unseen_021_normal_hard_negatives": sum(
            row["sample_kind"] == "normal_hard_negative" for row in rows
        ),
        "test_used_for_selection": False,
        "real_scans_used": False,
        "robot_motion_executed": False,
        "metric_scope": "full-view raw segmentation before machining gates",
        "models": {},
    }
    for name, path in (
        ("v1_frozen_single_cad", v1_checkpoint),
        ("v2_scaled_multicad", v2_checkpoint),
        ("v2_1_microburr", checkpoint),
    ):
        started = time.perf_counter()
        detector = LearnedDetector(
            path, device="cuda" if torch.cuda.is_available() else "cpu"
        )
        unseen = scaled_training.evaluate_scaled_rows(
            detector, dataset_root, rows, [detector.threshold]
        )[str(detector.threshold)]
        historical = scaled_training.evaluate_legacy_test(detector)
        if historical["view_count"] != 84 or historical["seeds"] != [
            9601,
            9602,
        ]:
            raise ValueError(
                "benchmark requires the frozen 84-view historical 097 test"
            )
        report["models"][name] = {
            "metadata": detector.metadata(),
            "eval_seconds": round(time.perf_counter() - started, 2),
            "unseen_real_cad_021": unseen,
            "frozen_historical_097_test": historical,
        }
        scaled_training.save_json(
            output / f"{name}.json", report["models"][name]
        )
        print(
            json.dumps(
                {
                    "evaluated": name,
                    "021_macro_f1": unseen["macro_class_f1"],
                    "021_normal_fp": unseen["normal_false_positive_pixels"],
                    "097_burr_recall": historical["metrics"]["per_kind"][
                        "burr"
                    ]["recall"],
                    "097_normal_fp": historical["metrics"][
                        "normal_false_positive_pixels"
                    ],
                }
            ),
            flush=True,
        )
        del detector
    scaled_training.save_json(output / "benchmark_v2_1.json", report)
    write_summary(report, output)
    return report


def write_summary(report, output_dir):
    """保存同口径指标、训练约束与证据适用范围。"""
    output = Path(output_dir)
    names = ("v1_frozen_single_cad", "v2_scaled_multicad", "v2_1_microburr")
    models = [report["models"][name] for name in names]
    _write_comparison_figure(
        models, report["unseen_021_normal_hard_negatives"], output
    )
    lines = [
        "# DefectUNet v2.1 微毛刺离线评测",
        "",
        "三模型对全部未见 CAD 021 和冻结历史 097 进行配对推理；"
        "阈值来自各模型的验证集。指标为完整图像原始分割输出。",
        "",
        f"![冻结模型配对比较]({(output / 'comparison.png').resolve()})",
        "",
    ]
    for title, key in (
        ("未见 CAD 021", "unseen_real_cad_021"),
        ("冻结历史 097", "frozen_historical_097_test"),
    ):
        metrics = [
            model[key]["metrics"] if key.endswith("test") else model[key]
            for model in models
        ]
        lines.extend(
            [
                f"## {title}",
                "",
                "| 指标 | v1 | v2 | v2.1 |",
                "| --- | --- | --- | --- |",
            ]
        )
        for label, values in (
            ("Macro F1", [item["macro_class_f1"] for item in metrics]),
            ("Foreground F1", [item["foreground"]["f1"] for item in metrics]),
            (
                "Foreground precision",
                [item["foreground"]["precision"] for item in metrics],
            ),
            (
                "Foreground recall",
                [item["foreground"]["recall"] for item in metrics],
            ),
            ("Seam F1", [item["per_kind"]["seam"]["f1"] for item in metrics]),
            (
                "Seam precision",
                [item["per_kind"]["seam"]["precision"] for item in metrics],
            ),
            (
                "Seam recall",
                [item["per_kind"]["seam"]["recall"] for item in metrics],
            ),
            ("Burr F1", [item["per_kind"]["burr"]["f1"] for item in metrics]),
            (
                "Burr precision",
                [item["per_kind"]["burr"]["precision"] for item in metrics],
            ),
            (
                "Burr recall",
                [item["per_kind"]["burr"]["recall"] for item in metrics],
            ),
        ):
            lines.append(
                f"| {label} | "
                + " | ".join(
                    "n/a" if value is None else f"{value:.4f}"
                    for value in values
                )
                + " |"
            )
        for label, values in (
            (
                "Burr TP / FP / FN",
                [
                    " / ".join(
                        str(item["per_kind"]["burr"][field])
                        for field in ("tp", "fp", "fn")
                    )
                    for item in metrics
                ],
            ),
            (
                "正常件 FP pixels",
                [item["normal_false_positive_pixels"] for item in metrics],
            ),
        ):
            lines.append(f"| {label} | " + " | ".join(map(str, values)) + " |")
        lines.append("")
    lines.extend(
        [
            "## 训练",
            "",
            "从冻结 v2 初始化同一 DefectUNet，混合多 CAD、历史训练视图与"
            "同源正常视图的微毛刺注入。多尺度视窗保留小毛刺原生像素面积，"
            "微毛刺芯片使用轻残差增强与局部正负监督，多 CAD 芯片同时接受"
            "冻结 v2 蒸馏。模型和全局阈值由多 CAD 验证、历史验证及正常"
            "验证视图的微毛刺/正常对照共同选择。",
            "",
            "| 项目 | v2.1 |",
            "| --- | --- |",
            "| 网络 width / batch / workers | 24 / 24 / 8 |",
            "| 注入峰值高度，mm | 0.15–0.60 |",
            "| 每个注入毛刺面积，px | 5–60 |",
            "| 训练视窗边长，px | 256 / 384 / 512 |",
            "| 轻增强偏置 / 每轴倾斜，mm | ±0.02 / ±0.01 |",
            "| 同源正常对照采样概率 | 0.25 |",
            "| 注入面积分布 | 对数均匀，偏向小面积 |",
            "| 021 测试视图 | 600 |",
            "| 历史 097 测试视图 / 实体种子 | 84 / 9601、9602 |",
            "| 测试参与模型或阈值选择 | False |",
            "",
        ]
    )
    validation_path = (
        Path(models[2]["metadata"]["checkpoint"]).parent
        / "selected_validation.json"
    )
    validation = (
        json.loads(validation_path.read_text())
        if validation_path.is_file()
        else None
    )
    if validation is not None:
        lines.extend(
            [
                "## 训练验证",
                "",
                "| 项目 | 选中检查点 |",
                "| --- | --- |",
                f"| 步数 / 全局阈值 | {validation['step']} / {validation['threshold']} |",
                f"| 多 CAD macro F1 | {validation['scaled']['macro_class_f1']:.4f} |",
                f"| 历史 097 macro F1 | {validation['legacy']['macro_class_f1']:.4f} |",
                f"| 微毛刺注入与正常对照视图 | {validation['micro']['view_count']} |",
                f"| 注入毛刺 precision | {validation['micro']['per_kind']['burr']['precision']:.4f} |",
                f"| 注入毛刺 recall | {validation['micro']['per_kind']['burr']['recall']:.4f} |",
                f"| 注入毛刺 F1 | {validation['micro']['per_kind']['burr']['f1']:.4f} |",
                f"| 注入毛刺 TP / FP / FN | {validation['micro']['per_kind']['burr']['tp']} / {validation['micro']['per_kind']['burr']['fp']} / {validation['micro']['per_kind']['burr']['fn']} |",
                "",
            ]
        )
    lines.extend(["## Known Issues", ""])
    scaled_v2, scaled_v21 = [
        model["unseen_real_cad_021"] for model in models[1:]
    ]
    legacy_v21 = models[2]["frozen_historical_097_test"]["metrics"]
    issues = []
    if scaled_v21["macro_class_f1"] < scaled_v2["macro_class_f1"]:
        issues.append("未见 021 宏 F1 低于 v2，具体差异见同口径指标表。")
    if (
        scaled_v21["normal_false_positive_pixels"]
        > scaled_v2["normal_false_positive_pixels"]
    ):
        issues.append("未见 021 正常件像素误报高于 v2，具体差异见指标表。")
    lower_metrics = [
        label
        for label, current, baseline in (
            (
                "foreground F1",
                scaled_v21["foreground"]["f1"],
                scaled_v2["foreground"]["f1"],
            ),
            (
                "seam recall",
                scaled_v21["per_kind"]["seam"]["recall"],
                scaled_v2["per_kind"]["seam"]["recall"],
            ),
            (
                "burr recall",
                scaled_v21["per_kind"]["burr"]["recall"],
                scaled_v2["per_kind"]["burr"]["recall"],
            ),
        )
        if current < baseline
    ]
    if lower_metrics:
        issues.append(
            "未见 021 的 "
            + "、".join(lower_metrics)
            + " 低于 v2，具体指标见测试表。"
        )
    if (legacy_v21["per_kind"]["burr"]["recall"] or 0) == 0:
        issues.append("历史 097 微毛刺零召回回归仍存在。")
    legacy_v1 = models[0]["frozen_historical_097_test"]["metrics"]
    legacy_v2 = models[1]["frozen_historical_097_test"]["metrics"]
    if (
        legacy_v21["per_kind"]["seam"]["f1"]
        < legacy_v2["per_kind"]["seam"]["f1"]
    ):
        issues.append("历史 097 飞边 F1 低于 v2，具体指标见历史测试表。")
    elif (
        legacy_v21["per_kind"]["seam"]["f1"]
        < legacy_v1["per_kind"]["seam"]["f1"]
    ):
        issues.append("历史 097 飞边 F1 仍低于冻结 v1，具体指标见历史测试表。")
    if (
        legacy_v21["normal_false_positive_pixels"]
        > legacy_v2["normal_false_positive_pixels"]
    ):
        issues.append("历史 097 正常件像素误报高于 v2，具体差异见历史测试表。")
    if validation is not None:
        micro = validation["micro"]["per_kind"]["burr"]
        if micro["fn"] > micro["tp"]:
            issues.append(
                "微毛刺注入验证仍漏检多数标注像素，指标见训练验证表。"
            )
    lines.extend(
        f"- {issue}"
        for issue in (
            issues
            or ["本次配对测试未观察到上述两项 v2 优势的下降或微毛刺零召回。"]
        )
    )
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- 021 来源为企业 CAD，RGB-D、缺陷、噪声与历史 097 观测仍为"
            "合成数据；微毛刺高度按轴向深度注入，未用实物计量标定。",
            "- 最终模型仅使用单一随机种子，未估计种子方差；多视图和像素不是独立实体试验。",
            "- 正常件 FP 为运动门控前的像素误报，不等于误加工次数；"
            "训练与评测没有执行机器人运动，也没有证明磨后观测放行或企业实测通过。",
            "",
            "## 可复现产物",
            "",
            f"- [完整评测]({(output / 'benchmark_v2_1.json').resolve()})",
            f"- [v2.1 检查点]({models[2]['metadata']['checkpoint']})",
            f"- [训练收据]({(Path(models[2]['metadata']['checkpoint']).parent / 'training_receipt.json').resolve()})",
            "",
        ]
    )
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def _write_comparison_figure(models, normal_views, output):
    """使用标准绘图库导出可独立分享的配对评测图。"""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot

    figure, axes = pyplot.subplots(1, 3, figsize=(12, 3.6), dpi=160)
    colors = ("#98a1aa", "#317ac0", "#d16635")
    values = (
        [model["unseen_real_cad_021"]["macro_class_f1"] for model in models],
        [
            model["frozen_historical_097_test"]["metrics"]["per_kind"]["burr"][
                "recall"
            ]
            for model in models
        ],
        [
            model["unseen_real_cad_021"]["normal_false_positive_pixels"]
            / normal_views
            for model in models
        ],
    )
    for index, (axis, data, title) in enumerate(
        zip(
            axes,
            values,
            ("021 Macro F1", "097 Burr recall", "021 Normal false positives"),
            strict=True,
        )
    ):
        axis.bar(("v1", "v2", "v2.1"), data, color=colors, width=0.55)
        axis.set_title(title, fontsize=12, pad=16)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.18)
        if index < 2:
            axis.set_ylim(0, 1.05)
            axis.set_ylabel("Score")
        else:
            axis.set_yscale("symlog", linthresh=1)
            axis.set_ylabel("FP pixels / normal view")
            axis.set_ylim(0, max(data) * 2)
        for position, value in enumerate(data):
            axis.annotate(
                f"{value:.4f}" if index < 2 else f"{value:,.2f}",
                (position, value),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
    figure.tight_layout()
    figure.savefig(output / "comparison.png", bbox_inches="tight")
    pyplot.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("train", "benchmark", "all"), default="all"
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_TRAINING)
    parser.add_argument(
        "--benchmark-output", type=Path, default=DEFAULT_BENCHMARK
    )
    parser.add_argument(
        "--initial-checkpoint", type=Path, default=DEFAULT_INITIAL_CHECKPOINT
    )
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=2026112421)
    args = parser.parse_args(argv)
    if args.stage in {"train", "all"}:
        receipt = train_microburr_detector(
            args.dataset,
            args.output,
            initial_checkpoint=args.initial_checkpoint,
            width=args.width,
            steps=args.steps,
            batch_size=args.batch_size,
            workers=args.workers,
            lr=args.lr,
            seed=args.seed,
        )
        print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)
    if args.stage in {"benchmark", "all"}:
        benchmark_v2_1(
            args.dataset,
            args.output / "model.pt",
            args.benchmark_output,
            v2_checkpoint=args.initial_checkpoint,
        )


if __name__ == "__main__":
    main()
