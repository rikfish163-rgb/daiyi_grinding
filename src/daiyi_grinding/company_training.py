"""Fresh supervised training and independent company-family offline benchmark.

Run as ``python -m daiyi_grinding.company_training train`` or ``benchmark``.
No registered model, frozen checkpoint or default configuration is modified.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from . import project
from .company_evaluation import (
    ResidualBaseline,
    audit_family_split,
    audit_input_observations,
    evaluate_rows,
    load_split_rows,
    save_evaluation,
)
from .learned_defects import (
    FEATURE_NAMES,
    FEATURE_VERSION,
    LearnedDetector,
    file_sha256,
    sensor_features,
)
from .scaled_training import (
    _sample_crop,
    _weighted_segmentation_loss,
    augment_chip,
    load_scaled_bundle,
)

DEFAULT_ROOT = (
    project.ROOT / "runs/enterprise_offline_20261123/company_expansion_20261202"
)
DEFAULT_DATASET = DEFAULT_ROOT / "scale"
DEFAULT_OUTPUT = DEFAULT_ROOT / "learning"
HISTORICAL_ROOT = (
    project.ROOT / "runs/enterprise_offline_20261123/dataset_scale_20261124"
)
THRESHOLDS = (0.45, 0.60, 0.75, 0.90)


def learning_source_hashes():
    """Fingerprint the uncommitted training, input, inference and score code."""
    source = Path(__file__).parent
    return {
        name: file_sha256(source / name)
        for name in (
            "company_training.py",
            "company_evaluation.py",
            "scaled_training.py",
            "learned_defects.py",
            "defect_training.py",
            "defect_network.py",
            "thin_reference.py",
        )
    }


def completed_source_receipt(dataset_root, splits, *, strict_company=True):
    """Require a complete, audited company snapshot before any fitting/scoring."""
    if not strict_company:
        return {"required": False, "scope": "explicit historical smoke"}
    root = Path(dataset_root)
    manifest = json.loads((root / "manifest.json").read_text())
    if (
        manifest.get("schema") != "daiyi-company-paired-dataset-v1"
        or manifest.get("complete") is not True
    ):
        raise ValueError(
            "Company training requires a completed production manifest or fixed complete snapshot"
        )
    count = sum(len(rows) for rows in splits.values())
    if manifest["total_samples"] != count:
        raise ValueError("JSONL indices differ from the completed manifest")
    audit_path = root / "audit.json"
    if not audit_path.is_file():
        raise ValueError("Completed company snapshot requires a dataset audit")
    audit = json.loads(audit_path.read_text())
    if (
        audit.get("passed") is not True
        or audit.get("record_files_checked") != count
    ):
        raise ValueError("Dataset audit does not cover this complete snapshot")
    manifest_sha = file_sha256(root / "manifest.json")
    if audit.get("manifest_sha256") != manifest_sha:
        raise ValueError("Dataset audit is not bound to this manifest")
    plan_sha = file_sha256(root / "plan.json")
    if audit.get("plan_sha256") != plan_sha:
        raise ValueError("Dataset audit is not bound to this plan")
    return {
        "required": True,
        "complete": True,
        "samples": count,
        "manifest_sha256": manifest_sha,
        "plan_sha256": plan_sha,
        "audit_sha256": file_sha256(audit_path),
        "audit_mode": audit["mode"],
        "source_audit": audit,
    }


def selected_training_receipt(checkpoint):
    """Refuse interrupted or unselected weights as a completed formal model."""
    checkpoint = Path(checkpoint).resolve()
    path = checkpoint.parent / "training_receipt.json"
    if not path.is_file():
        raise ValueError(
            "Formal evaluation requires a completed training receipt"
        )
    receipt = json.loads(path.read_text())
    if receipt.get("trained") is not True or receipt.get(
        "checkpoint_sha256"
    ) != file_sha256(checkpoint):
        raise ValueError(
            "Checkpoint is not the completed validation-selected model"
        )
    return receipt


def train_company_detector(
    dataset_root,
    output_dir,
    *,
    epochs=3,
    batch_size=12,
    width=16,
    tile_size=256,
    lr=0.001,
    workers=2,
    seed=20261202,
    device="cpu",
    strict_company=True,
    input_audit=None,
):
    """Train from scratch with complete per-epoch source coverage and val only."""
    import torch
    from torch.utils.data import DataLoader, Dataset

    from .defect_network import DefectUNet

    if (
        epochs < 1
        or batch_size < 1
        or width < 4
        or width % 4
        or tile_size < 32
        or tile_size % 8
        or workers < 0
    ):
        raise ValueError(
            "Invalid epochs, batch, network width, tile or workers"
        )
    dataset_root = Path(dataset_root).resolve()
    splits, provenance = load_split_rows(dataset_root)
    completed_source = completed_source_receipt(
        dataset_root, splits, strict_company=strict_company
    )
    audit = audit_family_split(
        dataset_root, splits, strict_company=strict_company
    )
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    save_evaluation(output / "split_audit.json", {**audit, **provenance})
    # Pin exactly the completed input rows before starting a worker. Later case
    # shards cannot silently change this training run's sample population.
    save_evaluation(output / "input_rows.json", splits)
    input_audit_path = (
        Path(input_audit).resolve()
        if input_audit
        else output / "input_observation_audit.json"
    )
    if input_audit:
        input_status = json.loads(input_audit_path.read_text())
        if (
            input_status.get("rows_sha256") != provenance["rows_sha256"]
            or input_status.get("reference_gate_fraction") != 0.005
        ):
            raise ValueError(
                "Input eligibility audit does not match this dataset/gate"
            )
    else:
        input_status = audit_input_observations(
            dataset_root,
            splits,
            provenance,
            input_audit_path,
            workers=max(1, workers),
        )
    all_sample_ids = {r["sample_id"] for rows in splits.values() for r in rows}
    if (
        len(input_status["records"]) != len(all_sample_ids)
        or {r["sample_id"] for r in input_status["records"]} != all_sample_ids
    ):
        raise ValueError(
            "Input eligibility audit does not cover every planned view"
        )
    eligible_ids = {
        r["sample_id"] for r in input_status["records"] if r["eligible"]
    }
    train_rows = [r for r in splits["train"] if r["sample_id"] in eligible_ids]
    if not train_rows:
        raise ValueError(
            "No training views satisfy the unchanged reference gate"
        )
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_float32_matmul_precision("high")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("Requested CUDA device is unavailable")
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False

    class TrainingViews(Dataset):
        epoch = 0

        def __len__(self):
            return len(train_rows)

        def __getitem__(self, index):
            row = train_rows[index]
            item = load_scaled_bundle(dataset_root, row)
            features = sensor_features(
                item["rgb"], item["depth"], item["reference_depth"], item["K"]
            )
            rng = np.random.default_rng(
                np.random.SeedSequence([seed, self.epoch, index])
            )
            chip, labels = _sample_crop(
                features, item["labels"], rng, tile=tile_size
            )
            chip, labels = augment_chip(chip, labels, rng)
            return torch.from_numpy(chip), torch.from_numpy(labels), index

    training = TrainingViews()
    model = DefectUNet(channels=11, width=width).to(device)
    initial = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }
    parameter_count = sum(p.numel() for p in model.parameters())
    steps = epochs * math.ceil(len(training) / batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=lr * 0.05
    )
    use_amp = device.startswith("cuda")
    seen = set()
    step = 0
    history = []
    best_score = -1.0
    best_epoch = None
    selected_threshold = None
    started = time.perf_counter()
    request = {
        "schema": "daiyi-company-training-v1",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "initialization": "random; no historical weights or distillation",
        "dataset_root": str(dataset_root),
        "source_index": provenance,
        "input_audit": {
            "path": str(input_audit_path),
            "sha256": file_sha256(input_audit_path),
            "summary": input_status["summary"],
            "target_arrays_read_for_eligibility": False,
        },
        "planned_training_views": len(splits["train"]),
        "eligible_training_views": len(train_rows),
        "excluded_training_views": len(splits["train"]) - len(train_rows),
        "completed_source": completed_source,
        "source_hashes": learning_source_hashes(),
        "device": device,
        "width": width,
        "parameter_count": parameter_count,
        "epochs": epochs,
        "batch_size": batch_size,
        "tile_size": tile_size,
        "learning_rate": lr,
        "workers": workers,
        "seed": seed,
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "opencv_version": str(cv2.__version__),
        "torch_threads": torch.get_num_threads(),
        "opencv_threads": cv2.getNumThreads(),
        "thread_environment": {
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
            )
        },
        "cuda_version": str(torch.version.cuda),
        "feature_version": FEATURE_VERSION,
        "validation_thresholds": list(THRESHOLDS),
        "selection": "highest full-validation mean seam/burr pixel F1; ties choose lower threshold then earlier epoch",
        "test_used_for_selection": False,
        "real_scans_used": False,
    }
    save_evaluation(output / "training_request.json", request)

    def package(threshold, epoch):
        return {
            "state_dict": {
                name: value.detach().cpu()
                for name, value in model.state_dict().items()
            },
            "model_config": model.config,
            "parameter_count": parameter_count,
            "feature_version": FEATURE_VERSION,
            "feature_names": list(FEATURE_NAMES),
            "probability_threshold": float(threshold),
            "training_step": step,
            "training_epoch": epoch,
            "initialization": request["initialization"],
            "dataset_rows_sha256": provenance["rows_sha256"],
            "test_used_for_selection": False,
            "real_scans_used": False,
        }

    def save_checkpoint(value, path):
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    def save_recovery(epoch, batches, loss_sum, views, *, epoch_complete):
        state = {
            "schema": "daiyi-company-training-recovery-v1",
            "request": request,
            "model_package": package(0.60, epoch + 1),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all()
            if use_amp
            else [],
            "epoch_index": epoch,
            "completed_batches_in_epoch": batches,
            "epoch_complete": epoch_complete,
            "optimizer_steps": step,
            "epoch_loss_sum": loss_sum,
            "epoch_views": views,
            "seen_indices": sorted(seen),
            "validation_history": history,
            "best_validation_score": best_score,
            "best_epoch": best_epoch,
            "selected_threshold": selected_threshold,
            "active_seconds": time.perf_counter() - started,
            "best_model_package": torch.load(
                output / "model.pt", map_location="cpu", weights_only=True
            )
            if (output / "model.pt").is_file()
            else None,
        }
        path = output / "training_state.pt"
        save_checkpoint(state, path)
        save_evaluation(
            output / "recovery_receipt.json",
            {
                "status": "training_in_progress",
                "epoch_index": epoch,
                "completed_batches_in_epoch": batches,
                "epoch_complete": epoch_complete,
                "optimizer_steps": step,
                "unique_training_views_seen": len(seen),
                "training_state": str(path),
                "training_state_sha256": file_sha256(path),
                "scope": "model, optimizer, scheduler, RNG and indexed augmentation schedule persisted; automatic restart not yet exercised",
            },
        )

    for epoch in range(epochs):
        training.epoch = epoch
        generator = torch.Generator().manual_seed(seed + epoch)
        loader = DataLoader(
            training,
            batch_size=batch_size,
            shuffle=True,
            num_workers=workers,
            generator=generator,
            pin_memory=use_amp,
            drop_last=False,
        )
        model.train()
        epoch_loss = 0.0
        epoch_views = 0
        for batch_index, (features, labels, indices) in enumerate(loader, 1):
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            # RTX 3070 supports BF16; float32 loss keeps class denominators stable.
            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=use_amp
            ):
                loss = _weighted_segmentation_loss(model(features), labels)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite training loss at step {step + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1
            epoch_loss += float(loss.item()) * len(indices)
            epoch_views += len(indices)
            seen.update(int(index) for index in indices)
            if step % 50 == 0 or step == 1:
                event = {
                    "epoch": epoch + 1,
                    "step": step,
                    "planned_steps": steps,
                    "loss": float(loss.item()),
                    "elapsed_s": round(time.perf_counter() - started, 2),
                    "unique_train_views_seen": len(seen),
                }
                with (output / "progress.jsonl").open("a") as file:
                    file.write(json.dumps(event) + "\n")
                print(json.dumps(event), flush=True)
            if step % 250 == 0:
                save_recovery(
                    epoch,
                    batch_index,
                    epoch_loss,
                    epoch_views,
                    epoch_complete=False,
                )
        temporary = output / "validation_candidate.pt"
        save_checkpoint(package(0.60, epoch + 1), temporary)
        detector = LearnedDetector(temporary, device=device)
        validation = evaluate_rows(
            detector,
            dataset_root,
            splits["val"],
            thresholds=THRESHOLDS,
            score_roots=False,
        )
        save_evaluation(
            output / f"validation_epoch_{epoch + 1:02d}.json", validation
        )
        threshold = max(
            THRESHOLDS,
            key=lambda t: validation[str(t)]["all"]["macro_class_f1"],
        )
        score = validation[str(threshold)]["all"]["macro_class_f1"]
        history.append(
            {
                "epoch": epoch + 1,
                "step": step,
                "mean_training_loss": epoch_loss / epoch_views,
                "train_views_presented": epoch_views,
                "validation_views": len(splits["val"]),
                "selected_threshold": threshold,
                "validation_macro_class_f1": score,
                "validation_foreground_f1": validation[str(threshold)]["all"][
                    "foreground"
                ]["f1"],
                "normal_fp_pixels": validation[str(threshold)]["all"][
                    "normal_false_positive_pixels"
                ],
            }
        )
        if score > best_score:
            best_score, best_epoch, selected_threshold = (
                score,
                epoch + 1,
                threshold,
            )
            save_checkpoint(package(threshold, epoch + 1), output / "model.pt")
        save_checkpoint(package(threshold, epoch + 1), output / "last_model.pt")
        temporary.unlink()
        del detector
        save_evaluation(output / "history.json", history)
        save_recovery(
            epoch, batch_index, epoch_loss, epoch_views, epoch_complete=True
        )
        print(json.dumps({"validation": history[-1]}), flush=True)

    delta = (
        sum(
            float((value.detach().cpu() - initial[name]).square().sum())
            for name, value in model.state_dict().items()
        )
        ** 0.5
    )
    receipt = {
        **request,
        "trained": True,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "seconds": round(time.perf_counter() - started, 2),
        "optimizer_steps": step,
        "unique_train_views_seen": len(seen),
        "training_views": len(training),
        "chip_presentations": epochs * len(training),
        "validation_views": len(splits["val"]),
        "selected_epoch": best_epoch,
        "selected_threshold": selected_threshold,
        "validation_macro_class_f1": best_score,
        "last_state_l2_distance_from_initial": delta,
        "checkpoint": str(output / "model.pt"),
        "checkpoint_sha256": file_sha256(output / "model.pt"),
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device)
        if use_amp
        else None,
        "history": history,
    }
    save_evaluation(output / "training_receipt.json", receipt)
    return receipt


def benchmark_company_detector(
    dataset_root,
    checkpoint,
    output_dir,
    *,
    device="cpu",
    historical_checkpoints=(),
    strict_company=True,
):
    """Open test labels only after checkpoint selection; never update weights."""
    cv2.setNumThreads(1)
    root = Path(dataset_root).resolve()
    splits, provenance = load_split_rows(root)
    completed_source = completed_source_receipt(
        root, splits, strict_company=strict_company
    )
    audit = audit_family_split(root, splits, strict_company=strict_company)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    training_receipt = (
        selected_training_receipt(checkpoint) if strict_company else None
    )
    detectors = {
        "fresh_company": LearnedDetector(checkpoint, device=device),
        "geometry_fixed": ResidualBaseline(),
    }
    if (
        detectors["fresh_company"].package.get("dataset_rows_sha256")
        != provenance["rows_sha256"]
    ):
        raise ValueError("Checkpoint was selected on different dataset indices")
    for name, path in historical_checkpoints:
        detectors[name] = LearnedDetector(path, device=device)
    report = {
        "schema": "daiyi-company-independent-evaluation-v1",
        "dataset_root": str(root),
        "source_index": provenance,
        "completed_source": completed_source,
        "training_receipt": training_receipt,
        "source_hashes": learning_source_hashes(),
        "split_audit": audit,
        "test_views": len(splits["test"]),
        "scope": (
            "offline synthetic RGB-D; s03 is enterprise sample geometry approximation, not a measured enterprise defect scan"
            if strict_company
            else "historical input smoke only; not current company independent test"
        ),
        "root_definition": "predicted footprint skeleton lifted to imperfect registered parent CAD; truth chains sampled at <=1 mm, visible against same-instance defect-free geometry (legacy: nominal reference) and within 3 pixels of a positive label; 3 mm symmetric nearest-point support; empty predictions remain misses; distance cap 30 mm; this is nominal visibility, not proof of exposed physical roots",
        "historical_reference_policy": "historical frozen models have previous 021 test feedback; their 021 results are historical references, not independent model selection evidence",
        "input_eligibility_policy": "unchanged online CAD reference gate (>=0.5% finite depth in 0.05..10 m); offline unqualified views abstain to empty predictions, retain all truth/normal/pixel/root denominators; training exclusions use observations only",
        "label_contract": "semantics 1/5 -> class 1, semantic 2 -> class 2; legacy semantic 6 uses residual >0.05 mm and defect kind; paired company states retain their original defect semantics above generator stock threshold 0.03 mm; review_excess maps to class 0",
        "models": {},
    }
    for name, detector in detectors.items():
        started = time.perf_counter()
        result = evaluate_rows(
            detector,
            root,
            splits["test"],
            per_view_path=output / f"{name}_views.jsonl",
            score_generated_kinds=True,
        )[str(detector.threshold)]
        info = detector.metadata()
        info["reference_status"] = (
            "historical with prior 021 test feedback"
            if name not in {"fresh_company", "geometry_fixed"}
            else "independent current test"
        )
        report["models"][name] = {
            "metadata": info,
            "seconds": round(time.perf_counter() - started, 2),
            "metrics": result,
        }
        save_evaluation(output / f"{name}.json", report["models"][name])
    save_evaluation(output / "report.json", report)
    training_summary = (
        f"真实训练：完整计划{training_receipt['planned_training_views']}张，实际可训{training_receipt['training_views']}张、参考资格不足{training_receipt['excluded_training_views']}张；{training_receipt['validation_views']}张验证图保持全数。训练{training_receipt['epochs']}轮、{training_receipt['optimizer_steps']}次优化，实际见到{training_receipt['unique_train_views_seen']}张不同训练图。训练加验证耗时{training_receipt['seconds']:.2f}秒；验证集选择第{training_receipt['selected_epoch']}轮、阈值{training_receipt['selected_threshold']}，验证宏类别F1={training_receipt['validation_macro_class_f1']:.6f}。"
        if training_receipt
        else "本次为显式历史输入冒烟，不能替代正式新数据训练与测试。"
    )
    lines = [
        f"# 企业样品近似跨家族识别离线评估：{root.name}",
        "",
        report["scope"],
        "",
        f"训练母件：{'、'.join(audit['splits']['train']['families'])}；验证母件：{'、'.join(audit['splits']['val']['families'])}；测试母件：{'、'.join(audit['splits']['test']['families'])}。模型从随机初始化训练，阈值及轮次只依完整验证集选择。",
        "",
        training_summary,
        "",
        "| 模型 | 测试族 | 视图数 | 前景F1 | seam F1 | burr F1 | 根线F1@3mm | 正常误报视图/总数 | 正常误报像素/总数 | 弃权数（正类/正常） |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def number(value):
        return "未定义" if value is None else f"{value:.6f}"

    for name, value in report["models"].items():
        for family in ("021", "s03"):
            metrics = value["metrics"].get(f"family:{family}")
            if metrics:
                lines.append(
                    f"| {name} | {family} | {metrics['views']} | {number(metrics['foreground']['f1'])} | {number(metrics['per_kind']['seam']['f1'])} | {number(metrics['per_kind']['burr']['f1'])} | {number(metrics['root']['f1'])} | {metrics['normal_false_positive_views']}/{metrics['normal_views']} | {metrics['normal_false_positive_pixels']}/{metrics['normal_pixels']} | {metrics['abstained_views']}（{metrics['abstained_positive_views']}/{metrics['abstained_normal_views']}） |"
                )
    lines += [
        "",
        "训练输出只有两种前景类别：seam合并飞边与浇冒口残根，burr为毛刺，另有背景。下表独立按生成类型统计可见前景召回：原始语义1=飞边、2=毛刺、5=浇冒口残根；只数该类真值像素中被任意前景命中的像素，同屏其他缺陷不计为该类误报。这不是三类分型F1；无可见前景的潜在缺陷视图另列分母。",
        "",
        "| 模型 | 测试族 | 生成缺陷 | 真前景像素 | 其中预测为任意前景 | 召回 |",
        "|---|---|---|---:|---:|---:|",
    ]
    generated_labels = {
        "flash": "飞边",
        "burr": "毛刺",
        "casting_root": "浇冒口残根",
    }
    for name, value in report["models"].items():
        for family in ("021", "s03"):
            metrics = value["metrics"].get(f"family:{family}")
            if metrics:
                for kind, item in metrics[
                    "generated_kind_foreground_recall"
                ].items():
                    lines.append(
                        f"| {name} | {family} | {generated_labels[kind]} | {item['true_foreground_pixels']} | {item['predicted_any_foreground_on_true_pixels']} | {number(item['recall'])} |"
                    )
    visibility = []
    for family in ("021", "s03"):
        metrics = report["models"]["fresh_company"]["metrics"].get(
            f"family:{family}"
        )
        if metrics:
            visibility.append(
                f"{family}：潜在正状态视图{metrics['latent_positive_views']}，含可见真前景视图{metrics['positive_views']}，潜在但无可见前景{metrics['latent_positive_without_visible_target_views']}"
            )
    lines += [
        "",
        "；".join(visibility)
        + "。像素召回分母仅为保存的可见正标签；图像外或遮挡的潜在对象不能用像素召回来认定已检出。",
    ]
    lines += [
        "",
        "完整测试集推理与计分耗时："
        + "；".join(
            f"{name} {value['seconds']:.2f}秒"
            for name, value in report["models"].items()
        )
        + "。",
        "",
        "几何基线只检测前景，统一映射为 seam；其分型 F1 不能当作支持分型的结论。冻结历史模型已有 021 测试反馈，仅作历史参照。每个模型使用相同样本、完整图像分母与可见根线分母；空预测保留。按样本、工况、磨后状态的原始计数保存在 JSON/JSONL。",
        "线上参考不足仍要求重采；离线参考不足明确弃权为空预测，正类、正常、根线分母均保留。正常视图上的弃权不是一次成功正常识别。资格统计仅读取观测与CAD深度，训练排除不查看测试标签，不生成或替换参考深度。",
        "",
        "根线指标衡量由分割得到的几何中心线代理，未训练专用根线预测头。真值在同实例无缺陷几何上做深度可见性检查，并要求投影距正标签不超过3像素；这不是实物根部暴露可见度。图像外、名义遮挡和无正标签支持的排除数随 raw_truth_points 保存。最近距离双向匹配支持不等于一一配对或可加工路径。空预测的真值距离按 30 mm 截断计入均值。",
        "",
        "合成传感噪声、名义 CAD 配准与几何近似尚不能证明企业实测泛化；本轮没有企业缺陷实扫分割真值，也没有实机动作。",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    train.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "fit_01")
    train.add_argument("--epochs", type=int, default=3)
    train.add_argument("--batch-size", type=int, default=12)
    train.add_argument("--width", type=int, default=16)
    train.add_argument("--tile-size", type=int, default=256)
    train.add_argument("--workers", type=int, default=2)
    train.add_argument("--seed", type=int, default=20261202)
    train.add_argument("--lr", type=float, default=0.001)
    train.add_argument("--device", default="cpu")
    train.add_argument("--input-audit", type=Path)
    benchmark = commands.add_parser("benchmark")
    benchmark.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    benchmark.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_OUTPUT / "fit_01/model.pt"
    )
    benchmark.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT / "benchmark_01"
    )
    benchmark.add_argument("--device", default="cpu")
    benchmark.add_argument("--include-historical", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        result = train_company_detector(
            args.dataset,
            args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            width=args.width,
            tile_size=args.tile_size,
            workers=args.workers,
            seed=args.seed,
            lr=args.lr,
            device=args.device,
            input_audit=args.input_audit,
        )
    else:
        historical = (
            [
                (f"historical_{name}", HISTORICAL_ROOT / folder / "model.pt")
                for name, folder in (
                    ("v2", "training_v2"),
                    ("v2_1", "training_v2_1"),
                )
            ]
            if args.include_historical
            else []
        )
        result = benchmark_company_detector(
            args.dataset,
            args.checkpoint,
            args.output,
            device=args.device,
            historical_checkpoints=historical,
        )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
