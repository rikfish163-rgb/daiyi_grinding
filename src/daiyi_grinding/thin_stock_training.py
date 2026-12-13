"""Train and select a paired thin-stock detector using only the training and validation families."""

import argparse
import collections
import json
import math
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np

from .company_evaluation import save_evaluation
from .learned_defects import file_sha256
from .thin_stock_detector import (
    FEATURES,
    PRIOR_CHANNELS,
    VERSION,
    filtered_mask,
    load_network,
)

THRESHOLDS = (0.16, 0.27, 0.4, 0.52, 0.65, 0.76, 0.86, 0.93, 0.97)
AREAS = (1, 12, 48, 128)
TARGET_KINDS = (1, 2, 5)


def cache_rows(directory, split):
    directory = Path(directory)
    receipt = json.loads((directory / "receipt.json").read_text())
    if (
        receipt["split"] != split
        or receipt["index_sha256"] != file_sha256(directory / "index.jsonl")
        or receipt["feature_names"] != list(FEATURES)
    ):
        raise ValueError("Incorrect cache version, split, or index digest")
    with (directory / "index.jsonl").open() as f:
        rows = list(map(json.loads, f))
    if (
        len(rows) != receipt["completed"]
        or len(rows) != receipt["planned"]
        or any(r["split"] != split for r in rows)
    ):
        raise ValueError("Incomplete input split")
    return rows, receipt


def _crop_start(rng, center, extent, tile):
    return int(
        np.clip(
            center - tile // 2 + rng.integers(-tile // 4, tile // 4 + 1),
            0,
            extent - tile,
        )
    )


class TrainingPairs:
    def __init__(self, rows, tile, seed, post_only=False):
        self.post_only = post_only
        self.rows = rows
        self.tile = tile
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import torch

        row = self.rows[index]
        rng = np.random.default_rng(
            np.random.SeedSequence([self.seed, self.epoch, index])
        )
        data = np.load(row["cache"], mmap_mode="r", allow_pickle=False)
        label = data[-1]
        h, w = label.shape
        tile = self.tile
        iy = int(rng.integers(h - tile + 1))
        ix = int(rng.integers(w - tile + 1))
        if rng.random() < 0.7:
            if row["foreground_pixels"]:
                yy, xx = np.nonzero(label[::2, ::2] > 0)
            else:
                # Hard negatives include the freshly removed footprint from the before scan.
                yy, xx = np.nonzero(data[15, ::2, ::2] > 16)
            if len(xx):
                j = rng.integers(len(xx))
                iy = _crop_start(rng, yy[j] * 2, h, tile)
                ix = _crop_start(rng, xx[j] * 2, w, tile)
        chip = data[:, iy : iy + tile, ix : ix + tile]
        if rng.random() < 0.5:
            chip = chip[:, :, ::-1]
        if rng.random() < 0.5:
            chip = chip[:, ::-1, :]
        features = np.array(chip[:-1], dtype=np.float32) / 40
        # Geometry gradients have sign in sensor axes. Mirror their corresponding axis.
        if self.post_only:
            features[PRIOR_CHANNELS] = 0
        if chip.strides[2] < 0:
            features[18] *= -1
        if chip.strides[1] < 0:
            features[19] *= -1
        truth = np.array(chip[-1] > 0, dtype=np.float32)
        return torch.from_numpy(features), torch.from_numpy(truth)


def _loss(logits, target):
    import torch.nn.functional as F

    value = logits[:, 0].float()
    p = value.sigmoid()
    bce = F.binary_cross_entropy_with_logits(
        value, target, pos_weight=value.new_tensor(3.5)
    )
    tp = (p * target).sum()
    fp = (p * (1 - target)).sum()
    fn = ((1 - p) * target).sum()
    return bce + 0.8 * (1 - (tp + 1) / (tp + 0.48 * fp + 0.52 * fn + 1))


def _probability_batches(model, device, rows, batch=8, *, post_only=False):
    import torch

    with torch.inference_mode():
        for start in range(0, len(rows), batch):
            group = rows[start : start + batch]
            arrays = [
                np.load(row["cache"], mmap_mode="r", allow_pickle=False)
                for row in group
            ]
            inputs = np.stack([a[:-1] for a in arrays]).astype(np.float32) / 40
            if post_only:
                inputs[:, PRIOR_CHANNELS] = 0
            prob = (
                model(torch.from_numpy(inputs).to(device))
                .sigmoid()[:, 0]
                .cpu()
                .numpy()
            )
            for n, (row, a) in enumerate(zip(group, arrays, strict=True)):
                if not row["eligible"]:
                    prob[n].fill(0)
                prob[n][a[5] <= 0] = 0
                yield row, prob[n], np.asarray(a[-1])


def counts_at(prob, truth, threshold, areas):
    """Component counts for each area, with all visible truth retained."""
    raw = (prob >= threshold).astype(np.uint8)
    positives = int(np.count_nonzero(truth))
    if not raw.any():
        return [(0, 0, positives)] * len(areas)
    _, lab, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    size = stats[:, cv2.CC_STAT_AREA]
    hits = np.bincount(lab[truth > 0], minlength=len(size))
    return [
        (
            int(hits[1:][size[1:] >= area].sum()),
            int(size[1:][size[1:] >= area].sum()),
            positives,
        )
        for area in areas
    ]


def f1(tp, pred, truth):
    return 2 * tp / (pred + truth) if pred + truth else None


def _validate(model, device, rows, thresholds, areas, *, post_only=False):
    return select_operating_point(
        _probability_batches(model, device, rows, post_only=post_only),
        thresholds,
        areas,
    )


def select_operating_point(predictions, thresholds, areas):
    # For each family and acquisition condition accumulate real counts before averaging.
    totals = collections.defaultdict(
        lambda: np.zeros((len(thresholds), len(areas), 6), dtype=np.int64)
    )
    for row, prob, truth in predictions:
        grid = totals[row["source"], row["family"], row["state"]]
        for i, t in enumerate(thresholds):
            for j, (hit, pred, pos) in enumerate(
                counts_at(prob, truth, t, areas)
            ):
                grid[i, j] += (hit, pred, pos, 1, truth.size, pred > 0)
    results = []
    for i, t in enumerate(thresholds):
        for j, area in enumerate(areas):
            fg = []
            normal = []
            for (_, _, state), grid in totals.items():
                hit, pred, pos, n, pixels, alarmed = grid[i, j]
                if state in ("thin_stock", "mixed"):
                    fg.append(f1(hit, pred, pos) or 0.0)
                else:
                    normal.append((pred / pixels, alarmed / n))
            fp = max(v[0] for v in normal)
            alarm = max(v[1] for v in normal)
            # Engineering targets for choosing a validation operating point, not product tolerances.
            excess = max(fp / 0.0012 - 1, alarm / 0.25 - 1, 0.0)
            results.append(
                dict(
                    threshold=t,
                    min_area=area,
                    mean_group_f1=float(np.mean(fg)),
                    worst_normal_pixel_rate=fp,
                    worst_normal_alarm_rate=alarm,
                    target_excess=excess,
                )
            )
    best = min(
        results,
        key=lambda v: (
            v["target_excess"],
            -v["mean_group_f1"],
            v["worst_normal_alarm_rate"],
            v["min_area"],
        ),
    )
    return best, results


def _save_torch(path, value):
    import torch

    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def train(
    train_cache,
    val_cache,
    output,
    *,
    epochs=5,
    width=16,
    batch=20,
    tile=192,
    workers=5,
    lr=0.0009,
    seed=2026120209,
    device="cuda",
    post_only=False,
    initialize=None,
):
    import torch
    from torch.utils.data import DataLoader

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.set_float32_matmul_precision("high")
    rows, tr = cache_rows(train_cache, "train")
    val, vr = cache_rows(val_cache, "val")
    if {r["family"] for r in rows} & {r["family"] for r in val} or {
        r["geometry_id"] for r in rows
    } & {r["geometry_id"] for r in val}:
        raise ValueError("Cross-family training leakage")
    eligible = [r for r in rows if r["eligible"]]
    dataset = TrainingPairs(eligible, tile, seed, post_only)
    model = load_network(width).to(device)
    if initialize:
        initial = torch.load(initialize, map_location="cpu", weights_only=True)
        if (
            initial["version"] != VERSION
            or initial["features"] != list(FEATURES)
            or initial["width"] != width
        ):
            raise ValueError("Incompatible initialization")
        model.load_state_dict(initial["weights"], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.008)
    steps = epochs * math.ceil(len(dataset) / batch)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        total_steps=steps,
        pct_start=0.1,
        div_factor=12,
        final_div_factor=30,
    )
    request = dict(
        version=VERSION,
        post_only=post_only,
        features=list(FEATURES),
        epochs=epochs,
        width=width,
        batch=batch,
        tile=tile,
        lr=lr,
        seed=seed,
        workers=workers,
        train_cases=len({r["case_id"] for r in rows}),
        train_pairs=len(rows),
        eligible_train_pairs=len(dataset),
        val_pairs=len(val),
        thresholds=THRESHOLDS,
        areas=list(AREAS),
        normal_pixel_rate_target=0.0012,
        normal_any_view_alarm_target=0.25,
        train_cache=tr,
        val_cache=vr,
        selection="min worst group normal-target excess, then max mean F1 across family and thin/mixed acquisition groups",
        optimizer_steps=steps,
        initialization_sha256=file_sha256(initialize) if initialize else None,
        torch_version=str(torch.__version__),
        device=device,
    )
    save_evaluation(output / "request.json", request)
    best_key = None
    history = []
    step = 0
    start = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        dataset.epoch = epoch
        loader = DataLoader(
            dataset,
            batch_size=batch,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed + epoch),
            num_workers=workers,
            pin_memory=device.startswith("cuda"),
            drop_last=False,
        )
        total = 0.0
        seen = 0
        for xx, yy in loader:
            optimizer.zero_grad(set_to_none=True)
            xx = xx.to(device, non_blocking=True)
            yy = yy.to(device, non_blocking=True)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")
            ):
                loss = _loss(model(xx), yy)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1
            seen += len(xx)
            total += float(loss.detach()) * len(xx)
            if step % 100 == 0 or step == 1:
                print(
                    json.dumps(
                        dict(
                            epoch=epoch,
                            step=step,
                            steps=steps,
                            loss=total / seen,
                            seconds=round(time.monotonic() - start, 2),
                        )
                    ),
                    flush=True,
                )
        assert seen == len(dataset)
        # Keep every epoch available before selection; validation never opens held-out indices.
        weights = {
            k: t.detach().cpu().clone() for k, t in model.state_dict().items()
        }
        _save_torch(
            output / f"epoch_{epoch:02d}.pt",
            dict(
                weights=weights,
                width=width,
                features=list(FEATURES),
                version=VERSION,
                post_only=post_only,
                epoch=epoch,
            ),
        )
        model.eval()
        candidate, grid = _validate(
            model, device, val, THRESHOLDS, AREAS, post_only=post_only
        )
        history.append(
            {
                "epoch": epoch,
                "train_pairs_seen": seen,
                "loss": total / seen,
                **candidate,
            }
        )
        save_evaluation(
            output / f"validation_{epoch:02d}.json",
            dict(best=candidate, grid=grid),
        )
        save_evaluation(output / "history.json", history)
        key = (
            candidate["target_excess"],
            -candidate["mean_group_f1"],
            candidate["worst_normal_alarm_rate"],
        )
        if best_key is None or key < best_key:
            best_key = key
            _save_torch(
                output / "model.pt",
                dict(
                    weights=weights,
                    width=width,
                    features=list(FEATURES),
                    version=VERSION,
                    post_only=post_only,
                    epoch=epoch,
                    threshold=candidate["threshold"],
                    min_area=candidate["min_area"],
                ),
            )
        print(json.dumps(history[-1]), flush=True)
    package = torch.load(
        output / "model.pt", map_location="cpu", weights_only=True
    )
    save_evaluation(
        output / "frozen.json",
        {
            "completed": True,
            "epochs": epochs,
            "optimizer_steps": step,
            "elapsed_seconds": time.monotonic() - start,
            "epoch": package["epoch"],
            "threshold": package["threshold"],
            "min_area": package["min_area"],
            "model_sha256": file_sha256(output / "model.pt"),
            "train_rows_seen_per_epoch": seen,
            "validation_rows": len(val),
            "test_inputs_read_for_selection": False,
        },
    )


def score_selected(checkpoint, cache, split, output):
    import torch

    from .thin_stock_detector import ThinStockDetector

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    frozen = json.loads((checkpoint.parent / "frozen.json").read_text())
    if frozen["model_sha256"] != file_sha256(checkpoint):
        raise ValueError("Frozen selection mismatch")
    rows, receipt = cache_rows(cache, split)
    detector = ThinStockDetector(
        checkpoint, "cuda" if torch.cuda.is_available() else "cpu"
    )
    score_rows(
        rows,
        _probability_batches(
            detector.model, detector.device, rows, post_only=detector.post_only
        ),
        detector.threshold,
        detector.min_area,
        output,
        {
            "method": "paired_thin_stock",
            "model_sha256": frozen["model_sha256"],
            "input": receipt,
        },
    )


def score_rows(rows, iterator, threshold, area, output, metadata):
    counts = collections.defaultdict(collections.Counter)
    total = 0
    maskdir = output / "masks"
    maskdir.mkdir()
    with (output / "views.jsonl").open("x") as f:
        for row, prob, truth in iterator:
            mask = filtered_mask(prob, threshold, area)
            name = row["source"] + "_" + row["sample_id"]
            encoded = cv2.imencode(".png", mask.astype(np.uint8) * 255)[1]
            (maskdir / (name + ".png")).write_bytes(encoded.tobytes())
            positive = truth > 0
            hit = mask & positive
            pos = int(positive.sum())
            pred = int(mask.sum())
            tp = int(hit.sum())
            data = collections.Counter(
                views=1,
                pixels=truth.size,
                positive=pos,
                predicted=pred,
                tp=tp,
                fp=pred - tp,
                fn=pos - tp,
                alarmed_views=int(pred > 0),
                eligible=int(row["eligible"]),
                visible_positive_views=int(pos > 0),
                missed_positive_views=int(pos > 0 and tp == 0),
            )
            for semantic in TARGET_KINDS:
                data[f"visible_{semantic}"] = int((truth == semantic).sum())
                data[f"hit_{semantic}"] = int(
                    ((truth == semantic) & mask).sum()
                )
            for group in (
                (row["source"], row["family"], row["state"]),
                (row["source"], "all", row["state"]),
            ):
                counts["/".join(group)].update(data)
            f.write(
                json.dumps(
                    {
                        **{
                            k: row[k]
                            for k in (
                                "sample_id",
                                "case_id",
                                "geometry_id",
                                "source",
                                "state",
                                "family",
                                "view_id",
                                "regime",
                                "repositioned",
                            )
                        },
                        **data,
                    }
                )
                + "\n"
            )
            total += 1
    if total != len(rows):
        raise ValueError("Missing scoring rows")
    result = {}
    for k, c in counts.items():
        result[k] = dict(
            c,
            recall=c["tp"] / c["positive"] if c["positive"] else None,
            precision=c["tp"] / c["predicted"] if c["predicted"] else None,
            f1=f1(c["tp"], c["predicted"], c["positive"]),
            false_positive_pixel_fraction=c["fp"]
            / (c["pixels"] - c["positive"]),
            any_prediction_view_fraction=c["alarmed_views"] / c["views"],
        )
    save_evaluation(
        output / "scores.json",
        {
            **metadata,
            "threshold": threshold,
            "min_area": area,
            "views": total,
            "groups": result,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    for name in ("train-cache", "val-cache", "output"):
        tr.add_argument("--" + name, type=Path, required=True)
    for name, default in (
        ("epochs", 5),
        ("width", 16),
        ("workers", 5),
        ("batch", 20),
        ("tile", 192),
    ):
        tr.add_argument("--" + name, type=int, default=default)
    tr.add_argument("--post-only", action="store_true")
    tr.add_argument("--initialize", type=Path)
    tr.add_argument("--lr", type=float, default=0.0009)
    sc = sub.add_parser("score")
    sc.add_argument("--checkpoint", type=Path, required=True)
    sc.add_argument("--cache", type=Path, required=True)
    sc.add_argument(
        "--split", choices=("val", "test", "confirm"), required=True
    )
    sc.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.cmd == "train":
        train(
            a.train_cache,
            a.val_cache,
            a.output,
            epochs=a.epochs,
            width=a.width,
            workers=a.workers,
            batch=a.batch,
            tile=a.tile,
            post_only=a.post_only,
            initialize=a.initialize,
            lr=a.lr,
        )
    else:
        score_selected(a.checkpoint, a.cache, a.split, a.output)


if __name__ == "__main__":
    main()
