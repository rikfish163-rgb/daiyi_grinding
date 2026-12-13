"""Prepare strictly split pre/current observations and target masks for reinspection."""

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .company_dataset import _atomic_json
from .company_evaluation import observation_status
from .dataset_pipeline import sha256_file
from .thin_stock_detector import (
    FEATURES,
    load_frame,
    pair_features,
    quantize,
    valid_depth,
)


def historical_pairs(root, split):
    root = Path(root)
    rows = {}
    with (root / (split + ".jsonl")).open() as file:
        for row in map(json.loads, file):
            rows.setdefault((row["case_id"], row["view_id"]), {})[
                row["state_id"]
            ] = row
    records = []
    for (cid, vid), views in sorted(rows.items()):
        prior = views["pre"]
        for state in ("thin_stock", "normal"):
            after = views[state]
            if any(
                after[key] != prior[key]
                for key in (
                    "geometry_id",
                    "family_id",
                    "split",
                    "seed",
                    "trajectory_id",
                )
            ):
                raise ValueError("Mismatched before/after identity")
            current = root / after["directory"]
            records.append(
                dict(
                    sample_id=after["sample_id"],
                    case_id=cid,
                    geometry_id=after["geometry_id"],
                    view_id=vid,
                    state=state,
                    family=after["family_id"],
                    split=split,
                    regime=after["regime"],
                    source="historical",
                    before=str(root / prior["directory"]),
                    current=str(current),
                    label=str(current / "semantic.png"),
                    repositioned=False,
                )
            )
    return records


def capture_pairs(index, split):
    content = json.loads(Path(index).read_text())
    rows = []
    for source in content["records"]:
        if source["split"] != split:
            continue
        row = {
            k: source[k]
            for k in (
                "sample_id",
                "case_id",
                "geometry_id",
                "view_id",
                "state",
                "family",
                "split",
                "regime",
                "before",
                "current",
                "label",
                "repositioned",
            )
        }
        row["source"] = "independent"
        rows.append(row)
        if row["state"] == "normal":
            # Genuine no-process control. The second observation is independent.
            row = dict(row)
            row["sample_id"] += "_repeat"
            row["state"] = "normal_repeat"
            pre = Path(row["before"])
            if not pre.name.endswith("_pre"):
                raise ValueError("Undeclared original pre observation")
            normal = pre.with_name(pre.name.removesuffix("_pre") + "_normal")
            if not normal.is_dir():
                raise FileNotFoundError(normal)
            row["before"] = str(normal)
            rows.append(row)
    return rows


def _bundle(job):
    output, group = job
    cv2.setNumThreads(1)
    priors = {}
    res = []
    for row in group:
        identity = row["source"] + "_" + row["sample_id"]
        final = output / "views" / row["case_id"] / (identity + ".npy")
        final.parent.mkdir(parents=True, exist_ok=True)
        before = row["before"]
        if before not in priors:
            priors[before] = load_frame(before)
        current = load_frame(row["current"])
        channels = quantize(pair_features(priors[before], current))
        with Image.open(row["label"]) as image:
            label = np.asarray(image.convert("L"))
        label = np.where(np.isin(label, (1, 2, 5)), label, 0).astype(np.int8)
        if label.shape != current.depth.shape:
            raise ValueError("Sensor and target dimensions differ")
        support = observation_status(current.depth, current.nominal)
        overlap = int(np.count_nonzero((channels[5] > 0) & (channels[6] > 0)))
        eligible = bool(
            support["eligible"] and overlap >= max(1, 0.005 * label.size)
        )
        # A single memory-mapped array makes crop reads cheap; the final plane
        # is training/scoring truth and is split off before model invocation.
        with tempfile.NamedTemporaryFile(dir=final.parent, delete=False) as tmp:
            np.save(
                tmp,
                np.concatenate((channels, label[None]), axis=0),
                allow_pickle=False,
            )
        os.replace(tmp.name, final)
        res.append(
            {
                **row,
                "cache": str(final),
                "eligible": eligible,
                "paired_valid_pixels": overlap,
                "post_valid_pixels": int(valid_depth(current.depth).sum()),
                "foreground_pixels": int((label > 0).sum()),
            }
        )
    return res


def build_cache(root, recapture, split, output, workers):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows = [] if split == "confirm" else historical_pairs(root, split)
    if recapture:
        rows += capture_pairs(recapture, split)
    if not rows:
        raise ValueError("No pairs in requested split")
    groups = {}
    for row in rows:
        groups.setdefault((row["case_id"], row["view_id"]), []).append(row)
    description = {
        "split": split,
        "planned": len(rows),
        "cases": len({v["case_id"] for v in rows}),
        "feature_names": FEATURES,
        "feature_source_sha256": sha256_file(
            Path(__file__).with_name("thin_stock_detector.py")
        ),
        "recapture_index_sha256": sha256_file(recapture) if recapture else None,
        "source_split_sha256": sha256_file(root / (split + ".jsonl"))
        if split != "confirm"
        else None,
    }
    _atomic_json(output / "request.json", description)
    jobs = [(output, g) for g in groups.values()]
    records = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for i, res in enumerate(pool.map(_bundle, jobs, chunksize=3), 1):
            records.extend(res)
            if i % 300 == 0:
                print(f"{i}/{len(jobs)} view pairs", flush=True)
    if len(records) != len(rows) or len(
        {(r["source"], r["sample_id"]) for r in records}
    ) != len(rows):
        raise ValueError("Missing or duplicate pairs")
    index = output / "index.jsonl"
    with index.open("x") as stream:
        for row in records:
            stream.write(json.dumps(row) + "\n")
    _atomic_json(
        output / "receipt.json",
        {
            **description,
            "completed": len(records),
            "eligible": sum(r["eligible"] for r in records),
            "index_sha256": sha256_file(index),
        },
    )
    print(json.dumps(description), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--recapture", type=Path)
    parser.add_argument(
        "--split", choices=("train", "val", "test", "confirm"), required=True
    )
    parser.add_argument("--workers", type=int, default=6)
    a = parser.parse_args()
    build_cache(a.dataset, a.recapture, a.split, a.output, a.workers)


if __name__ == "__main__":
    main()
