"""Make a late-pass training/evaluation cache when only a rough or thin prior is available."""

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

from .company_dataset import _atomic_json
from .learned_defects import file_sha256
from .thin_stock_capture import seed_for
from .thin_stock_detector import FEATURES
from .thin_stock_pairs import _bundle


def late_rows(index, split, source_name, secondary=None, limit_families=False):
    read = lambda p: json.loads(Path(p).read_text())
    first = read(index)
    if first["failed"]:
        raise ValueError("Unaccounted failed recaptures")
    by_pair = {}
    if secondary:
        second = read(secondary)
        if second["failed"]:
            raise ValueError("Unaccounted failed prior recaptures")
        by_pair = {
            (r["case_id"], r["view_id"]): r
            for r in second["records"]
            if r["state"] == "thin_stock"
        }
    records = [r for r in first["records"] if r["split"] == split]
    if limit_families and split == "train":
        selected = set()
        for fam in {r["family"] for r in records}:
            cases = {r["case_id"] for r in records if r["family"] == fam}
            selected.update(
                sorted(cases, key=lambda c: seed_for(c + ":late-cohort"))[:12]
            )
        records = [r for r in records if r["case_id"] in selected]
    rows = []
    for rec in records:
        pre = Path(rec["before"])
        stem = pre.name.removesuffix("_pre")
        newer = by_pair.get((rec["case_id"], rec["view_id"]))
        if secondary and (
            not newer
            or rec["capture_seed"] == newer["capture_seed"]
            or rec["geometry_id"] != newer["geometry_id"]
        ):
            raise ValueError("Expected a separate capture of the same geometry")
        for stage in ("rough", "thin"):
            if newer and stage == "thin":
                before = Path(newer["current"])
            else:
                before = pre.with_name(
                    stem
                    + ("_rough_residual" if stage == "rough" else "_thin_stock")
                )
            if before == Path(rec["current"]) or not before.exists():
                raise ValueError("Missing or identical late prior")
            row = {
                k: rec[k]
                for k in (
                    "case_id",
                    "geometry_id",
                    "state",
                    "split",
                    "family",
                    "view_id",
                    "regime",
                    "current",
                    "label",
                    "repositioned",
                )
            }
            row.update(
                sample_id=rec["sample_id"] + "_from_" + stage,
                source=source_name + "_from_" + stage,
                before=str(before),
            )
            rows.append(row)
    return rows


def build(original, variable, secondary, split, output, workers):
    rows = late_rows(variable, split, "variable", secondary)
    if original:
        rows += late_rows(original, split, "fixed", limit_families=True)
    output = output.resolve()
    output.mkdir(exist_ok=False)
    groups = {}
    for row in rows:
        groups.setdefault((row["case_id"], row["view_id"]), []).append(row)
    if not groups or len({(r["source"], r["sample_id"]) for r in rows}) != len(
        rows
    ):
        raise ValueError("Empty/duplicate pair identities")
    settings = dict(
        split=split,
        planned=len(rows),
        feature_names=list(FEATURES),
        cases=len({r["case_id"] for r in rows}),
        source_sha256={
            str(p): file_sha256(p) for p in (original, variable, secondary) if p
        },
        feature_source_sha256=file_sha256(
            Path(__file__).with_name("thin_stock_detector.py")
        ),
    )
    _atomic_json(output / "request.json", settings)
    records = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for i, prepared in enumerate(
            pool.map(
                _bundle, [(output, rs) for rs in groups.values()], chunksize=3
            ),
            1,
        ):
            records.extend(prepared)
            if i % 150 == 0:
                print(i, len(groups), flush=True)
    dest = output / "index.jsonl"
    with dest.open("x") as f:
        for row in records:
            f.write(json.dumps(row) + "\n")
    _atomic_json(
        output / "receipt.json",
        dict(
            **settings,
            completed=len(records),
            eligible=sum(r["eligible"] for r in records),
            index_sha256=file_sha256(dest),
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("variable", "secondary", "output"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--original", type=Path)
    p.add_argument(
        "--split", choices=("train", "val", "confirm"), required=True
    )
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    build(a.original, a.variable, a.secondary, a.split, a.output, a.workers)


if __name__ == "__main__":
    main()
