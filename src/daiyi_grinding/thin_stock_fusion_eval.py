"""Validate acquisition budgets, freeze a fusion policy, then score independent simulations."""

import argparse
import collections
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .company_evaluation import save_evaluation
from .learned_defects import file_sha256
from .thin_stock_detector import ThinStockDetector, load_frame
from .thin_stock_fusion import choose_maps
from .thin_stock_training import (
    AREAS,
    THRESHOLDS,
    _probability_batches,
    cache_rows,
    score_rows,
    select_operating_point,
)


def validate_map_paths(rows):
    """Reject a probability file shared by different sample/acquisition identities."""
    seen = {}
    samples = set()
    for row in rows:
        sample = row["source"], row["sample_id"]
        if sample in samples:
            raise ValueError("Duplicate probability-map sample")
        samples.add(sample)
        for mode, entry in row["maps"].items():
            path = Path(entry["file"]).resolve()
            identity = (*sample, mode)
            if path in seen and seen[path] != identity:
                raise ValueError(
                    "Probability-map file is shared by different acquisition identities"
                )
            seen[path] = identity


def prepare(cache, split, checkpoint, repeat_indexes, output, device):
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows, receipt = cache_rows(cache, split)
    if len(repeat_indexes) not in (0, 2):
        raise ValueError("Expected two independent retakes")
    by_repeat = []
    for index in repeat_indexes:
        j = json.loads(index.read_text())
        if j["failed"]:
            raise ValueError("A retake is missing case groups")
        by_repeat.append({r["sample_id"]: r for r in j["records"]})
    model = ThinStockDetector(checkpoint, device)
    frozen = json.loads((checkpoint.parent / "frozen.json").read_text())
    if not frozen["completed"] or frozen["model_sha256"] != file_sha256(
        checkpoint
    ):
        raise ValueError("Incomplete training selection")
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[row["case_id"], row["source"], row["state"]].append(row)
    result = []
    start = time.monotonic()
    for i, ((instance, source, state), group) in enumerate(grouped.items(), 1):
        group.sort(key=lambda r: r["view_id"])
        if len({r["geometry_id"] for r in group}) != 1 or len(
            {r["view_id"] for r in group}
        ) != len(group):
            raise ValueError("Geometry or view group mismatch")
        primary = [load_frame(row["current"], instance) for row in group]
        probs = [
            prob
            for _, prob, _ in _probability_batches(
                model.model, device, group, post_only=model.post_only
            )
        ]
        eligible = [r["eligible"] for r in group]
        captures = []
        if source == "independent" and by_repeat:
            prior = [load_frame(r["before"], instance) for r in group]
            for repeat in by_repeat:
                frames = []
                rp = []
                ok = []
                for row, before in zip(group, prior, strict=True):
                    fresh = repeat[row["sample_id"].removesuffix("_repeat")]
                    if (
                        fresh["geometry_id"] != row["geometry_id"]
                        or fresh["view_id"] != row["view_id"]
                    ):
                        raise ValueError("Mismatched retake identity")
                    after = load_frame(fresh["current"], instance)
                    prob, status = model.probabilities(before, after)
                    frames.append(after)
                    rp.append(prob)
                    ok.append(status["eligible"])
                captures.append((frames, rp, ok))
        choices = ["single", "views"] + (
            ["repeat", "repeat_views"] if captures else []
        )
        mapped = [{} for _ in group]
        for mode in choices:
            maps, support = choose_maps(
                mode, primary, probs, eligible, captures
            )
            directory = output / "maps" / mode / source / instance
            directory.mkdir(exist_ok=True, parents=True)
            for j, (r, p, s) in enumerate(
                zip(group, maps, support, strict=True)
            ):
                # A sample ending in "_repeat" must not share a file with the
                # preceding normal sample's "repeat_views" acquisition mode.
                dest = directory / (r["sample_id"] + ".npy")
                if dest.exists():
                    raise ValueError("Duplicate probability-map identity")
                np.save(dest, p.astype(np.float32), allow_pickle=False)
                mapped[j][mode] = {"file": str(dest), "corresponding_pixels": s}
        result.extend(
            {**r, "maps": record}
            for r, record in zip(group, mapped, strict=True)
        )
        if i % 40 == 0:
            print(
                json.dumps(
                    dict(
                        groups=i,
                        total=len(grouped),
                        seconds=round(time.monotonic() - start, 1),
                    )
                ),
                flush=True,
            )
    validate_map_paths(result)
    save_evaluation(
        output / "index.json",
        dict(
            model_sha256=frozen["model_sha256"],
            split=split,
            cache_sha256=receipt["index_sha256"],
            repeats=[file_sha256(p) for p in repeat_indexes],
            file_identity_fields=["mode", "source", "case_id", "sample_id"],
            records=result,
        ),
    )


def _maps(rows, mode):
    for row in rows:
        truth = np.load(row["cache"], mmap_mode="r", allow_pickle=False)[-1]
        yield row, np.load(row["maps"][mode]["file"], allow_pickle=False), truth


def select(directory, output):
    data = json.loads((directory / "index.json").read_text())
    if data["split"] != "val":
        raise ValueError("Thresholds and fusion mode require validation data")
    cv2.setNumThreads(1)
    rows = data["records"]
    validate_map_paths(rows)
    if {r["family"] for r in rows} != {"p07", "p08"}:
        raise ValueError("Unexpected validation families")
    rankings = {}
    for setting, subset in (
        ("all", rows),
        ("independent", [r for r in rows if r["source"] == "independent"]),
    ):
        for mode in ("single", "views", "repeat", "repeat_views"):
            if not all(mode in r["maps"] for r in subset):
                continue
            candidate, _ = select_operating_point(
                _maps(subset, mode), THRESHOLDS, AREAS
            )
            rankings[setting + "/" + mode] = {"mode": mode, **candidate}

    def best(keys):
        return min(
            (rankings[k] for k in keys),
            key=lambda c: (
                c["target_excess"],
                -c["mean_group_f1"],
                c["worst_normal_alarm_rate"],
            ),
        )

    budgets = {
        "one_exposure_singleview": rankings["all/single"],
        "one_exposure_multiview": best(["all/single", "all/views"]),
        "three_exposures_singleview": best(
            ["independent/single", "independent/repeat"]
        ),
        "three_exposures_multiview": best(
            [
                "independent/" + k
                for k in ("single", "views", "repeat", "repeat_views")
            ]
        ),
    }
    if output.exists():
        raise FileExistsError(output)
    save_evaluation(
        output,
        dict(
            budgets=budgets,
            rankings=rankings,
            model_sha256=data["model_sha256"],
            selection_split="val",
            validation_index_sha256=file_sha256(directory / "index.json"),
            normal_pixel_fraction_target=0.0012,
            normal_any_alarm_target=0.25,
            scope="Policies chosen by available observation budget; thresholds are recognition operating points",
        ),
    )
    print(json.dumps(budgets), flush=True)


def score(directory, policy_path, output):
    data = json.loads((directory / "index.json").read_text())
    policy = json.loads(policy_path.read_text())
    if data["model_sha256"] != policy["model_sha256"]:
        raise ValueError("Different weights in frozen fusion policy")
    cv2.setNumThreads(1)
    output.mkdir(parents=True, exist_ok=False)
    rows = data["records"]
    validate_map_paths(rows)
    modes = set.intersection(*(set(r["maps"]) for r in rows))
    setting = "independent" if "repeat" in modes else "all"
    for mode in sorted(modes):
        choice = policy["rankings"][setting + "/" + mode]
        out = output / mode
        out.mkdir()
        score_rows(
            rows,
            _maps(rows, mode),
            choice["threshold"],
            choice["min_area"],
            out,
            dict(
                method=mode,
                operating_point=choice,
                model_sha256=data["model_sha256"],
                policy_sha256=file_sha256(policy_path),
            ),
        )
    chosen = policy["budgets"][
        "three_exposures_multiview"
        if "repeat" in modes
        else "one_exposure_multiview"
    ]
    save_evaluation(
        output / "selected.json",
        dict(
            operating_point=chosen,
            views=len(rows),
            scores_file=str(output / chosen["mode"] / "scores.json"),
            chosen_before_test=True,
            primary_denominator="same first exposure for every acquisition budget",
        ),
    )


def score_budgets(directory, policy_path, output):
    """Replay the exact operating points used by the public acquisition CLI."""
    data = json.loads((directory / "index.json").read_text())
    policy = json.loads(policy_path.read_text())
    if data["model_sha256"] != policy["model_sha256"]:
        raise ValueError("Different weights in frozen fusion policy")
    cv2.setNumThreads(1)
    rows = data["records"]
    validate_map_paths(rows)
    modes = set.intersection(*(set(row["maps"]) for row in rows))
    budgets = ["one_exposure_singleview", "one_exposure_multiview"]
    if {"repeat", "repeat_views"} <= modes:
        budgets += ["three_exposures_singleview", "three_exposures_multiview"]
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for budget in budgets:
        choice = policy["budgets"][budget]
        if choice["mode"] not in modes:
            raise ValueError("Missing measured acquisition mode: " + budget)
        destination = output / budget
        destination.mkdir()
        score_rows(
            rows,
            _maps(rows, choice["mode"]),
            choice["threshold"],
            choice["min_area"],
            destination,
            dict(
                method=budget,
                operating_point=choice,
                model_sha256=data["model_sha256"],
                policy_sha256=file_sha256(policy_path),
                primary_denominator="same first exposure for every acquisition budget",
            ),
        )
        results[budget] = str(destination / "scores.json")
    save_evaluation(
        output / "selected.json",
        dict(
            budgets=results,
            views=len(rows),
            chosen_before_test=True,
            policy_sha256=file_sha256(policy_path),
            primary_denominator="same first exposure for every acquisition budget",
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    prepare_p = sub.add_parser("maps")
    prepare_p.add_argument(
        "--split", choices=("val", "test", "confirm"), required=True
    )
    for n in ("cache", "checkpoint", "output"):
        prepare_p.add_argument("--" + n, type=Path, required=True)
    prepare_p.add_argument(
        "--repeat-index", type=Path, action="append", default=[]
    )
    prepare_p.add_argument("--device", default="cuda")
    sel = sub.add_parser("select")
    sel.add_argument("--maps", type=Path, required=True)
    sel.add_argument("--output", type=Path, required=True)
    sc = sub.add_parser("score")
    for n in ("maps", "policy", "output"):
        sc.add_argument("--" + n, type=Path, required=True)
    budget_parser = sub.add_parser("budgets")
    for n in ("maps", "policy", "output"):
        budget_parser.add_argument("--" + n, type=Path, required=True)
    a = p.parse_args()
    if a.cmd == "maps":
        prepare(
            a.cache, a.split, a.checkpoint, a.repeat_index, a.output, a.device
        )
    elif a.cmd == "select":
        select(a.maps, a.output)
    elif a.cmd == "score":
        score(a.maps, a.policy, a.output)
    else:
        score_budgets(a.maps, a.policy, a.output)


if __name__ == "__main__":
    main()
