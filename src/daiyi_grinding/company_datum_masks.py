"""Project configured no-grind volumes into paired synthetic RGB-D records."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .perception import unproject
from .project import ROOT

UNKNOWN = 255


def label_returns(
    depth, source_pixels, surface, camera, matrix, translation, zones
):
    """Label visible ideal material in master-CAD coordinates at observed pixels.

    Labels are 1 inside a declared box, 0 outside these boxes and 255 for
    unknown. Undeclared packages and missing depth do not confer permission.
    """
    h, w = depth.shape
    if source_pixels.shape != (h, w) or surface.shape != (h, w):
        raise ValueError(
            "Source indices and valid surface must match the depth raster"
        )
    out = np.full((h, w), UNKNOWN, np.uint8)
    if not zones:
        return out
    src = source_pixels[surface]
    if src.dtype.kind not in "iu" or np.any(src < 0) or np.any(src >= h * w):
        raise ValueError("An observed return has no valid source pixel")
    origins = unproject(
        depth,
        np.asarray(camera["K"]),
        np.asarray(camera["T_workpiece_from_camera"]),
    )
    model_xyz = origins.reshape(-1, 3)[src]
    finite = np.isfinite(model_xyz).all(axis=1)
    masters = (model_xyz[finite] - translation) @ np.linalg.inv(matrix).T
    protected = np.zeros(len(masters), dtype=bool)
    for zone in zones:
        low, high = np.asarray(zone["bounds_m"], dtype=float)
        if (
            low.shape != (3,)
            or not np.isfinite([low, high]).all()
            or np.any(high <= low)
        ):
            raise ValueError(
                "Invalid protected volume in the source CAD package"
            )
        protected |= ((masters >= low) & (masters <= high)).all(axis=1)
    out.ravel()[np.flatnonzero(surface)[finite]] = protected
    return out


def read(path):
    return json.loads(path.read_text())


def stored_package(dataset, wp, binding):
    """Resolve the pinned original on this machine or in a relocated run."""
    archived = Path(binding["package_path"])
    if wp in {"097", "021"}:
        relocated = ROOT / "config/workpieces" / archived.name
    elif binding["source_kind"] == "research_procedural_geometry":
        relocated = dataset / "procedural_cads" / archived.name
    else:
        relocated = dataset.parent / "sample_cads" / archived.name
    for file in dict.fromkeys((relocated, archived)):
        if (
            file.is_file()
            and hashlib.sha256(file.read_bytes()).hexdigest()
            == binding["package_sha256"]
        ):
            return read(file)
    raise ValueError(f"Missing or changed source package {wp}")


def export_case(dataset, target, case_file, packages):
    case = read(case_file)
    wp, cid = case["workpiece_id"], case["case_id"]
    zones = packages[wp]
    records = case["samples"]
    result = dict(
        workpiece_id=wp,
        case_id=cid,
        observations=len(records),
        declared_zones=[z["name"] for z in zones],
        case_labels=None,
        views_with_visible_zone=0,
        zone_pixels=0,
        observed_pixels_with_known_volume=0,
    )
    if not zones:
        return result
    matrix = np.asarray(case["geometry_affine_matrix"])
    translation = np.asarray(case["geometry_affine_translation_m"])
    masks = {}
    for row in records:
        folder = dataset / row["directory"]
        camera = read(folder / "meta.json")["camera"]
        with np.load(folder / "arrays.npz", allow_pickle=False) as obs:
            labels = label_returns(
                obs["depth_ideal_m"],
                obs["source_pixel_index"],
                obs["surface"],
                camera,
                matrix,
                translation,
                zones,
            )
        count = int((labels == 1).sum())
        result["zone_pixels"] += count
        result["views_with_visible_zone"] += int(count > 0)
        result["observed_pixels_with_known_volume"] += int(
            (labels != UNKNOWN).sum()
        )
        masks[row["sample_id"]] = labels
    np.savez_compressed(target / f"{cid}.npz", **masks)
    return {**result, "case_labels": f"{cid}.npz"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    source = read(args.dataset / "manifest.json")
    if not source["complete"]:
        parser.error("Use a completed dataset manifest")
    packages = {}
    ids = {}
    for row in source["samples"]:
        ids[row["case_id"]] = row["workpiece_id"]
    for wp in set(ids.values()):
        binding = read(args.dataset / "sources" / f"{wp}.json")
        package = stored_package(args.dataset, wp, binding)
        packages[wp] = package.get(
            "protected_zones", package.get("protection_regions", [])
        )
    args.output.mkdir(parents=True, exist_ok=False)

    def one(cid):
        return export_case(
            args.dataset,
            args.output,
            args.dataset / "cases" / cid / "manifest.json",
            packages,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        cases = list(pool.map(one, sorted(ids)))
    report = {
        "schema": "daiyi-declared-datum-masks-v1",
        "source_manifest_sha256": hashlib.sha256(
            (args.dataset / "manifest.json").read_bytes()
        ).hexdigest(),
        "value_meaning": {
            "1": "inside a declared protected box",
            "0": "outside declared boxes; process authorization unknown",
            "255": "undefined or unobserved",
        },
        "no_zone_policy": "case_labels null represents all 255 for every image in that case",
        "local_guard_mask": "The source protection.png is the five-pixel neighborhood next to simulated excess",
        "cases": cases,
        "observations_with_declared_zones": sum(
            c["observations"] for c in cases if c["declared_zones"]
        ),
        "observations_without_declared_zones": sum(
            c["observations"] for c in cases if not c["declared_zones"]
        ),
        "views_with_visible_zone": sum(
            c["views_with_visible_zone"] for c in cases
        ),
        "zone_pixels": sum(c["zone_pixels"] for c in cases),
    }
    with (args.output / "manifest.json").open("x") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}))


if __name__ == "__main__":
    main()
