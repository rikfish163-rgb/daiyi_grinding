"""Count real points with author pixel labels in raw organized 3D-ADAM clouds."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

VERTEX = np.dtype([("xyz", ">f8", 3), ("rgba", "u1", 4)])
PROPERTIES = [
    "property double x",
    "property double y",
    "property double z",
    "property uchar red",
    "property uchar green",
    "property uchar blue",
    "property uchar alpha",
]


def read_cloud(path, shape):
    """Read the author's binary PLY, retaining empty vertices in raster order."""
    with path.open("rb") as stream:
        header = []
        for _ in range(100):
            raw = stream.readline(512)
            if not raw:
                raise ValueError("Truncated PLY header")
            line = raw.decode("ascii").strip()
            if line == "end_header":
                break
            header.append(line)
        else:
            raise ValueError("Missing PLY header terminator")
        if (
            header[:2] != ["ply", "format binary_big_endian 1.0"]
            or [s for s in header if s.startswith("property ")] != PROPERTIES
            or [s for s in header if s.startswith("element ")]
            != [f"element vertex {np.prod(shape)}"]
        ):
            raise ValueError(
                "PLY vertex layout does not match the paired RGB raster"
            )
        if (
            path.stat().st_size - stream.tell()
            != np.prod(shape) * VERTEX.itemsize
        ):
            raise ValueError("PLY payload length does not match the header")
        return np.fromfile(stream, dtype=VERTEX).reshape(shape)


def read_mask(path, shape):
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None or mask.shape != shape or not np.isin(mask, (0, 255)).all():
        raise ValueError(
            f"Expected binary author mask at sensor resolution in {path}"
        )
    return mask > 0


def audit_view(root, record):
    grouped = {}
    for source in record["files"]:
        file = root / source["file"]
        with file.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != source["sha256"] or file.stat().st_size != source["size"]:
            raise ValueError("Source digest/length mismatch: " + str(file))
        grouped.setdefault(file.parent.name, []).append(file)
    if any(
        len(grouped.get(k, [])) != 1 for k in ("xyz", "images", "binary_masks")
    ):
        raise ValueError("Expected one cloud, RGB and part mask per view")
    image = cv2.imread(str(grouped["images"][0]), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unreadable RGB observation")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    shape = rgb.shape[:2]
    cloud = read_cloud(grouped["xyz"][0], shape)
    xyz = cloud["xyz"]
    valid = np.isfinite(xyz).all(axis=-1) & (xyz != 0).any(axis=-1)
    part = read_mask(grouped["binary_masks"][0], shape)
    defect = np.zeros(shape, bool)
    masks = grouped.get("defect_masks", [])
    instances = []
    for file in masks:
        mask = read_mask(file, shape)
        instances.append(
            {
                "mask": str(file.relative_to(root)),
                "pixels": int(mask.sum()),
                "measured_points": int((mask & valid).sum()),
            }
        )
        defect |= mask
    colors = cloud["rgba"][..., :3]
    roi = part & valid
    if not roi.any():
        raise ValueError("No measured part pixels for RGB alignment")
    reference = rgb[roi].astype(np.int16)
    alternatives = {
        "row_major_rgb": colors,
        "flip_ud": colors[::-1],
        "flip_lr": colors[:, ::-1],
        "flip_both": colors[::-1, ::-1],
        "column_major": colors.reshape(shape[::-1] + (3,)).transpose(1, 0, 2),
        "red_blue_swapped": colors[:, :, ::-1],
    }
    errors = {
        name: float(np.abs(candidate[roi].astype(np.int16) - reference).mean())
        for name, candidate in alternatives.items()
    }
    if errors["row_major_rgb"] >= min(
        v for k, v in errors.items() if k != "row_major_rgb"
    ):
        raise ValueError(
            "RGB correspondence is ambiguous in " + str(grouped["xyz"][0])
        )
    return dict(
        source_part=record["source_part"],
        view=record["view"],
        files=len(record["files"]),
        width=shape[1],
        height=shape[0],
        vertices=int(valid.size),
        measured_points=int(valid.sum()),
        part_pixels=int(part.sum()),
        measured_part_points=int(roi.sum()),
        defect_union_pixels=int(defect.sum()),
        measured_defect_points=int((defect & valid).sum()),
        defect_pixels_outside_author_part=int((defect & ~part).sum()),
        color_mean_absolute_errors_8bit=errors,
        instances=instances,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source = json.loads(args.index.read_text())
    rows = [audit_view(args.index.parent, r) for r in source["records"]]
    totals = {
        k: sum(row[k] for row in rows)
        for k in (
            "files",
            "vertices",
            "measured_points",
            "part_pixels",
            "measured_part_points",
            "defect_union_pixels",
            "measured_defect_points",
            "defect_pixels_outside_author_part",
        )
    }
    report = dict(
        publisher=source["publisher"],
        revision=source["revision"],
        license=source["license"],
        raw_index_sha256=hashlib.sha256(args.index.read_bytes()).hexdigest(),
        views=len(rows),
        source_part_directories=sorted({row["source_part"] for row in rows}),
        totals=totals,
        records=rows,
        valid_point_condition="finite XYZ triplet and not the all-zero placeholder",
        coordinates="original binary PLY values; no unit or metrology calibration inferred",
        point_labels="raw row-major sensor pixel and union of the author's instance masks",
        source_domain="FDM plastic research pieces; external noncommercial evaluation",
    )
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(totals))


if __name__ == "__main__":
    main()
