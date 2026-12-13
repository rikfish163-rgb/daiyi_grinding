"""Acquire and evaluate public industrial images without changing project data.

Use ``python -m daiyi_grinding.public_metal_data --help``. Original archives,
source terms, image-level labels and evaluation records remain separate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from PIL import Image

from . import project

DEFAULT_OUTPUT = (
    project.RUNS
    / "enterprise_offline_20261123/company_expansion_20261202/public_data"
)
DATASETS = {
    "kaggle_casting": {
        "publisher": "Ravirajsinh Dabhi; PILOT TECHNOCAST, Shapar, Rajkot",
        "source_url": "https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product",
        "metadata_url": "https://www.kaggle.com/api/v1/datasets/view/ravirajsinh45/real-life-industrial-dataset-of-casting-product",
        "archive_url": "https://www.kaggle.com/api/v1/datasets/download/ravirajsinh45/real-life-industrial-dataset-of-casting-product?datasetVersionNumber=2",
        "version": "2",
        "expected_archive_bytes": 104965698,
        "license": "CC-BY-NC-ND-4.0",
        "license_url": "https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode.txt",
        "use_scope": "noncommercial_research_only_no_derived_data_distribution",
        "commercial_use": False,
        "material": "metal_pump_impeller_castings",
        "annotation": "image_level_ok_defective_only",
    },
    "btad": {
        "publisher": "beanTech srl; Pankaj Mishra et al., University of Udine",
        "source_url": "https://github.com/pankajmishra000/VT-ADL",
        "metadata_url": "https://raw.githubusercontent.com/pankajmishra000/VT-ADL/master/README.md",
        "archive_url": "https://avires.dimi.uniud.it/papers/btad/btad.zip",
        "version": "publisher_archive_retrieved_20261202_sha256_pinned",
        "expected_archive_bytes": 1229193337,
        "license": "CC-BY-SA-4.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/legalcode.txt",
        "use_scope": "research_and_commercial_attribution_sharealike_conditions",
        "commercial_use": True,
        "material": "industrial_products_material_not_declared_per_category",
        "annotation": "author_pixel_masks_and_normal_anomalous_labels",
    },
}
SOURCE_DOCUMENTS = {
    "csdd_readme.md": "https://raw.githubusercontent.com/Kerio99/CSDD/main/README.md",
    "adam_readme.md": "https://huggingface.co/datasets/pmchard/3D-ADAM/raw/main/README.md",
    "adam_paper.html": "https://arxiv.org/html/2507.07838v2",
    "mvtec_3d_ad.html": "https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad",
    "mulsen_readme.md": "https://raw.githubusercontent.com/MapleBoat/MulSen-AD/main/README.md",
    "mulsen_license.txt": "https://raw.githubusercontent.com/MapleBoat/MulSen-AD/main/LICENSE",
    "mulsen_hub.json": "https://huggingface.co/api/datasets/orgjy314159/MulSen_AD",
    "mulsen_files.json": "https://huggingface.co/api/datasets/orgjy314159/MulSen_AD/tree/main?recursive=true&limit=1000",
}


def read_json(path):
    """Read JSON metadata without interpreting commands in it."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    """Atomically replace this experiment's own metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl(path, rows):
    """Write relocatable records in deterministic order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def sha256(path):
    """Hash bytes, including originals that are not decoded by the indexer."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def download(url, target, max_bytes, expected_bytes=None):
    """Download once, bounded in size, and record canonical source provenance.

    No credentials, cookies, automatic retries or mirrors are used. Existing
    files are accepted only if their completed receipt matches a fresh hash.
    """
    target = Path(target)
    receipt = target.with_name(target.name + ".receipt.json")
    if target.exists():
        saved = read_json(receipt)
        if saved["url"] != url or saved["sha256"] != sha256(target):
            raise ValueError(f"Cached download changed: {target}")
        return saved
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".part")
    if temporary.exists():
        raise FileExistsError(f"Inspect incomplete download first: {temporary}")
    if shutil.disk_usage(target.parent).free < max_bytes + 10 * 1024**3:
        raise OSError("Insufficient disk headroom for bounded download")
    digest = hashlib.sha256()
    started = utc_now()
    count = 0
    request = urllib.request.Request(
        url, headers={"User-Agent": "daiyi-offline-research/1.0"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        length = response.headers.get("Content-Length")
        if length and int(length) > max_bytes:
            raise ValueError("Download exceeds declared byte budget")
        if expected_bytes and length and int(length) != expected_bytes:
            raise ValueError("Publisher archive size changed; review version")
        content_type = response.headers.get("Content-Type", "")
        if target.suffix == ".zip" and "zip" not in content_type:
            raise ValueError(f"Expected ZIP; publisher returned {content_type}")
        with temporary.open("xb") as stream:
            while block := response.read(1024 * 1024):
                count += len(block)
                if count > max_bytes:
                    raise ValueError("Download exceeds declared byte budget")
                digest.update(block)
                stream.write(block)
        if length and count != int(length):
            raise ValueError("Truncated HTTP response")
        if expected_bytes and count != expected_bytes:
            raise ValueError("Publisher archive size changed; review version")
        saved = {
            "url": url,
            "final_origin": urllib.parse.urlparse(response.geturl()).netloc,
            "started_at": started,
            "completed_at": utc_now(),
            "bytes": count,
            "sha256": digest.hexdigest(),
            "content_type": content_type,
            "etag": response.headers.get("ETag"),
            "last_modified": response.headers.get("Last-Modified"),
            "authentication": "none",
        }
    # Persist the receipt first. A crash cannot advertise incomplete bytes.
    write_json(receipt, saved)
    temporary.replace(target)
    print(f"downloaded {target.name}: {count} bytes", flush=True)
    return saved


def archive_member_path(name):
    """Reject archive traversal, Windows escapes and links before extraction."""
    path = PurePosixPath(name)
    if (
        path.is_absolute()
        or ".." in path.parts
        or "\\" in name
        or any(":" in part for part in path.parts)
        or not path.parts
    ):
        raise ValueError(f"Unsafe archive member: {name}")
    return path


def extract_archive(archive, destination, manifest_path):
    """Extract unchanged publisher bytes and keep the complete member list."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(
            f"Extraction output already exists: {destination}"
        )
    with zipfile.ZipFile(archive) as source:
        members = source.infolist()
        if sum(row.file_size for row in members) > 20 * 1024**3:
            raise ValueError("Archive expands beyond 20 GiB budget")
        normalized = set()
        for member in members:
            path = archive_member_path(member.filename)
            mode = member.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"Archive contains symlink: {path}")
            if path.as_posix() in normalized:
                raise ValueError(f"Duplicate archive path: {path}")
            normalized.add(path.as_posix())
        required = sum(row.file_size for row in members)
        if shutil.disk_usage(destination.parent).free < required + 10 * 1024**3:
            raise OSError("Insufficient extraction disk headroom")
        destination.mkdir(parents=True)
        records = []
        for member in members:
            target = destination / archive_member_path(member.filename)
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(member) as inp, target.open("xb") as out:
                shutil.copyfileobj(inp, out, length=1024 * 1024)
            records.append(
                {
                    "member": member.filename,
                    "bytes": member.file_size,
                    "compressed_bytes": member.compress_size,
                    "crc32": f"{member.CRC:08x}",
                    "sha256": sha256(target),
                }
            )
    write_jsonl(manifest_path, records)
    return records


def acquire(output, datasets):
    """Keep an explicit source plan before any network acquisition starts."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(
        output / "source_plan.json",
        {
            "datasets": {key: DATASETS[key] for key in datasets},
            "requested_at": utc_now(),
            "network_concurrency": 1,
            "cpu_threads": 1,
            "gpu_used": False,
            "private_measurements": False,
        },
    )
    sources = output / "sources"
    for key in datasets:
        spec = DATASETS[key]
        extension = "json" if key == "kaggle_casting" else "md"
        download(
            spec["metadata_url"], sources / f"{key}.{extension}", 10 * 1024**2
        )
        download(spec["license_url"], sources / f"{key}_license.txt", 1024**2)
        archive = output / "downloads" / f"{key}.zip"
        receipt = download(
            spec["archive_url"],
            archive,
            2 * 1024**3,
            spec["expected_archive_bytes"],
        )
        manifest = output / f"{key}_archive_members.jsonl"
        folder = output / "raw" / key
        folder.parent.mkdir(parents=True, exist_ok=True)
        if not manifest.exists():
            extract_archive(archive, folder, manifest)
        write_json(output / f"{key}_acquisition.json", {**spec, **receipt})
    for name, url in SOURCE_DOCUMENTS.items():
        download(url, sources / name, 15 * 1024**2)


def image_metadata(path):
    """Decode each original, preserving the publisher's resolution and mode."""
    with Image.open(path) as image:
        image.load()
        return {
            "shape": [image.height, image.width, len(image.getbands())],
            "mode": image.mode,
            "pixel_sha256": hashlib.sha256(
                str((image.size, image.mode)).encode() + image.tobytes()
            ).hexdigest(),
        }


def observation_record(path, root, dataset, category, source_split, label):
    """Represent an observation, never an image crop or mask as another item."""
    return {
        "record_id": dataset + ":" + path.relative_to(root).as_posix(),
        "record_kind": "observation",
        "source": "public_real_industrial_photo",
        "dataset": dataset,
        "category": category,
        "source_split": source_split,
        "label": label,
        "label_source": "publisher_directory",
        "path": path.relative_to(root).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        **image_metadata(path),
        "units": "pixels",
        "millimetre_calibration": None,
        "coordinate_frame": "image_row_column",
        "specimen_id": None,
        "root_line_annotation": None,
        "depth_or_point_cloud": None,
        "license": DATASETS[dataset]["license"],
        "commercial_use": DATASETS[dataset]["commercial_use"],
        "use_scope": DATASETS[dataset]["use_scope"],
    }


def index_casting(root):
    """Index the raw and pre-augmented releases separately, without merging."""
    folder = root / "raw/kaggle_casting"
    records = []
    for path in sorted(folder.rglob("*.jpeg")):
        parts = path.relative_to(folder).parts
        label = {"ok_front": 0, "def_front": 1}[path.parent.name]
        augmented = "casting_data" in parts
        split = "train" if "train" in parts else "test"
        if not augmented:
            split = "unsplit"
        row = observation_record(
            path, root, "kaggle_casting", "impeller", split, label
        )
        row.update(
            {
                "subset": "augmented_300" if augmented else "original_512",
                "pre_augmented": augmented,
                "segmentation_mask": None,
                "annotation_granularity": "image_only",
                "evaluation_eligible": not augmented,
            }
        )
        records.append(row)
    counts = Counter(row["subset"] for row in records)
    if counts != {"original_512": 1300, "augmented_300": 7348}:
        raise ValueError(f"Publisher casting counts changed: {counts}")
    return records


def index_btad(root):
    """Attach the original masks to test images and validate binary labels."""
    import numpy as np

    folder = root / "raw/btad/BTech_Dataset_transformed"
    records = []
    for category in ("01", "02", "03"):
        base = folder / category
        for path in sorted(base.rglob("*")):
            if path.suffix.lower() not in (".png", ".bmp"):
                continue
            parts = path.relative_to(base).parts
            if parts[0] not in ("train", "test"):
                continue
            label = {"ok": 0, "ko": 1}[path.parent.name]
            row = observation_record(
                path, root, "btad", category, parts[0], label
            )
            mask = base / "ground_truth/ko" / path.name
            # Product 03's image and annotation use different extensions.
            if label and not mask.exists():
                candidates = list(mask.parent.glob(path.stem + ".*"))
                if len(candidates) != 1:
                    raise ValueError(
                        f"Missing or ambiguous author mask: {path}"
                    )
                mask = candidates[0]
            row.update(
                {
                    "subset": "publisher_split",
                    "pre_augmented": False,
                    "annotation_granularity": "author_pixels",
                    "evaluation_eligible": True,
                    "segmentation_mask": None,
                }
            )
            if label:
                with Image.open(mask) as image:
                    array = np.asarray(image)
                    values = np.unique(array).tolist()
                if array.shape[:2] != tuple(row["shape"][:2]):
                    raise ValueError(f"Image/mask shape mismatch: {path}")
                if len(values) > 2 or not set(values) <= {0, 1, 255}:
                    raise ValueError(f"Unexpected author mask values: {mask}")
                foreground = array > 0
                if array.ndim == 3:
                    foreground = np.any(foreground, axis=2)
                row["segmentation_mask"] = {
                    "path": mask.relative_to(root).as_posix(),
                    "sha256": sha256(mask),
                    "values": values,
                    "foreground_pixels": int(np.count_nonzero(foreground)),
                    "shape": list(array.shape),
                    "empty_author_mask": not bool(np.any(foreground)),
                }
                if not np.any(foreground):
                    row["annotation_warning"] = (
                        "publisher_anomalous_image_has_empty_author_mask"
                    )
            records.append(row)
    if len(records) != 2540:
        raise ValueError(f"Publisher BTAD count changed: {len(records)}")
    return records


def build_index(output):
    """Write complete observation and duplicate inventories for downloaded data."""
    output = Path(output)
    rows = []
    for key, builder in (
        ("kaggle_casting", index_casting),
        ("btad", index_btad),
    ):
        if (output / f"{key}_acquisition.json").exists():
            rows.extend(builder(output))
    if (output / "msdd_records.jsonl").exists():
        if not (output / "msdd_acquisition.json").exists():
            raise ValueError(
                "Do not advertise MSDD before original archive verification"
            )
        with (output / "msdd_records.jsonl").open() as stream:
            rows.extend(json.loads(line) for line in stream)
    if not rows:
        raise ValueError("No completed acquisition to index")
    byte_groups = defaultdict(list)
    pixel_groups = defaultdict(list)
    for row in rows:
        byte_groups[row["sha256"]].append(row["record_id"])
        pixel_groups[row["pixel_sha256"]].append(row["record_id"])
    duplicates = {
        "byte_groups": [v for v in byte_groups.values() if len(v) > 1],
        "decoded_pixel_groups": [
            v for v in pixel_groups.values() if len(v) > 1
        ],
    }
    write_jsonl(output / "records.jsonl", rows)
    write_json(output / "exact_duplicates.json", duplicates)
    summary = {
        "schema": "daiyi-public-industrial-data-v1",
        "path_base": "directory_containing_inventory_and_records",
        "records": len(rows),
        "by_dataset": dict(Counter(row["dataset"] for row in rows)),
        "by_subset_split_label": dict(
            Counter(
                f"{r['dataset']}/{r['category']}/{r['subset']}/"
                f"{r['source_split']}/{r['label']}"
                for r in rows
            )
        ),
        "shape_counts": dict(Counter(str(r["shape"]) for r in rows)),
        "author_segmentation_masks": sum(
            row["segmentation_mask"] is not None for row in rows
        ),
        "empty_author_masks_on_anomalous_images": sum(
            bool(row.get("segmentation_mask", {}).get("empty_author_mask"))
            for row in rows
            if row.get("segmentation_mask") is not None
        ),
        "exact_duplicate_groups": len(duplicates["byte_groups"]),
        "decoded_duplicate_groups": len(duplicates["decoded_pixel_groups"]),
        "specimen_disjointness": "unknown_no_publisher_specimen_identifiers",
        "enterprise_paired_measurements": 0,
        "records_sha256": sha256(output / "records.jsonl"),
        "generator_sha256": sha256(Path(__file__)),
    }
    write_json(output / "inventory.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return rows


def load_records(output):
    return [
        json.loads(line)
        for line in (Path(output) / "records.jsonl").read_text().splitlines()
    ]


def audit_assets(output):
    """Verify every acquired archive and extracted byte against saved hashes."""
    output = Path(output)
    checked_files, checked_bytes = 0, 0
    for key in DATASETS:
        receipt = output / f"{key}_acquisition.json"
        if not receipt.exists():
            continue
        acquired = read_json(receipt)
        archive = output / "downloads" / f"{key}.zip"
        if sha256(archive) != acquired["sha256"]:
            raise ValueError(f"Archive hash mismatch: {archive}")
        with (output / f"{key}_archive_members.jsonl").open() as stream:
            for line in stream:
                member = json.loads(line)
                path = (
                    output / "raw" / key / archive_member_path(member["member"])
                )
                if (
                    path.stat().st_size != member["bytes"]
                    or sha256(path) != member["sha256"]
                ):
                    raise ValueError(f"Extracted asset changed: {path}")
                checked_files += 1
                checked_bytes += member["bytes"]
    rows = load_records(output)
    for row in rows:
        if sha256(output / row["path"]) != row["sha256"]:
            raise ValueError(f"Indexed observation changed: {row['path']}")
        mask = row.get("segmentation_mask")
        if mask and sha256(output / mask["path"]) != mask["sha256"]:
            raise ValueError(f"Indexed mask changed: {mask['path']}")
        annotation = row.get("annotation")
        if (
            annotation
            and sha256(output / annotation["path"]) != annotation["sha256"]
        ):
            raise ValueError(
                f"Indexed annotation changed: {annotation['path']}"
            )
    msdd_checked = None
    if (output / "msdd_acquisition.json").exists():
        from . import public_msdd_data

        msdd_checked = public_msdd_data.audit_assets(output)
    result = {
        "status": "pass",
        "extracted_files_checked": checked_files,
        "extracted_bytes_checked": checked_bytes,
        "observations_checked": len(rows),
        "archive_sha256_verified": True,
        "all_extracted_sha256_verified": True,
        "all_indexed_observation_and_mask_sha256_verified": True,
        "completed_at": utc_now(),
        "msdd_full_archive_and_priority_members": msdd_checked,
    }
    write_json(output / "asset_audit.json", result)
    print(json.dumps(result), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("acquire", "index", "audit"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--datasets", nargs="+", choices=DATASETS, default=list(DATASETS)
    )
    args = parser.parse_args(argv)
    if args.command == "acquire":
        acquire(args.output, args.datasets)
    elif args.command == "index":
        build_index(args.output)
    elif args.command == "audit":
        audit_assets(args.output)


if __name__ == "__main__":
    main()
