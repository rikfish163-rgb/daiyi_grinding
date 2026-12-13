"""Acquire the original CC-BY-4.0 cast-metal MSDD release from ScienceDB.

Original multi-illumination photographs and derived pseudo-color images are
kept distinct. An annotation box is never converted to a physical burr label.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import re
import shutil
import subprocess
import tarfile
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import public_metal_data as data

DATASET_ID = "3d739ddb4bdc439a9bf7ef550cae48d8"
PAGE_URL = f"https://www.scidb.cn/en/detail?dataSetId={DATASET_ID}"
TREE_URL = "https://www.scidb.cn/api/gin-sdb-filetree/public/file/childrenFileListByPath"
EXPECTED_MD5 = "26607e725c30f926945061e1bd442efa"
EXPECTED_BYTES = 9785811363
EXTRACTION_LIMIT = 40 * 1024**3


def download_in_ranges(output, url):
    """Keep concurrent invocations from appending to the same byte ranges."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "msdd.download.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                "Another MSDD transfer owns this output directory"
            ) from error
        return _download_in_ranges(output, url)


def _download_in_ranges(output, url):
    """Resume the same pinned archive with at most two public HTTP requests.

    Persist original request parameters before starting workers. A completed
    archive is published only after both publisher MD5 and local SHA-256 are
    checked; interrupted byte ranges remain resumable, without auto retries.
    """
    output = Path(output)
    target = output / "downloads/msdd.rar"
    if target.exists():
        return data.download(url, target, 11 * 1024**3, EXPECTED_BYTES)
    prefix = target.with_name(target.name + ".part")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.touch(exist_ok=True)
    state_path = output / "msdd_range_request.json"
    if state_path.exists():
        state = data.read_json(state_path)
        if (state["url"], state["total_bytes"], state["publisher_md5"]) != (
            url,
            EXPECTED_BYTES,
            EXPECTED_MD5,
        ):
            raise ValueError("Cannot replace original MSDD transfer parameters")
    else:
        count = prefix.stat().st_size
        if count > EXPECTED_BYTES:
            raise ValueError("MSDD partial archive exceeds publisher size")
        midpoint = count + (EXPECTED_BYTES - count) // 2
        state = {
            "url": url,
            "total_bytes": EXPECTED_BYTES,
            "publisher_md5": EXPECTED_MD5,
            "prefix_bytes": count,
            "prefix_sha256": data.sha256(prefix),
            "ranges": [[count, midpoint - 1], [midpoint, EXPECTED_BYTES - 1]],
            "concurrency": 2,
            "requested_at": data.utc_now(),
        }
        data.write_json(state_path, state)
    if (
        prefix.stat().st_size != state["prefix_bytes"]
        or data.sha256(prefix) != state["prefix_sha256"]
    ):
        raise ValueError(
            "MSDD transfer prefix changed or another writer is active"
        )

    def transfer(item):
        number, bounds = item
        first, last = bounds
        expected = max(0, last - first + 1)
        part = target.with_name(target.name + f".range-{number}")
        existing = part.stat().st_size if part.exists() else 0
        if existing > expected:
            raise ValueError("MSDD range exceeds its persistent request")
        if existing < expected:
            start = first + existing
            request = urllib.request.Request(
                url, headers={"Range": f"bytes={start}-{last}"}
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                if (
                    response.status != 206
                    or response.headers.get("Content-Range")
                    != f"bytes {start}-{last}/{EXPECTED_BYTES}"
                ):
                    raise ValueError(
                        "MSDD server did not honor exact requested range"
                    )
                with part.open("ab") as stream:
                    count = existing
                    while block := response.read(1024 * 1024):
                        count += len(block)
                        if count > expected:
                            raise ValueError(
                                "MSDD range response exceeds request"
                            )
                        stream.write(block)
                if count != expected:
                    raise ValueError(
                        "Truncated MSDD byte range; rerun explicitly to resume"
                    )
        part.touch(exist_ok=True)
        return {
            "path": part,
            "range": bounds,
            "bytes": expected,
            "sha256": data.sha256(part),
        }

    with ThreadPoolExecutor(max_workers=2) as workers:
        chunks = list(workers.map(transfer, enumerate(state["ranges"])))
    assembly = target.with_name(target.name + ".assembling")
    if assembly.exists():
        raise FileExistsError(f"Inspect interrupted MSDD assembly: {assembly}")
    digest, publisher_digest = hashlib.sha256(), hashlib.md5()
    with assembly.open("xb") as stream:
        for part in [prefix, *(chunk["path"] for chunk in chunks)]:
            with part.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    stream.write(block)
                    digest.update(block)
                    publisher_digest.update(block)
    if (
        assembly.stat().st_size != EXPECTED_BYTES
        or publisher_digest.hexdigest() != EXPECTED_MD5
    ):
        raise ValueError("Assembled MSDD archive fails publisher byte identity")
    receipt = {
        "url": url,
        "final_origin": urllib.parse.urlparse(url).netloc,
        "started_at": state["requested_at"],
        "completed_at": data.utc_now(),
        "bytes": EXPECTED_BYTES,
        "sha256": digest.hexdigest(),
        "publisher_md5": publisher_digest.hexdigest(),
        "authentication": "none",
        "network_concurrency": 2,
        "transfer": "same_public_archive_exact_HTTP_ranges",
        "chunks": [{**chunk, "path": chunk["path"].name} for chunk in chunks],
    }
    data.write_json(target.with_name(target.name + ".receipt.json"), receipt)
    assembly.replace(target)
    # These are this transfer's own intermediate bytes, now represented by
    # the verified complete original archive and immutable checksum receipt.
    prefix.unlink()
    for chunk in chunks:
        chunk["path"].unlink()
    return receipt


def public_card(html):
    """Require explicit publisher access and dataset licensing before reuse."""
    cards = re.findall(
        r'<script[^>]+type="application/ld\+json"[^>]*>(.*?)</script>',
        html,
        flags=re.DOTALL,
    )
    datasets = [json.loads(card) for card in cards]
    card = next(
        item
        for item in datasets
        if item.get("name") == "Metal Surface Defect Dataset"
    )
    if card.get("conditionsOfAccess") != "PUBLIC":
        raise ValueError("MSDD is no longer explicitly public")
    if card.get("license") != "https://creativecommons.org/licenses/by/4.0/":
        raise ValueError("MSDD dataset license changed; review before reuse")
    return card


def seven_zip(output):
    """Use a pinned official decoder locally; p7zip 16 lacks RAR5 codecs."""
    output = Path(output)
    directory = output / "tools/7zip"
    binary = directory / "7zz"
    if binary.exists():
        return binary
    archive = output / "tools/7z2501-linux-x64.tar.xz"
    data.download(
        "https://www.7-zip.org/a/7z2501-linux-x64.tar.xz", archive, 5 * 1024**2
    )
    directory.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as source:
        for member in source.getmembers():
            data.archive_member_path(member.name)
            if not member.isdir() and not member.isfile():
                raise ValueError("Unexpected link in official decoder archive")
        source.extractall(directory, filter="data")
    return binary


def acquire(output):
    """Download a complete, publicly served release without login or retries."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    page = output / "sources/msdd.html"
    data.download(PAGE_URL, page, 15 * 1024**2)
    card = public_card(page.read_text(encoding="utf-8"))
    payload = {
        "dataSetId": DATASET_ID,
        "version": "V1",
        "path": "/V1",
        "lastIndex": 0,
        "pageSize": 100,
    }
    request = urllib.request.Request(
        TREE_URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        tree = json.load(response)
    data.write_json(
        output / "sources/msdd_files_v1_root.json",
        {"request_url": TREE_URL, "payload": payload, "response": tree},
    )
    if tree.get("code") != 20000 or len(tree.get("data", [])) != 1:
        raise ValueError("MSDD release file listing changed")
    original = tree["data"][0]
    if (
        original["fileName"] != "MSDD.rar"
        or original["size"] != EXPECTED_BYTES
        or original["md5"] != EXPECTED_MD5
    ):
        raise ValueError("MSDD original archive identity changed")
    plan = {
        "dataset": "msdd",
        "publisher": "Lin Wu, Beihang University; Science Data Bank",
        "source_url": "https://doi.org/10.57760/sciencedb.10794",
        "source_version": "V1",
        "license": "CC-BY-4.0",
        "commercial_use": True,
        "access": card["conditionsOfAccess"],
        "expected_bytes": EXPECTED_BYTES,
        "publisher_md5": EXPECTED_MD5,
        "selection_plan": "complete single archive; inspect all members before bounded extraction",
        "max_extracted_bytes": EXTRACTION_LIMIT,
        "network_concurrency": 2,
        "cpu_threads": 1,
        "gpu_used": False,
    }
    data.write_json(output / "msdd_source_plan.json", plan)
    params = urllib.parse.urlencode(
        {
            "fileId": original["id"],
            "path": original["path"],
            "fileName": "MSDD.rar",
        }
    )
    archive = output / "downloads/msdd.rar"
    receipt = download_in_ranges(
        output,
        "https://download.scidb.cn/download?" + params,
    )
    digest = hashlib.md5()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != EXPECTED_MD5:
        raise ValueError("MSDD archive differs from publisher MD5")
    data.download(
        "https://creativecommons.org/licenses/by/4.0/legalcode.txt",
        output / "sources/msdd_license.txt",
        1024**2,
    )
    data.write_json(
        output / "msdd_acquisition.json",
        {
            **plan,
            **receipt,
            "publisher_md5_verified": True,
            "license_evidence": "sources/msdd.html JSON-LD",
            "source_file_listing": "sources/msdd_files_v1_root.json",
        },
    )


def parse_listing(text):
    """Read 7-Zip's archive directory and reject unsafe extraction members."""
    members = []
    for block in text.split("\n\n"):
        fields = {}
        for line in block.splitlines():
            if " = " in line:
                key, value = line.split(" = ", 1)
                fields[key] = value
        if "Path" not in fields or "Size" not in fields:
            continue
        member = fields["Path"].replace("\\", "/")
        data.archive_member_path(member)
        if any(
            fields.get(key)
            for key in ("Symbolic Link", "Hard Link", "Copy Link")
        ):
            raise ValueError(f"MSDD archive has a link: {member}")
        if fields.get("Folder") == "+" or "D" in fields.get("Attributes", ""):
            continue
        members.append(
            {
                "member": member,
                "bytes": int(fields["Size"]),
                "crc32": fields.get("CRC"),
                "method": fields.get("Method"),
                "block": fields.get("Block"),
            }
        )
    if not members:
        raise ValueError("Empty or unsupported MSDD archive listing")
    names = [row["member"] for row in members]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate MSDD archive paths")
    return members


def inspect_archive(output):
    """Retain the complete original member directory before selecting outputs."""
    output = Path(output)
    archive = output / "downloads/msdd.rar"
    completed = subprocess.run(
        [str(seven_zip(output)), "l", "-slt", str(archive)],
        check=True,
        text=True,
        capture_output=True,
    )
    (output / "msdd_archive_listing.txt").write_text(completed.stdout)
    members = parse_listing(completed.stdout)
    data.write_jsonl(output / "msdd_archive_members.jsonl", members)
    summary = {
        "members": len(members),
        "uncompressed_bytes": sum(row["bytes"] for row in members),
        "extension_counts": dict(
            Counter(Path(row["member"]).suffix.lower() for row in members)
        ),
        "top_directories": dict(
            Counter(Path(row["member"]).parts[0] for row in members)
        ),
        "decoder_sha256": data.sha256(seven_zip(output)),
        "members_sha256": data.sha256(output / "msdd_archive_members.jsonl"),
    }
    data.write_json(output / "msdd_archive_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return members


def extract(output, include_originals=False):
    """Extract an explicit bounded selection, retaining the entire source RAR."""
    output = Path(output)
    members = inspect_archive(output)
    total = sum(row["bytes"] for row in members)
    selected = (
        members
        if include_originals
        else [
            row
            for row in members
            if not any(
                part.lower() == "origimages"
                for part in Path(row["member"]).parts
            )
        ]
    )
    required = sum(row["bytes"] for row in selected)
    if required > EXTRACTION_LIMIT:
        raise ValueError(
            "MSDD priority extraction still exceeds declared budget"
        )
    if shutil.disk_usage(output).free < required + 10 * 1024**3:
        raise OSError("MSDD extraction would exhaust reserved disk headroom")
    destination = output / "raw/msdd"
    if destination.exists():
        raise FileExistsError(
            f"Do not overwrite MSDD extraction: {destination}"
        )
    listfile = output / "msdd_selected_members.txt"
    listfile.write_text("\n".join(row["member"] for row in selected) + "\n")
    data.write_json(
        output / "msdd_extraction_plan.json",
        {
            "archive_members": len(members),
            "archive_uncompressed_bytes": total,
            "extracted_members": len(selected),
            "extracted_bytes": required,
            "full_extraction": len(members) == len(selected),
            "unextracted_originals_remain_in_original_archive": True,
            "cpu_threads": 1,
        },
    )
    with (output / "msdd_extract.log").open("w") as log:
        subprocess.run(
            [
                str(seven_zip(output)),
                "x",
                "-mmt=1",
                "-y",
                "-scsUTF-8",
                "-o" + str(destination),
                "-i@" + str(listfile),
                str(output / "downloads/msdd.rar"),
            ],
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    for row in selected:
        path = destination / row["member"]
        if not path.is_file() or path.stat().st_size != row["bytes"]:
            raise ValueError(f"MSDD extracted size mismatch: {path}")
    print("MSDD extraction complete", len(selected), required, flush=True)


def parse_annotation(path):
    """Keep author categories and raw VOC boxes, including invalid extents."""
    content = Path(path).read_bytes()
    if (
        len(content) > 2 * 1024**2
        or b"<!DOCTYPE" in content
        or b"<!ENTITY" in content
    ):
        raise ValueError(f"Unexpected XML declaration or size: {path}")
    root = ET.fromstring(content)
    filename = root.findtext("filename")
    if not filename or Path(filename).name != filename:
        raise ValueError(f"Nonlocal image name in author XML: {path}")
    width = int(root.findtext("size/width"))
    height = int(root.findtext("size/height"))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size in author XML: {path}")
    objects = []
    for item in root.findall("object"):
        name = item.findtext("name")
        if not name:
            raise ValueError(f"Missing author class name: {path}")
        values = [
            float(item.findtext("bndbox/" + key))
            for key in ("xmin", "ymin", "xmax", "ymax")
        ]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Nonfinite author coordinates: {path}")
        xmin, ymin, xmax, ymax = values
        valid = 0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height
        objects.append(
            {
                "class": name,
                "raw_bbox_xyxy": values,
                "extent_within_declared_image": valid,
                "ymax_equals_xmax": ymax == xmax,
                "difficult": item.findtext("difficult"),
                "truncated": item.findtext("truncated"),
                "localization_eligible": False,
                "localization_exclusion": "release_wide_ymax_equals_xmax_export_anomaly_do_not_repair_without_ground_truth",
            }
        )
    return {
        "filename": filename,
        "declared_width": width,
        "declared_height": height,
        "objects": objects,
        "annotation_sha256": data.sha256(path),
        "image_label": int(bool(objects)),
        "classes": sorted({item["class"] for item in objects}),
        "bbox_convention": "publisher_raw_VOC_style_pixel_coordinates_origin_unverified",
    }


def index_records(output):
    """Index every mixed image once, keeping capture families and source errors."""
    output = Path(output)
    folder = output / "raw/msdd"
    annotations = sorted(folder.rglob("Annotations/*.xml"))
    if len(annotations) != 9239:
        raise ValueError(
            f"Incomplete MSDD annotation release: {len(annotations)}"
        )
    source_splits = {}
    illumination_members = defaultdict(list)
    directory = output / "msdd_archive_members.jsonl"
    if directory.exists():
        for line in directory.read_text().splitlines():
            member = json.loads(line)["member"]
            match = re.fullmatch(r"OrigImages/(.+)_(\d+)\.jpg", member)
            if match:
                illumination_members[match[1]].append(member)
    for path in folder.rglob("ImageSets/*.txt"):
        for identity in path.read_text().splitlines():
            identity = identity.strip()
            if not identity:
                continue
            if identity in source_splits:
                raise ValueError(
                    f"Duplicate MSDD publisher split identity: {identity}"
                )
            source_splits[identity] = path.stem
    if len(source_splits) != len(annotations):
        raise ValueError("MSDD publisher split lists do not cover all images")
    rows = []
    object_counts, invalid_images, invalid_boxes, equal_coordinates = (
        Counter(),
        0,
        0,
        0,
    )
    for annotation in annotations:
        parsed = parse_annotation(annotation)
        image = annotation.parent.parent / "JPEGImages" / parsed["filename"]
        if image.stem != annotation.stem or not image.exists():
            raise ValueError(
                f"Missing or mismatched original mixed image: {annotation}"
            )
        metadata = data.image_metadata(image)
        shape = metadata["shape"]
        shape_matches = shape[:2] == [
            parsed["declared_height"],
            parsed["declared_width"],
        ]
        match = re.fullmatch(r"(\d{8}_\d{6})_Gige\[(\d+)\]([a-z]+)", image.stem)
        if not match:
            raise ValueError(f"Unrecognized MSDD capture naming: {image.name}")
        bad_boxes = sum(
            not box["extent_within_declared_image"] for box in parsed["objects"]
        )
        invalid_images += bad_boxes > 0
        invalid_boxes += bad_boxes
        equal_coordinates += sum(
            box["ymax_equals_xmax"] for box in parsed["objects"]
        )
        object_counts.update(box["class"] for box in parsed["objects"])
        rows.append(
            {
                "record_id": "msdd:" + image.name,
                "record_kind": "observation",
                "dataset": "msdd",
                "category": "cast_metal_surface",
                "subset": "mixed_real_illumination_pseudocolor",
                "source": "public_real_cast_metal_acquisition_derived_pseudocolor",
                "source_split": source_splits[image.stem],
                "label": parsed["image_label"],
                "label_source": "publisher_XML_object_presence_only",
                "classes": parsed["classes"],
                "path": image.relative_to(output).as_posix(),
                "bytes": image.stat().st_size,
                "sha256": data.sha256(image),
                **metadata,
                "annotation": {
                    "path": annotation.relative_to(output).as_posix(),
                    "sha256": parsed["annotation_sha256"],
                    "objects": parsed["objects"],
                    "declared_shape": [
                        parsed["declared_height"],
                        parsed["declared_width"],
                    ],
                    "declared_shape_matches_image": shape_matches,
                    "bbox_convention": parsed["bbox_convention"],
                    "localization_eligible": False,
                },
                "capture_group": "msdd:" + match[1],
                "camera_filename_id": match[2],
                "image_variant_filename_id": match[3],
                "specimen_id": None,
                "units": "pixels",
                "millimetre_calibration": None,
                "coordinate_frame": "image_row_column",
                "root_line_annotation": None,
                "depth_or_point_cloud": None,
                "segmentation_mask": None,
                "license": "CC-BY-4.0",
                "commercial_use": True,
                "use_scope": "research_and_commercial_with_CC_BY_4_attribution",
                "evaluation_eligible": True,
                "annotation_granularity": "image_label_usable_spatial_boxes_quarantined",
                "rendering": "mixed_real_illumination_pseudocolor_not_natural_RGB",
                "original_illumination_members": sorted(
                    illumination_members.get(image.stem, []),
                    key=lambda member: int(Path(member).stem.rsplit("_", 1)[1]),
                ),
                "original_illumination_archive": "downloads/msdd.rar",
                "original_illumination_label_scope": "filename_associated_only_no_spatial_truth_transfer",
            }
        )
    data.write_jsonl(output / "msdd_records.jsonl", rows)
    group_splits = defaultdict(set)
    for row in rows:
        group_splits[row["capture_group"]].add(row["source_split"])
    summary = {
        "schema": "daiyi-public-msdd-index-v1",
        "path_base": "directory_containing_msdd_records",
        "mixed_images": len(rows),
        "capture_timestamp_groups": len({row["capture_group"] for row in rows}),
        "physical_specimens": None,
        "source_label_counts": dict(Counter(row["label"] for row in rows)),
        "source_split_counts": dict(
            Counter(row["source_split"] for row in rows)
        ),
        "source_train_test_shared_capture_groups": sum(
            len(splits) > 1 for splits in group_splits.values()
        ),
        "publisher_description_label_counts": {"0": 5746, "1": 3493},
        "objects_by_original_class": dict(object_counts),
        "object_boxes": sum(object_counts.values()),
        "boxes_with_invalid_extent": invalid_boxes,
        "images_with_invalid_box": invalid_images,
        "boxes_where_ymax_equals_xmax": equal_coordinates,
        "spatial_supervision_quarantined": True,
        "annotation_shape_mismatches": sum(
            not row["annotation"]["declared_shape_matches_image"]
            for row in rows
        ),
        "shape_counts": dict(Counter(str(row["shape"]) for row in rows)),
        "records_sha256": data.sha256(output / "msdd_records.jsonl"),
        "enterprise_paired_measurements": 0,
        "original_illumination_members": sum(
            len(row["original_illumination_members"]) for row in rows
        ),
        "mixed_images_with_15_original_illuminations": sum(
            len(row["original_illumination_members"]) == 15 for row in rows
        ),
    }
    data.write_json(output / "msdd_inventory.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return rows


def audit_assets(output):
    """Verify the full original archive and every extracted priority member."""
    output = Path(output)
    acquired = data.read_json(output / "msdd_acquisition.json")
    archive = output / "downloads/msdd.rar"
    digest, publisher_digest = hashlib.sha256(), hashlib.md5()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            publisher_digest.update(block)
    if (
        digest.hexdigest() != acquired["sha256"]
        or publisher_digest.hexdigest() != EXPECTED_MD5
    ):
        raise ValueError("MSDD original archive identity changed")
    members = {
        row["member"]: row
        for row in [
            json.loads(line)
            for line in (output / "msdd_archive_members.jsonl")
            .read_text()
            .splitlines()
        ]
    }
    selected = (output / "msdd_selected_members.txt").read_text().splitlines()
    total = 0
    for name in selected:
        path = output / "raw/msdd" / data.archive_member_path(name)
        raw = path.read_bytes()
        original = members[name]
        if (
            len(raw) != original["bytes"]
            or f"{zlib.crc32(raw):08X}" != original["crc32"].upper()
        ):
            raise ValueError(f"MSDD member differs from original CRC: {path}")
        total += len(raw)
    indexed = [
        json.loads(line)
        for line in (output / "msdd_records.jsonl").read_text().splitlines()
    ]
    for row in indexed:
        for asset in (row, row["annotation"]):
            if data.sha256(output / asset["path"]) != asset["sha256"]:
                raise ValueError(f"MSDD indexed asset changed: {asset['path']}")
    result = {
        "status": "pass",
        "publisher_md5_verified": True,
        "full_archive_sha256_verified": True,
        "selected_original_CRC_verified": len(selected),
        "selected_original_bytes_verified": total,
        "all_indexed_image_and_annotation_sha256_verified": True,
        "completed_at": data.utc_now(),
    }
    data.write_json(output / "msdd_asset_audit.json", result)
    print(result, flush=True)
    return result


def illumination_stack(output, sample_id):
    """Read an original fifteen-light stack through a verified local cache."""
    import numpy as np
    from PIL import Image

    output = Path(output)
    if not re.fullmatch(r"\d{8}_\d{6}_Gige\[\d+\][a-z]+", sample_id):
        raise ValueError("Use an indexed MSDD filename stem as sample ID")
    acquired = data.read_json(output / "msdd_acquisition.json")
    if not acquired.get("publisher_md5_verified"):
        raise ValueError(
            "Read original illuminations only after full archive verification"
        )
    rows = [
        json.loads(line)
        for line in (output / "msdd_archive_members.jsonl")
        .read_text()
        .splitlines()
    ]
    original = {row["member"]: row for row in rows}
    names = [f"OrigImages/{sample_id}_{light}.jpg" for light in range(15)]
    if not all(name in original for name in names):
        raise ValueError(
            "Publisher archive does not contain the complete fifteen-light family"
        )
    folder = output / "raw/msdd_selected_originals" / sample_id
    if not folder.exists():
        folder.mkdir(parents=True)
        listfile = folder / "members.txt"
        listfile.write_text("\n".join(names) + "\n")
        subprocess.run(
            [
                str(seven_zip(output)),
                "x",
                "-mmt=1",
                "-y",
                "-bso0",
                "-bsp0",
                "-scsUTF-8",
                "-o" + str(folder),
                "-i@" + str(listfile),
                str(output / "downloads/msdd.rar"),
            ],
            check=True,
        )
    arrays, profile = [], []
    for name in names:
        path = folder / name
        raw = path.read_bytes()
        if (
            len(raw) != original[name]["bytes"]
            or f"{zlib.crc32(raw):08X}" != original[name]["crc32"].upper()
        ):
            raise ValueError(
                f"Original illumination differs from publisher CRC: {name}"
            )
        with Image.open(path) as image:
            image.load()
            arrays.append(np.asarray(image).copy())
            profile.append(
                {
                    "member": name,
                    "shape": list(arrays[-1].shape),
                    "mode": image.mode,
                    "sha256": data.sha256(path),
                    "units": "pixels",
                }
            )
    if len({array.shape for array in arrays}) != 1:
        raise ValueError(
            "Original illuminations have different shapes; do not assume alignment"
        )
    stack = np.stack(arrays)
    data.write_json(
        folder / "profile.json",
        {
            "sample_id": sample_id,
            "shape": list(stack.shape),
            "dtype": str(stack.dtype),
            "original_assets": profile,
            "label_scope": "no spatial ground truth or millimetre calibration",
        },
    )
    print(
        "original illumination stack",
        sample_id,
        stack.shape,
        stack.dtype,
        flush=True,
    )
    return stack


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "acquire",
            "inspect",
            "extract",
            "index",
            "audit",
            "illumination",
        ),
    )
    parser.add_argument("--output", type=Path, default=data.DEFAULT_OUTPUT)
    parser.add_argument("--include-originals", action="store_true")
    parser.add_argument("--sample-id")
    args = parser.parse_args(argv)
    if args.command == "extract":
        extract(args.output, args.include_originals)
        return
    if args.command == "illumination":
        if args.sample_id is None:
            parser.error(
                "illumination requires --sample-id from an indexed filename"
            )
        illumination_stack(args.output, args.sample_id)
        return
    {
        "acquire": acquire,
        "inspect": inspect_archive,
        "extract": extract,
        "index": index_records,
        "audit": audit_assets,
    }[args.command](args.output)


if __name__ == "__main__":
    main()
