"""Read-only inventory of existing company, public and synthetic data.

Run ``python -m daiyi_grinding.company_inventory --help``.  The catalogue
stores repository-relative paths, never loads a physics engine or a model,
and keeps observations distinct from supervision and executable commands.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from . import project

SCHEMA = "daiyi-existing-company-inventory-v1"
EXPERIMENT = Path("runs/enterprise_offline_20261123")
DEFAULT_OUTPUT = EXPERIMENT / "company_expansion_20261202/catalog"
SCALED = EXPERIMENT / "dataset_scale_20261124/dataset_v2"
WELD = Path(
    "external/datasets/weldgrind_public_v1/weldgrind_dataset_20261110_public_v1"
)
PHOTO_DOC = Path(
    "feishu_docs/工件样品概况__wiki-PgR0wKBsZitEVtk7LSzchUaKn5c.md"
)
SKIP = {
    ".git": "source_control",
    "__pycache__": "cache",
    "source": "frozen_source_snapshot",
    "source_snapshot": "frozen_source_snapshot",
    "source_snapshots": "frozen_source_snapshot",
    "before": "frozen_source_snapshot",
    "company_expansion_20261202": "concurrent_new_data_owned_by_parent",
}
COUNT_FIELDS = (
    "mother_id",
    "seed_case_id",
    "defect_geometry_id",
    "state_id",
    "view_id",
    "photo_id",
    "specimen_group_id",
)
CSV_FIELDS = (
    "record_id",
    "collection_id",
    "source",
    "role",
    "status",
    "record_kind",
    "workpiece_id",
    "family",
    *COUNT_FIELDS,
    "split",
    "training_v1_split",
    "source_split",
    "cohort",
    "case",
    "seed",
    "state",
    "units",
    "coordinate_frame",
    "modalities",
    "source_manifest",
    "source_entry",
    "assets",
    "missing_assets",
    "duplicate_of",
    "rerun_group",
    "notes",
)


def read_json(path):
    """Read metadata without interpreting its embedded paths or commands."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_path(root, value):
    """Normalize local/legacy project paths and reject traversal and escapes."""
    root = Path(root).resolve()
    path = Path(value)
    if ".." in path.parts:
        raise ValueError(f"Parent traversal in data path: {value}")
    if path.is_absolute() and not path.is_relative_to(root):
        marker = "/daiyi_grinding/"
        if marker not in str(path):
            raise ValueError(f"Path outside project: {value}")
        path = Path(str(path).split(marker, 1)[1])
    target = (root / path).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Data path escapes project: {value}")
    return target.relative_to(root).as_posix()


def npz_fields(path):
    """Inspect the ZIP directory only; do not unpickle or decompress arrays."""
    with zipfile.ZipFile(path) as archive:
        return sorted(
            name[:-4] for name in archive.namelist() if name.endswith(".npy")
        )


def distinct(rows, field):
    values = {row[field] for row in rows if row.get(field) is not None}
    return len(values) if values else None


def summarize_records(rows):
    """Count identities at their declared granularity, never by directories."""
    rows = list(rows)
    geometry_ids = {
        identity
        for row in rows
        for identity in row.get("object_geometry_ids", [])
    } | {
        row["defect_geometry_id"]
        for row in rows
        if row.get("defect_geometry_id")
    }
    saved_views = {
        view["path"]
        for row in rows
        for view in row.get("observation_views", [])
    }
    return {
        "records": len(rows),
        "available_records": sum(r["status"] == "available" for r in rows),
        "unique_seed_values": distinct(rows, "seed"),
        **{f"unique_{key}": distinct(rows, key) for key in COUNT_FIELDS},
        "unique_defect_geometry_id": len(geometry_ids)
        if geometry_ids
        else None,
        "saved_station_observation_files": len(saved_views)
        if saved_views
        else None,
        "by_split": dict(Counter(r.get("split") for r in rows)),
        "by_family": dict(Counter(r.get("family") for r in rows)),
        "by_workpiece": dict(Counter(r.get("workpiece_id") for r in rows)),
        "by_case": dict(Counter(r.get("case") for r in rows)),
        "by_status": dict(Counter(r["status"] for r in rows)),
        "by_modality": dict(
            Counter(m for row in rows for m in row["modalities"])
        ),
        "exact_duplicate_records": sum(
            bool(r.get("duplicate_of")) for r in rows
        ),
        "unique_rerun_groups": distinct(rows, "rerun_group"),
    }


class Inventory:
    """Accumulate explicit records and independently check referenced files."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.records = []
        self.collections = {}
        self.assets = {}
        self.manifests = {}
        self.exclusions = []
        self.evidence = {}
        self.sessions = []
        self._field_cache = {}

    def manifest(self, path):
        relative = relative_path(self.root, path)
        full = self.root / relative
        self.manifests[relative] = {
            "path": relative,
            "sha256": sha256(full),
            "bytes": full.stat().st_size,
        }
        self.assets[relative] = {
            "path": relative,
            "exists": True,
            "bytes": full.stat().st_size,
            "expected_sha256": self.manifests[relative]["sha256"],
        }
        return read_json(full)

    def collection(self, name, source, role="baseline", **metadata):
        self.collections[name] = {
            "collection_id": name,
            "source": source,
            "role": role,
            **metadata,
        }
        return name

    def fields(self, path):
        relative = relative_path(self.root, path)
        if relative not in self._field_cache:
            self._field_cache[relative] = npz_fields(self.root / relative)
        return self._field_cache[relative]

    def add(self, collection, identity, assets, modalities, **metadata):
        """Add a record; advertise modalities only when their files exist."""
        paths, missing = {}, []
        expected_hashes = metadata.pop("expected_hashes", {})
        for name, value in assets.items():
            relative = relative_path(self.root, value)
            path = self.root / relative
            paths[name] = relative
            if not path.is_file():
                missing.append(name)
            asset = self.assets.setdefault(
                relative,
                {
                    "path": relative,
                    "exists": path.is_file(),
                    "bytes": path.stat().st_size if path.is_file() else None,
                    "expected_sha256": expected_hashes.get(name),
                },
            )
            expected = expected_hashes.get(name)
            if expected and asset.get("expected_sha256") not in (
                None,
                expected,
            ):
                raise ValueError(f"Conflicting file hash: {relative}")
            if expected:
                asset["expected_sha256"] = expected
        available = sorted(
            key
            for key, requirements in modalities.items()
            if all(
                name in paths and name not in missing for name in requirements
            )
        )
        collection_meta = self.collections[collection]
        status = metadata.pop("status", "partial" if missing else "available")
        row = {
            "record_id": f"{collection}:{identity}",
            "collection_id": collection,
            "source": collection_meta["source"],
            "role": collection_meta["role"],
            "status": status,
            "record_kind": "observation",
            **metadata,
            "assets": paths,
            "modalities": available,
            "missing_assets": missing,
        }
        self.records.append(row)
        return row

    def scan(self):
        """Discover metadata, pruning source snapshots and concurrent outputs."""
        manifests, results, shapes, chips = [], [], [], []
        for base in ("runs", "results"):
            for directory, dirs, files in os.walk(self.root / base):
                for name in sorted(set(dirs) & SKIP.keys()):
                    self.exclusions.append(
                        {
                            "path": relative_path(
                                self.root, Path(directory) / name
                            ),
                            "reason": SKIP[name],
                        }
                    )
                dirs[:] = sorted(d for d in dirs if d not in SKIP)
                # Sample metadata is read through its parent manifest.
                dirs[:] = [d for d in dirs if d not in {"samples", "raw"}]
                folder = Path(directory)
                if "session_state.json" in files:
                    self.sessions.append(folder / "session_state.json")
                if "manifest.json" in files:
                    value = read_json(folder / "manifest.json")
                    if isinstance(value, dict) and "samples" in value:
                        manifests.append(folder / "manifest.json")
                    elif isinstance(value, dict) and "training_chips" in value:
                        chips.append(folder / "manifest.json")
                if "result.json" in files:
                    results.append(folder / "result.json")
                if "sample_manifest.json" in files:
                    shapes.append(folder / "sample_manifest.json")
        return manifests, results, shapes, chips

    def catalogue(self):
        """Return a small catalogue; individual records live in JSONL and CSV."""
        grouped = defaultdict(list)
        for row in self.records:
            grouped[row["collection_id"]].append(row)
        return {
            "schema": SCHEMA,
            "record_count": len(self.records),
            "path_base": "repository_root",
            "records_jsonl": "records.jsonl",
            "records_csv": "records.csv",
            "assets_csv": "assets.csv",
            "scope": {
                "read_only_existing_data": True,
                "mujoco_used": False,
                "models_loaded": False,
                "physical_robot_actions": False,
                "new_company_expansion_excluded": True,
                "physical_force_records": 0,
                "unknown_counts": "null (CSV empty); never inferred from folders",
                "count_policy": (
                    "Collections overlap; do not sum mother/seed/state/view/photo "
                    "counts across collections. Derived/reproduction/fixture rows "
                    "are searchable separately. seed_case is not an independent CAD."
                ),
            },
            "collections": [
                {**value, "counts": summarize_records(grouped[key])}
                for key, value in sorted(self.collections.items())
            ],
            "source_manifests": list(self.manifests.values()),
            "evidence": self.evidence,
        }


def company_cads(inv):
    collection = inv.collection(
        "company_cad",
        "company_supplied_CAD",
        units="m",
        notes="097/021 are CAD identities; no measured defect ground truth.",
    )
    for workpiece in ("097", "021"):
        package = Path(f"config/workpieces/wp_{workpiece}.json")
        if not (inv.root / package).is_file():
            continue
        value = inv.manifest(package)
        assets = {"package": package, "cad": value["cad_path"]}
        inv.add(
            collection,
            workpiece,
            assets,
            {"cad": ["cad"], "protection": ["package"], "grasp": ["package"]},
            record_kind="mother_geometry",
            workpiece_id=workpiece,
            mother_id=f"company-CAD:{workpiece}",
            source_manifest=package.as_posix(),
            units=value["units"],
            coordinate_frame=value["coordinate_frame"],
            cad_sha256=sha256(inv.root / value["cad_path"]),
            protection_status=value["protected_zone_status"],
            notes="Protected zones and grasp setups are simulation declarations.",
        )
    procedural = inv.collection(
        "procedural_cad", "procedural_parametric_casting"
    )
    for package in sorted(
        (inv.root / SCALED / "procedural_cads").glob("wp_*.json")
    ):
        value = inv.manifest(package)
        identity = value["workpiece_id"]
        inv.add(
            procedural,
            identity,
            {"cad": value["mesh_path"], "package": package},
            {"cad": ["cad"]},
            record_kind="mother_geometry",
            workpiece_id=identity,
            mother_id=f"procedural-CAD:{identity}",
            family=value["package_id"],
            units=value["units"],
            source_manifest=relative_path(inv.root, package),
            cad_sha256=sha256(
                inv.root / relative_path(inv.root, value["mesh_path"])
            ),
            notes="Parametric research geometry; not a company workpiece or physical specimen.",
        )


def pipeline_dataset(inv, manifest, value):
    relative = Path(relative_path(inv.root, manifest))
    parent = relative.parent
    if parent == SCALED:
        name, role = "scaled_v2", "baseline"
    elif parent.name == "dataset_097_021_06":
        name, role = "p1_097_021", "baseline"
    elif "real_normal_demo" in parent.parts:
        name, role = "saved_offline_normal_example", "derived"
    else:
        name, role = parent.name, "reproduction"
    collection = inv.collection(
        name,
        "synthetic_CAD_pipeline",
        role,
        manifest=relative.as_posix(),
        notes="All fields are synthetic. Intermediate states are geometric stock proxies, not measured machining.",
    )
    for index, sample in enumerate(value["samples"]):
        folder = parent / sample["directory"]
        meta = inv.manifest(folder / "meta.json")
        workpiece = sample["workpiece_id"]
        seed = sample.get("seed", meta.get("seed"))
        if seed is None:
            raise ValueError(f"Missing explicit sample seed: {folder}")
        instance = sample.get("instance", meta.get("instance", 0))
        nominal = not instance or sample.get("defect_kind") in (None, "normal")
        geometry = (
            None if nominal else f"{name}:{workpiece}:s{seed}:d{instance}"
        )
        state = sample.get("intermediate_state") or "initial"
        assets = {
            "rgb": folder / "rgb.png",
            "arrays": folder / "arrays.npz",
            "metadata": folder / "meta.json",
        }
        fields = inv.fields(assets["arrays"])
        modalities = {"rgb": ["rgb"], "calibration": ["metadata"]}
        for modality, field in {
            "depth": "depth_m",
            "nominal_depth": "depth_nominal_m",
            "semantic": "semantic",
            "instance": "instance",
            "residual": "residual_mm",
            "protection": "protection",
        }.items():
            if field in fields:
                modalities[modality] = ["arrays"]
        if (inv.root / folder / "roots.npz").is_file():
            assets["roots"] = folder / "roots.npz"
            modalities["root"] = ["roots"]
        if sample.get("has_point_cloud", sample.get("point_count", 0) > 0):
            assets["points"] = folder / "points.npz"
            modalities["point_cloud"] = ["points"]
        inv.add(
            collection,
            sample["sample_id"],
            assets,
            modalities,
            workpiece_id=workpiece,
            mother_id=f"{'company' if workpiece in ('097', '021') else 'procedural'}-CAD:{workpiece}",
            seed_case_id=f"{name}:{workpiece}:s{seed}",
            defect_geometry_id=geometry,
            state_id=f"{geometry}:{state}" if geometry else None,
            view_id=sample["sample_id"],
            seed=seed,
            split=sample["split"],
            case=sample.get("defect_kind"),
            state=state,
            sample_kind=sample["sample_kind"],
            rerun_group=f"{value.get('schema', 'pipeline')}:{workpiece}:s{seed}:d{instance}:{state}:{sample['sample_kind']}",
            point_count=sample.get("point_count"),
            units="m",
            coordinate_frame=f"workpiece_{workpiece}",
            source_manifest=relative.as_posix(),
            source_entry=f"samples/{index}",
            asset_fields={"arrays": fields},
            protection_regions=meta.get("provenance", {}).get(
                "protection_regions", []
            ),
            base_scan_group=sample.get("base_scan_group"),
            notes="normal demo source is saved simulation, despite the real_normal_demo directory name."
            if name == "saved_offline_normal_example"
            else None,
        )


def casting_dataset(inv, manifest, value):
    relative = Path(relative_path(inv.root, manifest))
    folder = relative.parent
    if "casting_synthesis_20261120" in folder.parts:
        name = f"casting_research_{folder.name}"
        role = "baseline" if folder.name == "final_01" else "development"
    elif folder.name in {"team_prior_batch_final_02", "synthetic_extension_01"}:
        name, role = folder.name, "baseline"
    elif "scenarios" in folder.parts:
        name, role = "scenario_observation_reproductions", "reproduction"
    else:
        name, role = folder.name, "reproduction"
    collection = inv.collection(name, "synthetic097_casting", role)
    profile = value.get("protocol", {}).get("profile", {})
    profile_key = profile.get("profile", "research_casting_v1")
    for index, sample in enumerate(value["samples"]):
        base = folder / sample["sample_directory"]
        seed, case = sample["seed"], sample["case"]
        for view in sample["views"]:
            number = view["index"]
            observation = base / view["public_observation"]
            label = base / view["private_labels"]
            assets = {"observation": observation, "labels": label}
            modalities = {
                "rgb": ["observation"],
                "depth": ["observation"],
                "calibration": ["observation"],
                "semantic": ["labels"],
                "instance": ["labels"],
                "root": ["labels"],
            }
            # Old postprocessor predictions are inference output, not reference trajectories.
            if (inv.root / base / "paths.json").is_file():
                assets["predicted_paths"] = base / "paths.json"
                modalities["predicted_trajectory"] = ["predicted_paths"]
            inv.add(
                collection,
                f"{folder.as_posix()}:{case}:s{seed}:v{number}",
                assets,
                modalities,
                workpiece_id="097",
                mother_id="company-CAD:097",
                seed_case_id=f"{profile_key}:097:s{seed}:{case}",
                view_id=f"{profile_key}:097:s{seed}:{case}:v{number}",
                seed=seed,
                case=case,
                units="m",
                coordinate_frame="workpiece_097",
                source_manifest=relative.as_posix(),
                source_entry=f"samples/{index}/views/{number}",
                generated_object_count=len(sample.get("objects", [])),
                object_geometry_ids=[
                    f"{profile_key}:s{seed}:{case}:{obj['geom']}"
                    for obj in sample.get("objects", [])
                ],
                state_id=f"{profile_key}:097:s{seed}:{case}:initial",
                notes="Six views share a generated scene; missing root visibility is not a new specimen.",
                rerun_group=f"{profile_key}:097:s{seed}:{case}:v{number}",
            )


def legacy_dataset(inv, manifest, value):
    relative = Path(relative_path(inv.root, manifest))
    parent = relative.parent
    resolution = next(
        (p for p in parent.parts if p.startswith("resolution_")), None
    )
    name = "legacy_cad" + (f"_{resolution}" if resolution else "")
    role = (
        "derived"
        if resolution or parent.name == "development_all_surfaces"
        else "baseline"
    )
    if parent.name == "development_all_surfaces":
        name += "_all_surfaces"
    collection = inv.collection(name, "legacy_synthetic097", role)
    for index, sample in enumerate(value["samples"]):
        seed, case = sample["seed"], sample["case"]
        inv.add(
            collection,
            f"{parent.name}:{case}:s{seed}",
            {
                "observation": sample["observation"],
                "labels": sample["evaluator_truth"],
            },
            {
                "rgb": ["observation"],
                "depth": ["observation"],
                "backprojectable_depth": ["observation"],
                "semantic": ["labels"],
            },
            workpiece_id="097",
            mother_id="company-CAD:097",
            seed=seed,
            case=case,
            split=parent.name,
            seed_case_id=f"legacy-CAD097:{case}:s{seed}",
            view_id=f"{name}:{case}:s{seed}",
            source_manifest=relative.as_posix(),
            source_entry=f"samples/{index}",
            units="m",
            coordinate_frame="workpiece_097",
            rerun_group=f"legacy-CAD097:{case}:s{seed}",
            notes="Resolution rerenders and all-surfaces experiments share seed/case lineage.",
        )


def weldgrind(inv):
    manifest = WELD / "cohort_manifest.json"
    if not (inv.root / manifest).is_file():
        return
    cohort = inv.manifest(manifest)
    info = inv.manifest(WELD / "DATASET_INFO.json")
    declared = {}
    for split in ("train", "val", "test"):
        path = WELD / f"program_inputs/{split}.jsonl"
        for index, line in enumerate(
            (inv.root / path).read_text().splitlines()
        ):
            row = json.loads(line)
            identity = row["sample_id"]
            if identity in declared:
                raise ValueError(f"Duplicate optimizer state: {identity}")
            declared[identity] = (path, index, row)
    collection = inv.collection(
        "weldgrind_public_v1",
        "WeldGrind_Dataset_public_v1",
        provenance="charlesH777/WeldGrind-Dataset@f422bf01fe770718a703ef6d4744cf2b9cea0b81",
        notes=info["raw_scope"],
    )
    omitted = Counter()
    for index, sample in enumerate(cohort["samples"]):
        identity = sample["sample_id"]
        source, line, program = declared[identity]
        assets = {"program": WELD / "program_inputs" / program["npz"]}
        expected_hashes = {}
        for kind, fingerprint in sample["source_fingerprints"].items():
            assets[kind] = WELD / sample["source_root"] / fingerprint["path"]
            expected_hashes[kind] = fingerprint["sha256"]
        assets["sam_prediction"] = WELD / "sam/predictions" / f"{identity}.npz"
        program_fields = inv.fields(assets["program"])
        if not {"points", "trajectory"}.issubset(program_fields):
            raise ValueError(
                f"Incomplete WeldGrind program bundle: {assets['program']}"
            )
        trajectory_meta = read_json(inv.root / assets["trajectory_meta"])
        modalities = {
            "rgb": ["rgb"],
            "depth": ["depth"],
            "calibration": ["camera"],
            "point_cloud": ["program"],
            "roi_prediction": ["sam_prediction"],
            "trajectory": ["program", "trajectory_world", "trajectory_meta"],
            "state": ["program", "asset_metadata"],
            "defect_metadata": ["asset_metadata"],
        }
        if trajectory_meta.get("tool"):
            modalities["tool"] = ["trajectory_meta"]
        unavailable = {}
        for kind, path in sample["paths"].items():
            candidate = WELD / sample["source_root"] / path
            if not (inv.root / candidate).is_file():
                omitted[kind] += 1
                unavailable[kind] = candidate.as_posix()
        inv.add(
            collection,
            identity,
            assets,
            modalities,
            record_kind="training_state",
            workpiece_id=sample["base_id"],
            mother_id=f"weldgrind:{sample['cohort']}:{sample['base_id']}",
            family=sample["shape"],
            state_id=f"weldgrind:{identity}",
            view_id=f"weldgrind:{identity}:camera",
            state=sample["state_name"],
            split=program["optimizer_split"],
            source_split=sample["source_split"],
            cohort=sample["cohort"],
            units="mm",
            coordinate_frame="world",
            source_manifest=manifest.as_posix(),
            source_entry=f"samples/{index}",
            training_manifest=source.as_posix(),
            training_line=line + 1,
            unpublished_original_paths=unavailable,
            expected_hashes=expected_hashes,
            asset_fields={"program": program_fields},
            tool_model=trajectory_meta.get("tool"),
            notes="points are predicted-ROI/noisy-RGBD backprojections; trajectory is surface contact reference, not robot TCP. Old val/test are optimizer train replay. No raw 3D GT mesh in this release.",
        )
    if set(declared) != {s["sample_id"] for s in cohort["samples"]}:
        raise ValueError("Optimizer and cohort state identities differ")
    file_manifest = WELD / "FILES.sha256.tsv"
    package_files = []
    for line in (inv.root / file_manifest).read_text().splitlines():
        digest, size, relative = line.split("\t", 2)
        file = WELD / relative
        actual = inv.root / file
        inv.assets[file.as_posix()] = {
            "path": file.as_posix(),
            "exists": actual.is_file(),
            "bytes": actual.stat().st_size if actual.is_file() else None,
            "expected_bytes": int(size),
            "expected_sha256": digest,
        }
        package_files.append(
            actual.is_file() and actual.stat().st_size == int(size)
        )
    inv.evidence["weldgrind"] = {
        "package_files_listed": len(package_files),
        "package_files_exist_and_size_match": sum(package_files),
        "hash_verification": "Historical local_verification.json says all hashes passed; this build rechecks existence/length. Use audit --hashes for current full SHA256.",
        "historical_verification": "external/datasets/weldgrind_public_v1/local_verification.json",
        "intentionally_unpublished_original_path_counts": dict(omitted),
        "raw_scope": info["raw_scope"],
    }


def photographs(inv):
    folder = Path("runs/defect_study_20261118/external_samples/ssal")
    manifest = folder / "acquisition.json"
    if (inv.root / manifest).is_file():
        value = inv.manifest(manifest)
        collection = inv.collection(
            "ssal_real_rgb",
            "SSAL_real_injection_molded_plastic",
            license="CC0-1.0 (repository LICENSE)",
            notes="8 images, not 8 confirmed independent objects; historical 4/4 split is by filename only.",
        )
        files = {
            relative_path(inv.root, entry["file"]): entry
            for entry in value["files"]
        }
        for relative, entry in sorted(files.items()):
            image = Path(relative)
            if image.suffix.lower() != ".jpg":
                continue
            label = folder / "labels" / f"{image.stem}.png"
            label_entry = files.get(label.as_posix(), {})
            inv.add(
                collection,
                image.stem,
                {"rgb": image, "labels": label},
                {"rgb": ["rgb"], "semantic": ["labels"]},
                record_kind="real_photo",
                photo_id=f"ssal:{image.stem}",
                view_id=f"ssal:{image.stem}",
                source_manifest=manifest.as_posix(),
                expected_hashes={
                    "rgb": entry["sha256"],
                    "labels": label_entry.get("sha256"),
                },
                notes="Binary author pixel labels; no depth, scale, registered CAD or physical specimen split.",
            )
    if not (inv.root / PHOTO_DOC).is_file():
        return
    text = (inv.root / PHOTO_DOC).read_text()
    collection = inv.collection(
        "company_three_sample_photos",
        "company_sample_overview_20261019",
        notes="3 documented sample groups, 10 RGB photos; no same-object labelled point cloud or measured CAD.",
    )
    for part, section in re.findall(
        r"# 工件(\d)\n(.*?)(?=\n# |\Z)", text, re.S
    ):
        for path in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", section):
            relative = PHOTO_DOC.parent / path
            inv.add(
                collection,
                Path(path).stem,
                {"rgb": relative},
                {"rgb": ["rgb"]},
                record_kind="real_photo",
                workpiece_id=f"sample{part}",
                specimen_group_id=f"company-photo-sample{part}",
                photo_id=f"company:{Path(path).stem}",
                view_id=f"company:{Path(path).stem}",
                source_manifest=PHOTO_DOC.as_posix(),
                notes="Approximate dimensions and photo descriptions only; no pixel defect labels or metrology.",
            )


def shapes(inv, manifests):
    for manifest in manifests:
        relative = Path(relative_path(inv.root, manifest))
        if "shape_sampling_20261202" not in relative.parts:
            continue
        value = inv.manifest(manifest)
        if not isinstance(value, list):
            continue
        role = (
            "baseline"
            if relative.parent.name == "evaluation_02"
            else "reproduction"
        )
        collection = inv.collection(
            f"shape40_{relative.parent.name}",
            "synthetic_097_same_root",
            role,
            notes="40 newly generated shapes on one root; not Yang's unavailable original 40 attachments.",
        )
        for index, sample in enumerate(value):
            seed = sample["seed"]
            array = relative.parent / f"samples/seed{seed}.npz"
            inv.add(
                collection,
                sample["sample_id"],
                {
                    "geometry": array,
                    "sections": relative.parent
                    / f"samples/seed{seed}_sections.json",
                },
                {
                    "point_cloud": ["geometry"],
                    "defect_mesh": ["geometry"],
                    "root": ["geometry"],
                },
                record_kind="defect_geometry",
                workpiece_id="097",
                mother_id="company-CAD:097",
                seed_case_id=f"shape40:s{seed}",
                defect_geometry_id=f"shape40:s{seed}",
                seed=seed,
                family=sample["morphology"],
                units="m",
                coordinate_frame="workpiece_097",
                source_manifest=relative.as_posix(),
                source_entry=str(index),
                rerun_group=f"shape40:s{seed}",
                same_root_sha256=sample["same_root_sha256"],
            )


def coupons_and_chips(inv, chip_manifests):
    manifest = Path("runs/defect_study_20261118/coupon_dataset/index.json")
    if (inv.root / manifest).is_file():
        collection = inv.collection("legacy_coupon", "synthetic_planar_coupon")
        for index, sample in enumerate(inv.manifest(manifest)):
            folder = manifest.parent.parent / sample["sample"]
            inv.add(
                collection,
                sample["id"],
                {
                    "observation": folder / "observation.npz",
                    "labels": folder / "truth.npz",
                },
                {
                    "rgb": ["observation"],
                    "depth": ["observation"],
                    "backprojectable_depth": ["observation"],
                    "semantic": ["labels"],
                },
                seed_case_id=f"coupon:s{sample['seed']}:{sample['case']}",
                view_id=f"coupon:{sample['id']}",
                case=sample["case"],
                seed=sample["seed"],
                split=sample["split"],
                units="m",
                source_manifest=manifest.as_posix(),
                source_entry=str(index),
                expected_hashes={
                    "observation": sample["observation_sha256"],
                    "labels": sample["truth_sha256"],
                },
                notes="Analytic plane, not an independent company CAD or physical casting.",
            )
    for manifest in chip_manifests:
        relative = Path(relative_path(inv.root, manifest))
        value = inv.manifest(relative)
        collection = inv.collection(
            "training_chips_v1",
            "synthetic097_training_crops",
            "derived",
            notes="Cropped features reuse existing RGB-D views; do not add to view/CAD totals.",
        )
        for index, sample in enumerate(value["training_chips"]):
            inv.add(
                collection,
                str(index),
                {key: sample[key] for key in ("x", "y", "public", "labels")},
                {"features": ["x"], "semantic": ["y"]},
                record_kind="training_crop",
                workpiece_id="097",
                mother_id="company-CAD:097",
                seed_case_id=f"team_prior_20261121:097:s{sample['seed']}:{sample['case']}",
                view_id=f"team_prior_20261121:097:s{sample['seed']}:{sample['case']}:v{sample['view']}",
                source_manifest=relative.as_posix(),
                source_entry=f"training_chips/{index}",
                seed=sample["seed"],
                case=sample["case"],
                crop_row=sample["row"],
                crop_col=sample["col"],
            )


def history(inv, results):
    collection = inv.collection(
        "historical_station_runs",
        "saved_workstation_simulation",
        notes="Run records are not independent workpieces. Completion, motion gate and observational release are separate fields. Simulation force is not physical force.",
    )
    fixture = inv.collection(
        "historical_fixtures", "test_fixture_or_mock", "fixture"
    )
    metadata_only = inv.collection(
        "historical_station_metadata_only",
        "saved_workstation_metadata",
        "metadata_only",
        notes="Saved results/plans without local observations; no claim of a usable observation dataset.",
    )
    other = inv.collection(
        "legacy_other_runs",
        "legacy_simulation_other_or_unidentified",
        "legacy",
        notes="Saved observations from earlier FR5/coupon runs or unidentified cases; not counted as company main-station CAD runs.",
    )
    content_ids = {}
    for manifest in sorted(results):
        value = read_json(manifest)
        parent = manifest.parent
        is_station = value.get("scene") == "workstation"
        has_views = any(parent.glob("*observation.npz"))
        if not is_station and not has_views:
            continue
        relative = Path(relative_path(inv.root, manifest))
        workpiece = value.get("cad_workpiece")
        identity_source = "result.cad_workpiece" if workpiece else None
        if not workpiece and value.get("source_episode"):
            source = (
                inv.root
                / relative_path(inv.root, value["source_episode"])
                / "result.json"
            )
            if source.is_file():
                reference = read_json(source)
                workpiece = reference.get("cad_workpiece")
                value = {**reference, **value}
                identity_source = (
                    "source_episode.result.cad_workpiece" if workpiece else None
                )
        scene = parent / "scene.xml"
        if scene.is_file():
            declared = {
                match.group(1)
                for body in ET.parse(scene).getroot().iter("body")
                if (
                    match := re.fullmatch(
                        r"workpiece_(\d{3})", body.get("name", "")
                    )
                )
            }
            if len(declared) == 1:
                scene_identity = next(iter(declared))
                if workpiece and workpiece != scene_identity:
                    raise ValueError(
                        f"CAD identity differs between result and saved scene: {manifest}"
                    )
                if not workpiece:
                    workpiece, identity_source = (
                        scene_identity,
                        "saved_scene.body_name",
                    )
        synthetic_fixture = (value.get("workpiece_profile") or {}).get(
            "sha256"
        ) == "synthetic-profile" or "mujoco_fixture" in relative.parts
        selected = (
            fixture
            if synthetic_fixture
            else collection
            if has_views and (is_station or workpiece in {"097", "021"})
            else other
            if has_views
            else metadata_only
        )
        assets = {"result": relative}
        for name in (
            "config.json",
            "paths.json",
            "motion_commands.json",
            "components.json",
            "execution.csv",
            "execution.json",
            "views.json",
            "after_views.json",
            "replay.json",
            "preflight.json",
            "status.json",
            "interruption.json",
            "pointcloud.json",
            "scene.xml",
        ):
            if (parent / name).is_file():
                assets[name.removesuffix(".json").removesuffix(".csv")] = (
                    relative.parent / name
                )
        modalities = {}
        if "paths" in assets:
            modalities["predicted_trajectory"] = ["paths"]
        if "motion_commands" in assets:
            modalities["joint_trajectory"] = ["motion_commands"]
        if "components" in assets:
            modalities["tool"] = ["components"]
        if "replay" in assets:
            modalities["state"] = ["replay"]
        if "pointcloud" in assets:
            modalities["point_cloud"] = ["pointcloud"]
        execution_csvs = sorted(parent.glob("*execution.csv"))
        for index, path in enumerate(execution_csvs):
            assets[f"execution_csv_{index}"] = path
        if execution_csvs:
            with execution_csvs[0].open() as stream:
                columns = stream.readline().strip().split(",")
            if "tool_force_n" in columns:
                modalities["simulated_force"] = ["execution_csv_0"]
        views, states = [], set()
        for path in sorted(parent.glob("*observation.npz")):
            match = re.fullmatch(r"(.*?)view_(\d+)_observation\.npz", path.name)
            if match:
                state = match.group(1).rstrip("_") or "before"
                states.add(state)
                views.append(
                    {
                        "state": state,
                        "view": int(match.group(2)),
                        "path": relative_path(inv.root, path),
                    }
                )
            else:
                states.add("before")
                views.append(
                    {
                        "state": "before",
                        "view": None,
                        "path": relative_path(inv.root, path),
                    }
                )
            key = f"observation_{len(views) - 1}"
            assets[key] = path
            modalities.update(
                {m: [key] for m in ("rgb", "depth", "backprojectable_depth")}
            )
        status = (
            read_json(parent / "status.json")
            if (parent / "status.json").is_file()
            else {}
        )
        interrupted = (parent / "interruption.json").is_file() or status.get(
            "stage"
        ) in {"interrupted", "cancelled", "error"}
        seed, case = value.get("seed"), value.get("case")
        group = (
            f"station:{workpiece}:{value.get('casting_profile')}:{case}:s{seed}"
            if seed is not None
            else None
        )
        content = sha256(manifest)
        row = inv.add(
            selected,
            relative.parent.as_posix(),
            assets,
            modalities,
            status="fixture"
            if synthetic_fixture
            else "interrupted"
            if interrupted
            else "available"
            if has_views
            else "partial",
            record_kind="station_run",
            workpiece_id=workpiece,
            workpiece_identity_source=identity_source,
            mother_id=f"company-CAD:{workpiece}" if workpiece else None,
            seed_case_id=group,
            rerun_group=group,
            seed=seed,
            case=case,
            units="m",
            coordinate_frame=value.get("coordinate_frame"),
            source_manifest=relative.as_posix(),
            task_status=value.get("task_status", status.get("task_status")),
            motion_gate_passed=value.get("motion_gate_passed"),
            observational_release=value.get("observational_release"),
            legacy_goal_complete=value.get("goal_complete"),
            material_removal_simulated=value.get("material_removal_simulated"),
            force_control_validated=value.get("force_control_validated"),
            observation_views=views,
            saved_view_count=len(views),
            saved_state_groups=sorted(states),
            exact_result_sha256=content,
            duplicate_of=content_ids.get(content),
            notes="Exact duplicate identifies the result JSON only; rerun_group groups provenance, not equal geometry or independent samples.",
        )
        content_ids.setdefault(content, row["record_id"])


def archives_and_missing(inv):
    collection = inv.collection(
        "archived_resources", "local_archive", "archive"
    )
    for folder in ("attachments", ".", "assets/cad/robot"):
        for path in sorted((inv.root / folder).glob("*.zip")):
            with zipfile.ZipFile(path) as archive:
                members = [
                    entry for entry in archive.infolist() if not entry.is_dir()
                ]
            suffixes = Counter(Path(e.filename).suffix.lower() for e in members)
            relative = relative_path(inv.root, path)
            inv.add(
                collection,
                path.stem,
                {"archive": path},
                {"archive": ["archive"]},
                record_kind="archive",
                archive_members=len(members),
                archive_suffixes=dict(suffixes),
                source_manifest=relative,
                notes="Archive member/file counts do not establish independent workpieces. opencamlib is source code; PCL is generic point-cloud reference data.",
            )
    missing = inv.collection(
        "documented_unavailable", "local_document_evidence", "document_only"
    )
    declarations = [
        (
            "yang_original_40",
            "097",
            "docs/shape_sampling_20261202.md",
            "Yang's original 40 sample attachments were not obtained; shape40 is a separate new synthetic reproduction.",
        ),
        (
            "unknown_originPointCloud",
            None,
            "docs/team_data_reuse_20261121.md",
            "originPointCloud.pcd SHA256 01aa4c4a02ec347d7e21dca434bde26d3bcaf39ea85f9ad5bbe4dbc2e9f2cbde is documented, but original PCD and specimen/CAD identity are unavailable.",
        ),
        (
            "EC06_formal",
            "EC06",
            "docs/simulation_optimization_20261202.md",
            "1002101xec06_v3.STEP and original timestamped route not obtained. Source report warning count 102/1756 is not a local trajectory.",
        ),
        (
            "ED01A_formal",
            "ED01A",
            "docs/simulation_optimization_20261202.md",
            "1002142-ed01a.STEP and original route not obtained; EC01A in root-localization meeting is a different written identifier, not an alias established here.",
        ),
        (
            "public_not_downloaded",
            None,
            "docs/defect_sources_20261118.md",
            "3D-ADAM, CSDD, Kaggle casting and MVTec 3D-AD were researched, not downloaded in the existing collection.",
        ),
    ]
    for identity, workpiece, document, note in declarations:
        if (inv.root / document).is_file():
            inv.add(
                missing,
                identity,
                {"document": document},
                {},
                record_kind="documented_missing",
                status="documented_missing",
                workpiece_id=workpiece,
                source_manifest=document,
                notes=note,
            )
    for basename in ("ec06_ed01a_proxy_02", "ec06_rack_03"):
        folder = EXPERIMENT / "tool_clearance_20261202" / basename
        manifest = folder / "scenes.json"
        if not (inv.root / manifest).is_file():
            continue
        value = inv.manifest(manifest)
        name = inv.collection(
            f"engine_proxy_{basename}",
            "dimensioned_local_engine_proxy",
            "proxy",
        )
        for identity, scene in value.items():
            inv.add(
                name,
                identity,
                {
                    "scenes": manifest,
                    "sweeps": folder / "sweeps.json.gz",
                    "samples": folder / "samples.csv.gz",
                },
                {
                    "proxy_geometry": ["scenes"],
                    "tool": ["scenes"],
                    "proxy_trajectory": ["sweeps"],
                },
                record_kind="proxy_scene",
                workpiece_id="ED01A"
                if identity.startswith("ED01A")
                else "EC06",
                source_manifest=manifest.as_posix(),
                source_entry=identity,
                units="mm",
                coordinate_frame=scene.get("frame"),
                notes="Scene/route variants share two proxy assemblies; no formal CAD, RGB-D, measured force or same-specimen ground truth.",
            )


def training_memberships(inv):
    path = Path("runs/learned_grinding_20261121/training_01/split_index.json")
    if not (inv.root / path).is_file():
        return
    value = inv.manifest(path)
    observation_index = {
        row["assets"]["observation"]: row
        for row in inv.records
        if "observation" in row["assets"]
    }
    counts, unresolved = {}, []
    for split, samples in value["splits"].items():
        counts[split] = len(samples)
        for sample in samples:
            key = relative_path(inv.root, sample["public"])
            if key in observation_index:
                observation_index[key]["training_v1_split"] = split
            else:
                unresolved.append(key)
    inv.evidence["training_v1_membership"] = {
        "manifest": path.as_posix(),
        "counts": counts,
        "unresolved_observation_paths": unresolved,
        "new_data_added": 0,
        "notes": "Membership index reuses team_prior84 and synthetic_extension336 existing views.",
    }


def saved_taught_scans(inv):
    """Index existing taught observations and session scans without resuming."""
    base = EXPERIMENT / "taught_scan_20261202"
    collection = inv.collection(
        "existing_taught_and_session_views",
        "saved_station_acquisition_simulation",
        "derived",
        notes="Existing virtual taught poses and session scans; shared CAD/seed/state, not physical acquisition or new workpieces. Analysis views may derive from captured RGB-D.",
    )
    sources = []
    for manifest in sorted((inv.root / base).glob("*/manifest.json")):
        value = inv.manifest(manifest)
        if "observations" in value and "program" in value:
            sources.append((manifest, manifest.parent, value, value))
    for session in sorted(inv.sessions):
        state = inv.manifest(session)
        for scan in sorted(session.parent.glob("scans/*/scan.json")):
            sources.append(
                (scan, session.parent, inv.manifest(scan), state["config"])
            )
    for manifest, path_base, value, identity in sources:
        workpiece, seed, case = (
            identity["workpiece_id"],
            identity["seed"],
            identity["case"],
        )
        relative = relative_path(inv.root, manifest)
        for index, observation in enumerate(value["observations"]):
            path = path_base / observation
            fields = inv.fields(path)
            modalities = {
                "rgb": ["observation"],
                "depth": ["observation"],
                "calibration": ["observation"],
                "backprojectable_depth": ["observation"],
            }
            if "actual_q" in fields:
                modalities["joint_state"] = ["observation"]
            if value.get("program"):
                modalities["taught_joint_waypoints"] = ["metadata"]
            row = inv.add(
                collection,
                f"{relative}:{index}",
                {"observation": path, "metadata": manifest},
                modalities,
                workpiece_id=workpiece,
                mother_id=f"company-CAD:{workpiece}",
                seed=seed,
                case=case,
                seed_case_id=f"taught:{workpiece}:s{seed}:{case}",
                view_id=relative_path(inv.root, path),
                source_manifest=relative,
                source_entry=f"observations/{index}",
                units="m",
                coordinate_frame=f"workpiece_{workpiece}",
                rerun_group=f"taught:{workpiece}:s{seed}:{case}:v{index}",
                asset_fields={"observation": fields},
                observational_release=value.get("perception", {}).get(
                    "observational_release"
                ),
                notes="Saved virtual observation. Joint pose samples are not a full executable trajectory. No session actions were issued.",
            )
            row["record_kind"] = "taught_scan_view"


def build_inventory(root=project.ROOT):
    """Recompute the catalogue from explicit manifests and saved run evidence."""
    inv = Inventory(root)
    manifests, results, shape_manifests, chip_manifests = inv.scan()
    company_cads(inv)
    for manifest in manifests:
        value = inv.manifest(manifest)
        if value.get("schema") in {
            "daiyi-dataset-pipeline-v1",
            "daiyi-scaled-dataset-v2",
        }:
            pipeline_dataset(inv, manifest, value)
        elif value["samples"] and "views" in value["samples"][0]:
            casting_dataset(inv, manifest, value)
        elif value["samples"] and "observation" in value["samples"][0]:
            legacy_dataset(inv, manifest, value)
        else:
            inv.exclusions.append(
                {
                    "path": relative_path(inv.root, manifest),
                    "reason": "unrecognized_manifest_schema",
                }
            )
    weldgrind(inv)
    photographs(inv)
    shapes(inv, shape_manifests)
    coupons_and_chips(inv, chip_manifests)
    history(inv, results)
    archives_and_missing(inv)
    training_memberships(inv)
    saved_taught_scans(inv)
    identities = [row["record_id"] for row in inv.records]
    if len(set(identities)) != len(identities):
        duplicates = [
            key for key, count in Counter(identities).items() if count > 1
        ]
        raise ValueError(f"Duplicate record identities: {duplicates[:5]}")
    return inv


def audit_assets(root, assets, hashes=False):
    """Recheck all selected manifest assets, optionally their declared hashes."""
    failures, checked_hashes = [], 0
    for asset in assets:
        path = Path(root) / relative_path(root, asset["path"])
        if not path.is_file():
            failures.append({"path": asset["path"], "reason": "missing"})
        elif asset.get(
            "expected_bytes"
        ) is not None and path.stat().st_size != int(asset["expected_bytes"]):
            failures.append({"path": asset["path"], "reason": "size_mismatch"})
        elif hashes and asset.get("expected_sha256"):
            checked_hashes += 1
            if sha256(path) != asset["expected_sha256"]:
                failures.append(
                    {"path": asset["path"], "reason": "sha256_mismatch"}
                )
    return {
        "assets_checked": len(assets),
        "hashes_checked": checked_hashes,
        "passed": not failures,
        "failures": failures,
    }


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(
                        value, ensure_ascii=False, separators=(",", ":")
                    )
                    if isinstance(value, (dict, list))
                    else value
                    for key, value in row.items()
                }
            )


def write_inventory(inv, output):
    """Write only to a new or empty output directory, preserving old evidence."""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Catalogue output must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    catalogue = inv.catalogue()
    with (output / "records.jsonl").open("w", encoding="utf-8") as stream:
        for row in inv.records:
            stream.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )
    write_csv(output / "records.csv", inv.records, CSV_FIELDS)
    assets = sorted(inv.assets.values(), key=lambda row: row["path"])
    write_csv(
        output / "assets.csv",
        assets,
        ("path", "exists", "bytes", "expected_bytes", "expected_sha256"),
    )
    (output / "exclusions.json").write_text(
        json.dumps(inv.exclusions, ensure_ascii=False, indent=2) + "\n"
    )
    report = audit_assets(inv.root, assets)
    baseline_paths = {
        path
        for row in inv.records
        if row["role"] == "baseline"
        for path in row["assets"].values()
    }
    report["baseline"] = audit_assets(
        inv.root, [asset for asset in assets if asset["path"] in baseline_paths]
    )
    report["nonbaseline_path_failures"] = [
        failure
        for failure in report["failures"]
        if failure["path"] not in baseline_paths
    ]
    (output / "audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    catalogue["records_sha256"] = sha256(output / "records.jsonl")
    catalogue["generator_sha256"] = sha256(Path(__file__))
    # The index is the completion marker. Interrupted writes stay inspectable
    # without advertising an incomplete record stream as a finished catalogue.
    (output / "catalog.json").write_text(
        json.dumps(catalogue, ensure_ascii=False, indent=2) + "\n"
    )
    return report


def load_records(catalogue):
    """Load catalogue records without loading observations or supervision."""
    path = Path(catalogue)
    if path.is_dir():
        path /= "catalog.json"
    metadata = read_json(path)
    if metadata["schema"] != SCHEMA:
        raise ValueError("Unsupported company inventory schema")
    record_path = path.parent / metadata["records_jsonl"]
    return [
        json.loads(line)
        for line in record_path.read_text().splitlines()
        if line
    ]


def select_records(
    rows,
    *,
    workpiece=None,
    source=None,
    collection=None,
    modalities=(),
    role="baseline",
    status="available",
    split=None,
    record_id=None,
):
    """Select real records by identity and required *available* modalities."""
    return [
        row
        for row in rows
        if (workpiece is None or row.get("workpiece_id") == workpiece)
        and (source is None or row["source"] == source)
        and (collection is None or row["collection_id"] == collection)
        and (role == "any" or row["role"] == role)
        and (status == "any" or row["status"] == status)
        and (split is None or row.get("split") == split)
        and (record_id is None or row["record_id"] == record_id)
        and set(modalities).issubset(row["modalities"])
    ]


def load_observation(record, root=project.ROOT):
    """Load only observable inputs from one record, with no truth/trajectory.

    This intentionally selects named fields from mixed training bundles.
    Point clouds from ``program`` are predicted-ROI RGB-D backprojections.
    History records return the first saved view; ``observation_views`` gives
    every before/after view for callers needing a complete sequence.
    """
    import numpy as np

    assets = record["assets"]
    allowed = {
        "arrays": ("depth_m", "depth_nominal_m"),
        "program": (
            "points",
            "roi_mask",
            "point_uv",
            "intrinsics",
            "camera_from_world",
            "pixel_center_offset",
        ),
        "points": ("points_m",),
        "observation": (
            "rgb",
            "depth",
            "reference_depth",
            "K",
            "T_workpiece_camera",
            "T_world_camera",
            "encoder_angle_deg",
        ),
        "observation_0": (
            "rgb",
            "depth",
            "reference_depth",
            "K",
            "T_workpiece_camera",
            "T_world_camera",
            "encoder_angle_deg",
        ),
    }
    loaded = {}
    for key, fields in allowed.items():
        if key not in assets or key in record["missing_assets"]:
            continue
        with np.load(
            Path(root) / relative_path(root, assets[key]), allow_pickle=False
        ) as bundle:
            loaded.update(
                {
                    field: bundle[field]
                    for field in fields
                    if field in bundle.files
                }
            )
    if "rgb" in assets and "rgb" not in record["missing_assets"]:
        from PIL import Image

        with Image.open(
            Path(root) / relative_path(root, assets["rgb"])
        ) as picture:
            loaded["rgb"] = np.asarray(picture.convert("RGB"))
    if not loaded:
        raise ValueError(
            f"Record has no supported observation bundle: {record['record_id']}"
        )
    return loaded


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=project.ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser(
        "build", help="read existing data and write a new catalogue"
    )
    build.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    query = sub.add_parser(
        "query", help="list records with available modalities"
    )
    query.add_argument("--catalog", type=Path, default=DEFAULT_OUTPUT)
    query.add_argument("--workpiece")
    query.add_argument("--source")
    query.add_argument("--collection")
    query.add_argument("--split")
    query.add_argument("--record-id")
    query.add_argument("--modality", action="append", default=[])
    query.add_argument("--role", default="baseline")
    query.add_argument("--status", default="available")
    query.add_argument("--limit", type=int, default=10)
    query.add_argument("--json", action="store_true")
    audit = sub.add_parser(
        "audit", help="recheck listed files; --hashes verifies declared SHA256"
    )
    audit.add_argument("--catalog", type=Path, default=DEFAULT_OUTPUT)
    audit.add_argument("--hashes", action="store_true")
    audit.add_argument("--role", default="any")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.command == "build":
        output = (
            args.output if args.output.is_absolute() else root / args.output
        )
        if output.exists() and any(output.iterdir()):
            parser.error(f"Catalogue output must be empty: {output}")
        inv = build_inventory(root)
        report = write_inventory(inv, output)
        print(
            json.dumps(
                {"output": str(output), "records": len(inv.records), **report},
                ensure_ascii=False,
            )
        )
        return 0 if report["passed"] else 1
    catalogue = (
        args.catalog if args.catalog.is_absolute() else root / args.catalog
    )
    if args.command == "audit":
        folder = catalogue if catalogue.is_dir() else catalogue.parent
        with (folder / "assets.csv").open() as stream:
            assets = list(csv.DictReader(stream))
        for asset in assets:
            asset["expected_bytes"] = (
                int(asset["expected_bytes"])
                if asset["expected_bytes"]
                else None
            )
        if args.role != "any":
            paths = {
                path
                for row in load_records(catalogue)
                if row["role"] == args.role
                for path in row["assets"].values()
            }
            assets = [asset for asset in assets if asset["path"] in paths]
        report = audit_assets(root, assets, args.hashes)
        print(json.dumps(report, ensure_ascii=False))
        return 0 if report["passed"] else 1
    rows = select_records(
        load_records(catalogue),
        workpiece=args.workpiece,
        source=args.source,
        collection=args.collection,
        modalities=args.modality,
        role=args.role,
        status=args.status,
        split=args.split,
        record_id=args.record_id,
    )
    if args.json:
        print(
            json.dumps(
                {"matched": len(rows), "records": rows[: args.limit]},
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(f"matched={len(rows)}")
        for row in rows[: args.limit]:
            print(f"{row['record_id']}\t{','.join(row['modalities'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
