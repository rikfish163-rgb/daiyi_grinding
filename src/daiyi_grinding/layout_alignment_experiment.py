"""Independent STEP, landmark and ESTUN camera alignment experiment.

The supplied CAD and existing default assets are read only. New scene copies,
synthetic controls and original numerical results belong to a new run directory.
The CAD fit and simulated image calibration are never physical measurements.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import itertools
import json
import os
import re
import shutil
import time
import xml.etree.ElementTree as ET
import zipfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np

from . import project
from .layout_alignment import (
    LANDMARK_SCHEMA,
    apply_transform,
    check_alignment,
    fit_landmarks,
    motion_excitation,
    residuals,
    rigid_matrix,
)

RUN_ROOT = (
    project.RUNS / "enterprise_offline_20261123/layout_alignment_20261202"
)
DEFAULT_OUTPUT = RUN_ROOT / "verification_01"
ASSETS = project.ROOT / "assets/ier220_workstation"
IMPORTER = project.ROOT / "scripts/import_ier220_to_mujoco.py"
LOCK = project.RUNS / "enterprise_offline_20261123/mujoco.lock"


def _write(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _importer():
    spec = importlib.util.spec_from_file_location(
        "layout_cad_importer", IMPORTER
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rigid_from_mm_affine(matrix):
    rigid = np.asarray(matrix, dtype=float).copy()
    rigid[:3, :3] /= 0.001
    return rigid_matrix(rigid)


def _bounds_transform(bounds, matrix):
    """Transform bounds only for the importer's signed axis permutations."""
    matrix = np.asarray(matrix)
    rotation = matrix[:3, :3] / 0.001
    absolute = np.abs(rotation)
    if (
        not np.allclose(absolute.sum(axis=0), 1, atol=1e-8)
        or not np.allclose(absolute.sum(axis=1), 1, atol=1e-8)
        or not np.allclose(absolute, np.round(absolute), atol=1e-8)
    ):
        raise ValueError("bounds_require_importer_axis_permutation")
    corners = np.array(list(itertools.product(*np.asarray(bounds).T)))
    points = corners @ matrix[:3, :3].T + matrix[:3, 3]
    return np.array([points.min(axis=0), points.max(axis=0)])


def _union(bounds):
    bounds = np.asarray(bounds)
    return np.array([bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)])


def _shape_geometry(shape):
    from OCP.Bnd import Bnd_Box
    from OCP.BRep import BRep_Tool
    from OCP.BRepBndLib import BRepBndLib
    from OCP.TopAbs import TopAbs_VERTEX
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    if box.IsVoid():
        raise ValueError("step_leaf_has_no_geometry")
    points = []
    vertices = TopExp_Explorer(shape, TopAbs_VERTEX)
    while vertices.More():
        point = BRep_Tool.Pnt_s(TopoDS.Vertex(vertices.Current()))
        points.append([point.X(), point.Y(), point.Z()])
        vertices.Next()
    if not points:
        raise ValueError("step_leaf_has_no_vertices")
    lower, upper = box.CornerMin(), box.CornerMax()
    bounds = np.array(
        [
            [lower.X(), lower.Y(), lower.Z()],
            [upper.X(), upper.Y(), upper.Z()],
        ]
    )
    return bounds, np.unique(points, axis=0)


def _leaves(importer, shape_tool, label, parent, names=()):
    """Follow the same XCAF occurrences as the existing STEP exporter."""
    name = importer.get_name(label)
    if shape_tool.IsReference_s(label):
        target = importer.TDF_Label()
        shape_tool.GetReferredShape_s(label, target)
        placement = parent.Multiplied(shape_tool.GetLocation_s(label))
    else:
        target, placement = label, parent
    children = importer.Sequence_TDF_Label()
    shape_tool.GetComponents_s(target, children)
    path = (*names, name or importer.get_name(target))
    if children.Length():
        for index in range(1, children.Length() + 1):
            yield from _leaves(
                importer, shape_tool, children.Value(index), placement, path
            )
    else:
        shape = shape_tool.GetShape_s(target)
        if not shape.IsNull():
            yield shape.Moved(placement), "/".join(path)


def _surface_leaves(importer, shape_tool, label, parent, source, excluded):
    """Record non-surface occurrences that the existing STL exporter omits."""
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX
    from OCP.TopExp import TopExp_Explorer

    for shape, path in _leaves(importer, shape_tool, label, parent):
        if not TopExp_Explorer(shape, TopAbs_FACE).More():
            topology = {}
            for kind, name in (
                (TopAbs_EDGE, "edge_occurrences"),
                (TopAbs_VERTEX, "vertex_occurrences"),
            ):
                explorer = TopExp_Explorer(shape, kind)
                count = 0
                while explorer.More():
                    count += 1
                    explorer.Next()
                topology[name] = count
            excluded.append(
                {
                    "source": str(source),
                    "path": path,
                    "shape_type": str(shape.ShapeType()),
                    "face_occurrences": 0,
                    **topology,
                    "reason": "non_surface_occurrence_no_faces",
                    "scope": (
                        "excluded only from surface dimensions, matching "
                        "the existing face-triangulation exporter"
                    ),
                }
            )
            continue
        try:
            bounds, vertices = _shape_geometry(shape)
        except ValueError as error:
            raise ValueError(
                f"cad_surface_geometry_failure:{source}:{path}:{error}"
            ) from error
        yield bounds, vertices, path


def _components(importer, shape_tool):
    roots = importer.Sequence_TDF_Label()
    shape_tool.GetFreeShapes(roots)
    if roots.Length() != 1:
        raise ValueError("supplied_step_requires_one_assembly_root")
    children = importer.Sequence_TDF_Label()
    shape_tool.GetComponents_s(roots.Value(1), children)
    return roots.Value(1), children


def _sample_vertices(points, count=12):
    """Keep deterministic, spatially separated actual topological vertices."""
    points = np.unique(points, axis=0)
    chosen = [int(np.argmin(points[:, 0]))]
    distances = np.linalg.norm(points - points[chosen[0]], axis=1)
    while len(chosen) < min(count, len(points)):
        index = int(np.argmax(distances))
        chosen.append(index)
        distances = np.minimum(
            distances, np.linalg.norm(points - points[index], axis=1)
        )
    return points[chosen]


def _export_bounds(items):
    import trimesh

    return _union(
        [trimesh.load_mesh(item[1], process=False).bounds for item in items]
    )


def _dimension_row(name, source_bounds_m, exported_bounds_m, limit_mm):
    source_bounds_m = np.asarray(source_bounds_m)
    exported_bounds_m = np.asarray(exported_bounds_m)
    difference = (exported_bounds_m - source_bounds_m) * 1000
    maximum = float(np.abs(difference).max())
    return {
        "component": name,
        "cad_bounds_m": source_bounds_m.tolist(),
        "export_bounds_m": exported_bounds_m.tolist(),
        "cad_size_mm": (
            (source_bounds_m[1] - source_bounds_m[0]) * 1000
        ).tolist(),
        "export_size_mm": (
            (exported_bounds_m[1] - exported_bounds_m[0]) * 1000
        ).tolist(),
        "bound_difference_mm": difference.tolist(),
        "max_bound_difference_mm": maximum,
        "limit_mm": limit_mm,
        "cad_export_consistent": maximum <= limit_mm,
        "provenance": "supplied STEP BRep versus existing exported STL",
        "physical_measured": False,
    }


def _step_unit_evidence(source):
    """Read the supplied STEP SI declarations with legal token whitespace."""
    declarations = re.findall(
        rb"LENGTH_UNIT\s*\(\s*\)\s+NAMED_UNIT\s*\(\s*\*\s*\)\s+"
        rb"SI_UNIT\s*\(([^)]*)\)",
        source.read_bytes(),
    )
    units = sorted(
        {re.sub(rb"\s+", b"", value).decode("ascii") for value in declarations}
    )
    if units != [".MILLI.,.METRE."]:
        raise ValueError(f"step_length_unit_not_mm:{source.name}:{units}")
    return {
        "length_si_units": units,
        "declaration_count": len(declarations),
        "imported_length_unit": "mm",
    }


def _cad_source_registration(source_mm, target_mm):
    """Fit shared CAD vertices under the observed right-handed axis changes."""
    from scipy.spatial import cKDTree

    source = np.unique(np.round(source_mm, 6), axis=0)
    target = np.unique(np.round(target_mm, 6), axis=0)
    points = _sample_vertices(source, 60)
    fit = np.arange(len(points)) % 5 != 0
    tree = cKDTree(target)
    source_mid = (source.min(axis=0) + source.max(axis=0)) / 2
    target_mid = (target.min(axis=0) + target.max(axis=0)) / 2
    candidates = []
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            rotation = np.zeros((3, 3))
            rotation[np.arange(3), permutation] = signs
            if np.linalg.det(rotation) < 0:
                continue
            translation = target_mid - rotation @ source_mid
            distances, indices = tree.query(points @ rotation.T + translation)
            matched = distances < 0.01
            training = fit & matched
            if training.sum() < 6:
                continue
            pose, spread = fit_landmarks(
                points[training] * 0.001, target[indices[training]] * 0.001
            )
            errors = residuals(
                points[training] * 0.001,
                target[indices[training]] * 0.001,
                pose,
            )
            candidates.append(
                {
                    "pose": pose,
                    "matched": matched,
                    "indices": indices,
                    "training_matches": int(training.sum()),
                    "fit_max_mm": errors["max_mm"],
                    "spread": spread,
                }
            )
    if not candidates:
        raise ValueError("cad_source_correspondences_not_observed")
    candidates.sort(
        key=lambda row: (-row["training_matches"], row["fit_max_mm"])
    )
    best = candidates[0]
    if any(
        row["training_matches"] == best["training_matches"]
        and row["fit_max_mm"] < 0.01
        and not np.allclose(row["pose"], best["pose"], atol=1e-5, rtol=0)
        for row in candidates[1:]
    ):
        raise ValueError("cad_source_axis_orientation_ambiguous")
    check = ~fit & best["matched"]
    if check.sum() < 3:
        raise ValueError("cad_source_independent_matches_missing")
    moved = apply_transform(source * 0.001, best["pose"]) * 1000
    forward = tree.query(moved)[0]
    backward = cKDTree(moved).query(target)[0]
    report = {
        "T_tooling_standalone_m": best["pose"].tolist(),
        "matched_training_vertices": best["training_matches"],
        "matched_check_vertices": int(check.sum()),
        "all_check_vertices": int((~fit).sum()),
        "fit_max_mm": best["fit_max_mm"],
        "matched_check": residuals(
            points[check] * 0.001,
            target[best["indices"][check]] * 0.001,
            best["pose"],
        ),
        "ranked_candidates": [
            {
                "training_matches": row["training_matches"],
                "fit_max_mm": row["fit_max_mm"],
            }
            for row in candidates
        ],
        "source_to_target_vertex_max_mm": float(forward.max()),
        "target_to_source_vertex_max_mm": float(backward.max()),
        "source_matching_vertices": int((forward < 0.01).sum()),
        "target_matching_vertices": int((backward < 0.01).sum()),
        "source_vertex_count": len(source),
        "target_vertex_count": len(target),
        "correspondence_limit_mm": 0.01,
        "coordinate_rounding_mm": 0.000001,
        "scope": (
            "CAD-to-CAD rigid pose; full bounds initialize 24 axis candidates; "
            "only matched training vertices determine the final pose; "
            "matched checks do not certify unmatched source geometry or site"
        ),
        "enterprise_measured": False,
    }
    return best["pose"], report


def _compound(importer, shape_tool, label):
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound

    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    for shape, _ in _leaves(
        importer, shape_tool, label, importer.TopLoc_Location()
    ):
        builder.Add(compound, shape)
    return compound


def _cad_surface_difference(source_mm, target_mm, pose, source, target):
    """Check unmatched CAD vertices against exact BRep surfaces both ways."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Pnt
    from scipy.spatial import cKDTree

    native = np.unique(np.round(source_mm, 6), axis=0)
    placed = np.unique(np.round(target_mm, 6), axis=0)
    moved = apply_transform(native * 0.001, pose) * 1000
    forward = cKDTree(placed).query(moved)[0]
    backward = cKDTree(moved).query(placed)[0]
    reverse_points = apply_transform(placed * 0.001, np.linalg.inv(pose)) * 1000
    results = {}
    for direction, points, surface in (
        ("standalone_to_assembly", moved[forward >= 0.01], target),
        ("assembly_to_standalone", reverse_points[backward >= 0.01], source),
    ):
        errors = []
        for point in points:
            vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(*point)).Vertex()
            distance = BRepExtrema_DistShapeShape(vertex, surface)
            distance.Perform()
            if not distance.IsDone():
                raise ValueError("cad_source_brep_surface_distance_failed")
            errors.append(float(distance.Value()))
        results[direction] = {
            "unmatched_topological_vertices": len(points),
            "point_to_brep_max_mm": max(errors, default=0.0),
            "point_to_brep_p95_mm": (
                float(np.percentile(errors, 95)) if errors else 0.0
            ),
            "point_to_brep_errors_mm": errors,
            "tested_points_in_surface_frame_mm": points.tolist(),
        }
    results["source_revision_review_required"] = any(
        results[key]["point_to_brep_max_mm"] > 0.01
        for key in ("standalone_to_assembly", "assembly_to_standalone")
    )
    results["scope"] = (
        "unmatched topological vertices against exact opposite CAD surfaces; "
        "nonzero distances prove differences; this is not full solid "
        "equivalence certification or site measurement"
    )
    return results


def audit_cad(output):
    """Audit source BRep geometry without re-exporting or altering assets."""
    importer = _importer()
    manifest = json.loads((ASSETS / "manifest.json").read_text())
    layout_doc, layout_tool, _ = importer.load_step_xcaf(importer.LAYOUT_STP)
    _, components = _components(importer, layout_tool)
    identity = importer.TopLoc_Location()
    bounds, vertices, occurrences, excluded = {}, {}, [], []
    robot_pose = None
    for index in range(1, components.Length() + 1):
        component = components.Value(index)
        name = importer.get_name(component)
        placement = importer.trsf_to_mat(
            layout_tool.GetLocation_s(component).Transformation()
        )
        group = (
            "robot_placed"
            if "IER220" in name
            else importer.classify_station_group(name)
        )
        occurrences.append(
            {
                "name": name,
                "group": group,
                "T_layout_component_mm": placement.tolist(),
                "frame_is_optical": False,
            }
        )
        if group == "robot_placed":
            local_m = placement.copy()
            local_m[:3, 3] *= 0.001
            robot_pose = (
                _rigid_from_mm_affine(importer.station_pt_transform()) @ local_m
            )
        for shape_bounds, shape_vertices, path in _surface_leaves(
            importer,
            layout_tool,
            component,
            identity,
            importer.LAYOUT_STP,
            excluded,
        ):
            bounds.setdefault(group, []).append(
                _bounds_transform(shape_bounds, importer.station_pt_transform())
            )
            vertices.setdefault(group, []).append(shape_vertices)
            if group == "vision_sensor":
                occurrences.append(
                    {
                        "name": path,
                        "group": "vision_sensor_leaf",
                        "cad_bounds_world_m": _bounds_transform(
                            shape_bounds, importer.station_pt_transform()
                        ).tolist(),
                        "frame_is_optical": False,
                    }
                )
    layout_bounds = {key: _union(value) for key, value in bounds.items()}
    rows = [
        _dimension_row(
            key,
            layout_bounds[key],
            _export_bounds(items),
            1.01
            if key in {"floor", "safety_fences", "cabinets", "operator_dummy"}
            else 0.51,
        )
        for key, items in manifest["station"].items()
    ]
    tooling_doc, tooling_tool, _ = importer.load_step_xcaf(importer.TOOLING_STP)
    _, components = _components(importer, tooling_tool)
    tooling_bounds, tooling_placements, tooling_vertices, tooling_shapes = (
        {},
        {},
        {},
        {},
    )
    for index in range(1, components.Length() + 1):
        component = components.Value(index)
        name = importer.get_name(component)
        group = (
            "fixture"
            if "夹具" in name
            else "gripper"
            if "抓手" in name
            else "workpieces"
        )
        affine = (
            importer.gripper_flange_transform()
            if group == "gripper"
            else importer.fixture_transform()
        )
        tooling_placements[group] = tooling_tool.GetLocation_s(component)
        tooling_shapes[group] = _compound(importer, tooling_tool, component)
        values, points = [], []
        for shape_bounds, shape_vertices, _ in _surface_leaves(
            importer,
            tooling_tool,
            component,
            identity,
            importer.TOOLING_STP,
            excluded,
        ):
            values.append(_bounds_transform(shape_bounds, affine))
            points.append(shape_vertices)
        tooling_bounds[group] = _union(values)
        tooling_vertices[group] = np.vstack(points)
        if group in {"fixture", "gripper"}:
            rows.append(
                _dimension_row(
                    f"assembly/{group}",
                    tooling_bounds[group],
                    _export_bounds(manifest[group]),
                    0.26,
                )
            )
    standalone, registrations, raw_standalone = {}, {}, []
    for group, source in (
        ("fixture", project.ROOT / "6102152210-底座定位夹具-V0.stp"),
        ("gripper", project.ROOT / "6102152200-底座打磨抓手-V0.stp"),
    ):
        doc, shape_tool, _ = importer.load_step_xcaf(source)
        root, _ = _components(importer, shape_tool)
        values, points = [], []
        affine = (
            importer.fixture_transform()
            if group == "fixture"
            else importer.gripper_flange_transform()
        )
        for shape_bounds, shape_vertices, _ in _surface_leaves(
            importer,
            shape_tool,
            root,
            identity,
            source,
            excluded,
        ):
            values.append(shape_bounds)
            points.append(shape_vertices)
        native_bounds, native_points = _union(values), np.vstack(points)
        pose, registration = _cad_source_registration(
            native_points, tooling_vertices[group]
        )
        placement = importer.trsf_to_mat(
            tooling_placements[group].Transformation()
        )
        raw_standalone.append(
            _dimension_row(
                f"unregistered_standalone/{group}",
                _bounds_transform(native_bounds, affine @ placement),
                _export_bounds(manifest[group]),
                0.26,
            )
        )
        pose_mm = pose.copy()
        pose_mm[:3, 3] *= 1000
        standalone[group] = _bounds_transform(native_bounds, affine @ pose_mm)
        registration["surface_difference"] = _cad_surface_difference(
            native_points,
            tooling_vertices[group],
            pose,
            _compound(importer, shape_tool, root),
            tooling_shapes[group],
        )
        registrations[group] = registration
        rows.append(
            _dimension_row(
                f"standalone/{group}",
                standalone[group],
                _export_bounds(manifest[group]),
                0.26,
            )
        )
        del doc
    extracted = output / "robot_source"
    extracted.mkdir()
    with zipfile.ZipFile(importer.OFFICIAL_ROBOT_STEP_ZIP) as archive:
        member = "iER220-2700 Model.STEP"
        robot_file = extracted / "iER220-2700_Model.step"
        robot_file.write_bytes(archive.read(member))
    robot_doc, robot_tool, _ = importer.load_step_xcaf(robot_file)
    root, components = _components(importer, robot_tool)
    base_bounds, official_bounds = [], []
    for index in range(1, components.Length() + 1):
        component = components.Value(index)
        reference = importer.TDF_Label()
        robot_tool.GetReferredShape_s(component, reference)
        name = importer.get_name(reference)
        for shape_bounds, _, _ in _surface_leaves(
            importer, robot_tool, component, identity, robot_file, excluded
        ):
            converted = _bounds_transform(
                shape_bounds, importer.robot_link_transform((0, 0, 0))
            )
            official_bounds.append(converted)
            if "iER220-2700-01" in name:
                base_bounds.append(converted)
    if not base_bounds:
        raise ValueError("official_robot_base_component_missing")
    rows.append(
        _dimension_row(
            "official_robot/base",
            _union(base_bounds),
            _export_bounds(manifest["robot"]["base"]),
            0.31,
        )
    )
    unit_evidence = {}
    for source in (
        importer.LAYOUT_STP,
        importer.TOOLING_STP,
        project.ROOT / "6102152210-底座定位夹具-V0.stp",
        project.ROOT / "6102152200-底座打磨抓手-V0.stp",
        robot_file,
    ):
        unit_evidence[str(source)] = _step_unit_evidence(source)
    source_affine = importer.station_pt_transform()
    raw_landmarks = []
    for group in (
        "pedestal_plate",
        "floor",
        "loading_station",
        "belt_grinder",
        "columns",
        "cabinets",
        "stiff_spindle",
        "vision_sensor",
    ):
        selected = _sample_vertices(np.vstack(vertices[group]))
        split = (
            "fit"
            if group
            in {"pedestal_plate", "floor", "loading_station", "belt_grinder"}
            else "check"
        )
        for index, point in enumerate(selected):
            raw_landmarks.append(
                {
                    "id": f"{group}_vertex_{index:02d}",
                    "component": group,
                    "split": split,
                    "cad_point": point.tolist(),
                    "point_source": "placed STEP topological vertex; not measured",
                }
            )
    frames = {
        "A_world_layout_mm_to_m": source_affine.tolist(),
        "T_world_layout_m": _rigid_from_mm_affine(source_affine).tolist(),
        "A_fixture_tooling_mm_to_m": importer.fixture_transform().tolist(),
        "A_gripper_tooling_mm_to_m": (
            importer.gripper_flange_transform().tolist()
        ),
        "T_fixture_gripper_m": rigid_matrix(
            importer.fixture_transform()
            @ np.linalg.inv(importer.gripper_flange_transform())
        ).tolist(),
        "T_world_robot_base_from_step_m": rigid_matrix(robot_pose).tolist(),
    }
    report = {
        "dimensions": rows,
        "all_dimension_checks_passed": all(
            row["cad_export_consistent"] for row in rows
        ),
        "placed_layout_bounds_m": {
            key: value.tolist() for key, value in layout_bounds.items()
        },
        "official_robot_rest_bounds_local_m": _union(official_bounds).tolist(),
        "frames": frames,
        "step_length_unit_evidence": unit_evidence,
        "bounds_method": (
            "OpenCascade BRepBndLib.AddOptimal(useTriangulation=False, "
            "useShapeTolerance=False), followed by importer signed-axis "
            "permutations; not nominal dimensions inferred from triangles"
        ),
        "limits_source": (
            "existing importer's linear tessellation deflection plus "
            "0.01 mm numerical allowance; dimensional export diagnostic"
        ),
        "cad_optical_pose_observed": False,
        "non_surface_occurrence_count": len(excluded),
        "source_revision_review_required": any(
            row["surface_difference"]["source_revision_review_required"]
            for row in registrations.values()
        ),
        "unregistered_standalone_dimensions": raw_standalone,
        "geometry_equivalence_certified": False,
        "enterprise_measured": False,
    }
    _write(output / "cad_dimensions.json", report)
    _write(output / "cad_occurrences.json", occurrences)
    _write(output / "cad_non_surface_occurrences.json", excluded)
    _write(output / "cad_landmarks.json", raw_landmarks)
    _write(output / "standalone_cad_registration.json", registrations)
    # Keep documents alive until all XCAF geometry has been consumed.
    del layout_doc, tooling_doc, robot_doc
    return report, raw_landmarks


def landmark_controls(output, cad_report, landmarks, cad_hash, seed):
    from scipy.spatial.transform import Rotation

    perturbation = np.eye(4)
    perturbation[:3, :3] = Rotation.from_euler(
        "xyz", [1.2, -0.7, 2.1], degrees=True
    ).as_matrix()
    perturbation[:3, 3] = [0.012, -0.008, 0.005]
    truth = perturbation @ np.asarray(cad_report["frames"]["T_world_layout_m"])
    points_m = np.array([row["cad_point"] for row in landmarks]) * 0.001
    observed = apply_transform(points_m, truth)
    base = {
        "schema": LANDMARK_SCHEMA,
        "cad_sha256": cad_hash,
        "source_frame": "layout",
        "target_frame": "synthetic_site",
        "source_units": "mm",
        "target_units": "mm",
        "observation_kind": "synthetic_control",
        "landmarks": [
            {**row, "observed_point": (point * 1000).tolist()}
            for row, point in zip(landmarks, observed)
        ],
        "provenance": (
            "synthetic correspondences from source CAD under an injected "
            "known rigid pose; not site surveying"
        ),
    }
    cases = output / "landmark_controls"
    cases.mkdir()
    reports = []

    def evaluate(name, case, expected, candidate=None):
        directory = cases / name
        directory.mkdir()
        _write(directory / "input.json", case)
        try:
            result = check_alignment(
                case, cad_hash, candidate_transform=candidate
            )
            verdict = "passed" if result["alignment_passed"] else "rejected"
            reason = "point_check_limit" if verdict == "rejected" else None
        except ValueError as error:
            result = {"alignment_passed": False, "enterprise_measured": False}
            verdict, reason = "rejected", str(error)
        result.update(
            name=name,
            verdict=verdict,
            rejection_reason=reason,
            expected=expected,
            behaved_as_expected=(
                verdict == "passed"
                if expected == "passed"
                else reason == expected
            ),
        )
        _write(directory / "result.json", result)
        reports.append(result)
        return result

    exact = evaluate("exact_cad_control", base, "passed")
    noisy = copy.deepcopy(base)
    rng = np.random.default_rng(seed)
    for row in noisy["landmarks"]:
        row["observed_point"] = (
            np.asarray(row["observed_point"]) + rng.normal(0, 0.2, 3)
        ).tolist()
    evaluate("survey_noise_sigma_0_2mm", noisy, "passed")
    evaluate(
        "inverse_direction",
        base,
        "point_check_limit",
        candidate=np.linalg.inv(truth),
    )
    moved = copy.deepcopy(base)
    for row in moved["landmarks"]:
        if row["split"] == "check" and row["component"] == "vision_sensor":
            row["observed_point"][0] += 8
    evaluate("unmodelled_camera_support_shift_8mm", moved, "point_check_limit")
    wrong_unit = copy.deepcopy(base)
    wrong_unit["target_units"] = "m"
    evaluate(
        "distance_mm_declared_m", wrong_unit, "landmark_distance_scale_mismatch"
    )
    collinear = copy.deepcopy(base)
    for index, row in enumerate(collinear["landmarks"]):
        row["cad_point"] = [index * 20, 0, 0]
    evaluate(
        "unobserved_landmark_rotation",
        collinear,
        "unobserved_landmark_rotation",
    )
    pending = copy.deepcopy(base)
    pending["target_frame"] = "site"
    pending["observation_kind"] = "pending_site_measurement"
    pending["provenance"] = (
        "template only; raw site readings have not been collected"
    )
    for row in pending["landmarks"]:
        row["observed_point"] = None
    evaluate("site_measurements_missing", pending, "site_measurements_pending")
    _write(output / "site_landmarks.template.json", pending)
    _write(
        cases / "evaluation_only_known_pose.json",
        {"T_synthetic_site_layout_m": truth.tolist()},
    )
    summary = {
        "cases": reports,
        "all_controls_behaved_as_expected": all(
            row["behaved_as_expected"] for row in reports
        ),
        "exact_fit_independent_max_mm": exact["independent_check"]["max_mm"],
        "noise_sigma_mm_per_axis": 0.2,
        "noise_is_site_measurement": False,
        "enterprise_measured": False,
    }
    _write(output / "landmark_controls.json", summary)
    return summary


@contextmanager
def _mujoco_lock(receipt):
    import fcntl

    receipt.update(
        lock_path=str(LOCK),
        requested_at=datetime.now().astimezone().isoformat(),
    )
    start = time.monotonic()
    with LOCK.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        receipt.update(
            acquired_at=datetime.now().astimezone().isoformat(),
            wait_seconds=time.monotonic() - start,
            lock_owner="layout_alignment_experiment",
        )
        try:
            yield
        finally:
            receipt["released_at"] = datetime.now().astimezone().isoformat()
            fcntl.flock(stream, fcntl.LOCK_UN)


def _station_camera_scene(output, package):
    """Clone the asset scene and apply only declared inspection placement."""
    from . import robot_model
    from .cad_defects import camera_axes
    from .calibration import PATTERN, SQUARE

    camera = package.cell.config["camera"]
    root = ET.parse(package.source_scene).getroot()
    root.set("model", "ESTUN_layout_alignment_calibration_only")
    compiler = root.find("compiler")
    meshdir = package.source_scene.parent / compiler.attrib.pop("meshdir")
    for mesh in root.findall("./asset/mesh"):
        mesh.set("file", str(meshdir / mesh.get("file")))
    world = root.find("worldbody")
    _, loading = package.grasp_frames()
    from scipy.spatial.transform import Rotation

    quaternion = Rotation.from_matrix(loading).as_quat()[[3, 0, 1, 2]]
    for name in (package.fixture_body_name, package.body_name):
        body = root.find(f".//body[@name='{name}']")
        body.set("pos", robot_model.s(package.loading_position))
        body.set("quat", robot_model.s(quaternion))
    robot_model.sub(
        world,
        "camera",
        name="inspection",
        pos=robot_model.s(camera["position_world_m"]),
        xyaxes=camera_axes(
            camera["position_world_m"], camera["target_world_m"]
        ),
        fovy=camera["fovy_deg"],
    )
    board = robot_model.sub(world, "body", name="alignment_board", mocap="true")
    robot_model.sub(
        board,
        "geom",
        name="alignment_board_back",
        type="box",
        size=".105 .080 .001",
        pos="0 0 -.0015",
        rgba="1 1 1 1",
        contype="0",
        conaffinity="0",
    )
    for row in range(PATTERN[1] + 1):
        for column in range(PATTERN[0] + 1):
            robot_model.sub(
                board,
                "geom",
                type="box",
                size=robot_model.s([SQUARE / 2, SQUARE / 2, 0.0005]),
                pos=robot_model.s(
                    [
                        (column - PATTERN[0] / 2) * SQUARE,
                        (row - PATTERN[1] / 2) * SQUARE,
                        -0.0005,
                    ]
                ),
                rgba=".015 .015 .015 1"
                if (row + column) % 2 == 0
                else "1 1 1 1",
                contype="0",
                conaffinity="0",
            )
    robot_model.sub(
        board,
        "geom",
        name="alignment_board_marker",
        type="box",
        size=".006 .006 .0005",
        pos="-.094 -.069 -.0005",
        rgba="1 .02 .02 1",
        contype="0",
        conaffinity="0",
    )
    ET.indent(root, space="  ")
    scene = output / "scene.xml"
    scene.write_text(ET.tostring(root, encoding="unicode") + "\n")
    return scene, package, camera


def _compiled_bounds(model, data, prefix):
    bounds = []
    for index in range(model.ngeom):
        name = model.geom(index).name or ""
        if not name.startswith(prefix) or model.geom_dataid[index] < 0:
            continue
        mesh = int(model.geom_dataid[index])
        start = int(model.mesh_vertadr[mesh])
        count = int(model.mesh_vertnum[mesh])
        vertices = model.mesh_vert[start : start + count]
        world = vertices @ data.geom_xmat[index].reshape(3, 3).T
        world += data.geom_xpos[index]
        bounds.append([world.min(axis=0), world.max(axis=0)])
    if not bounds:
        raise ValueError(f"compiled_mesh_group_missing:{prefix}")
    return _union(bounds)


def camera_experiment(output, cad_report, seed, poses, *, package=None):
    """Render actual pixels, solve from detected corners and score holdouts."""
    import cv2
    import mujoco
    from PIL import Image
    from scipy.spatial.transform import Rotation

    from .calibration import (
        CalibrationRenderer,
        board_points,
        estimate_board_pose,
        inverse,
        pose_error,
        solve_eye_to_hand,
        transform,
    )
    from .workpiece_packages import load_workpiece_package

    package = package or load_workpiece_package("097")

    class StationCalibration(CalibrationRenderer):
        def __init__(self):
            scene, self.package, self.camera_config = _station_camera_scene(
                output, package
            )
            self.model = mujoco.MjModel.from_xml_path(str(scene))
            self.data = mujoco.MjData(self.model)
            self.site = self.model.site("gripper_tcp").id
            self.tcp = self.site
            self.scratch = mujoco.MjData(self.model)
            self.q_index = self.model.jnt_qposadr.copy()
            self.dof_index = self.model.jnt_dofadr.copy()
            self.lower = self.model.jnt_range[:, 0] + 0.02
            self.upper = self.model.jnt_range[:, 1] - 0.02
            self.renderer = mujoco.Renderer(
                self.model,
                height=self.camera_config["height"],
                width=self.camera_config["width"],
            )
            self.options = mujoco.MjvOption()
            self.options.sitegroup[:] = 0
            self.options.geomgroup[3] = 0
            self.options.geomgroup[1] = 0
            self.full_options = mujoco.MjvOption()
            self.full_options.sitegroup[:] = 0
            self.full_options.geomgroup[3] = 0
            mujoco.mj_forward(self.model, self.data)

        def ik(self, desired, seed):
            from .workstation_model import Workstation

            q, _, _ = Workstation.ik(self, desired, seed)
            return q.copy(), self.fk(q)

        def render_board(self, target, *, full_scene=False):
            self.data.mocap_pos[0] = target[:3, 3]
            self.data.mocap_quat[0] = Rotation.from_matrix(
                target[:3, :3]
            ).as_quat()[[3, 0, 1, 2]]
            mujoco.mj_forward(self.model, self.data)
            self.renderer.update_scene(
                self.data,
                camera="inspection",
                scene_option=self.full_options if full_scene else self.options,
            )
            return self.renderer.render().copy()

    fixture = StationCalibration()
    images = output / "images"
    images.mkdir()
    records, failures, visibility = [], [], []
    baseline = {}
    try:
        model, data = fixture.model, fixture.data
        base = model.body("ier220_base").id
        world_base = transform(data.xmat[base].reshape(3, 3), data.xpos[base])
        camera_id = model.camera("inspection").id
        mj_camera = transform(
            data.cam_xmat[camera_id].reshape(3, 3), data.cam_xpos[camera_id]
        )
        true_camera = mj_camera @ transform(np.diag([1, -1, -1]))
        config = fixture.camera_config
        focal = (
            0.5 * config["height"] / np.tan(np.deg2rad(config["fovy_deg"]) / 2)
        )
        intrinsics = np.array(
            [
                [focal, 0, (config["width"] - 1) / 2],
                [0, focal, (config["height"] - 1) / 2],
                [0, 0, 1],
            ]
        )
        manifest = json.loads((ASSETS / "manifest.json").read_text())
        compiled = []
        for key, items in manifest["station"].items():
            compiled.append(
                _dimension_row(
                    f"compiled_station/{key}",
                    _export_bounds(items),
                    _compiled_bounds(model, data, f"st_{key}_"),
                    0.01,
                )
            )
        _, loading = fixture.package.grasp_frames()
        for key, prefix in (("fixture", "fix_"), ("workpiece", "wp_")):
            items = manifest[key] if key == "fixture" else manifest[key]["097"]
            mesh_bounds = _export_bounds(items)
            corners = np.array(list(itertools.product(*mesh_bounds.T)))
            world = corners @ loading.T + fixture.package.loading_position
            compiled.append(
                _dimension_row(
                    f"compiled_current/{key}",
                    [world.min(axis=0), world.max(axis=0)],
                    _compiled_bounds(model, data, prefix),
                    0.01,
                )
            )
        base_error = pose_error(
            world_base,
            np.asarray(cad_report["frames"]["T_world_robot_base_from_step_m"]),
        )
        baseline = {
            "compiled_dimensions": compiled,
            "all_compiled_dimensions_passed": all(
                row["cad_export_consistent"] for row in compiled
            ),
            "T_world_base_m": world_base.tolist(),
            "base_cad_pose_error": base_error,
            "base_cad_pose_passed": (
                base_error["translation_mm"] < 0.01
                and base_error["rotation_deg"] < 0.001
            ),
            "T_world_camera_configured_m": true_camera.tolist(),
            "K_configured": intrinsics.tolist(),
            "camera_configuration": config,
            "target_distance_mm": float(
                np.linalg.norm(
                    np.asarray(config["position_world_m"])
                    - config["target_world_m"]
                )
                * 1000
            ),
            "fixture_loading_rotation": loading.tolist(),
            "scope": (
                "read-only source MJCF cloned with the current declared "
                "097 loading rotation and inspection camera; static six-axis "
                "FK and image calibration; no robot movement integrated"
            ),
            "robot_pose_site": "gripper_tcp",
            "ik_solver": "existing Workstation.ik analytic six-axis Jacobian",
            "enterprise_measured": False,
        }
        _write(output / "compiled_geometry.json", baseline)
        # The board face looks back toward the camera while the TCP points
        # forward. Identity mounting failed all 30 bounded ESTUN IK solves.
        mount = transform(np.diag([1, -1, -1]), [0, 0, 0.12])
        baseline["synthetic_board_mount_assumption"] = {
            "T_gripper_tcp_board_m": mount.tolist(),
            "provenance": (
                "virtual flipped calibration board fixture; no measured "
                "physical mounting or grasp installation is implied"
            ),
        }
        rng = np.random.default_rng(seed + 193)
        qseed = np.array([1.35, 0.20, 0.30, 0, 0.75, 0])
        # Camera truth chooses synthetic fixture views only. Estimation below
        # receives logged FK, detected pixels, configured K and board geometry.
        board_rotation = true_camera[:3, :3] @ np.diag([1, -1, -1])
        for index in range(poses):
            board = transform(
                board_rotation
                @ Rotation.from_euler(
                    "xyz",
                    rng.uniform([-12, -12, -25], [12, 12, 25]),
                    degrees=True,
                ).as_matrix(),
                [
                    config["target_world_m"][0] + rng.uniform(-0.05, 0.05),
                    config["target_world_m"][1] + rng.uniform(-0.04, 0.04),
                    rng.uniform(1.01, 1.10),
                ],
            )
            initial_seed = qseed.copy()
            try:
                qseed, gripper = fixture.ik(board @ inverse(mount), qseed)
                actual_board = gripper @ mount
                rgb = fixture.render_board(actual_board)
                full = fixture.render_board(actual_board, full_scene=True)
                Image.fromarray(rgb).save(images / f"pose_{index:02d}_rgb.png")
                Image.fromarray(full).save(
                    images / f"pose_{index:02d}_full_scene.png"
                )
                try:
                    full_pose, _, full_reprojection = estimate_board_pose(
                        full, intrinsics
                    )
                    visibility.append(
                        {
                            "index": index,
                            "detected": True,
                            "reprojection_rms_px": full_reprojection,
                            "evaluation_only_board_pose_error": pose_error(
                                full_pose,
                                inverse(true_camera) @ actual_board,
                            ),
                        }
                    )
                except ValueError as error:
                    visibility.append(
                        {
                            "index": index,
                            "detected": False,
                            "reason": str(error),
                        }
                    )
                observed, corners, reprojection = estimate_board_pose(
                    rgb, intrinsics
                )
                annotated = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                cv2.drawChessboardCorners(
                    annotated,
                    (8, 5),
                    corners.astype(np.float32).reshape(-1, 1, 2),
                    True,
                )
                cv2.imwrite(
                    str(images / f"pose_{index:02d}_corners.png"),
                    annotated,
                )
                records.append(
                    {
                        "index": index,
                        "split": "check" if index % 5 == 0 else "fit",
                        "q_rad": qseed.tolist(),
                        "T_base_gripper_m": (
                            inverse(world_base) @ gripper
                        ).tolist(),
                        "T_camera_target_m": observed.tolist(),
                        "corners_px": corners.tolist(),
                        "reprojection_rms_px": reprojection,
                    }
                )
            except ValueError as error:
                failures.append(
                    {
                        "index": index,
                        "reason": str(error),
                        "initial_seed_q_rad": initial_seed.tolist(),
                        "T_world_board_requested_m": board.tolist(),
                    }
                )
            _write(output / "observations.json", records)
            _write(output / "capture_failures.json", failures)
            _write(output / "full_scene_visibility.json", visibility)
        training = [row for row in records if row["split"] == "fit"]
        checks = [row for row in records if row["split"] == "check"]
        if len(checks) < 3:
            raise ValueError("fewer_than_three_detected_holdout_poses")
        excitation = motion_excitation(
            [row["T_base_gripper_m"] for row in training]
        )
        base_camera, estimated_mount = solve_eye_to_hand(
            [np.asarray(row["T_base_gripper_m"]) for row in training],
            [np.asarray(row["T_camera_target_m"]) for row in training],
        )
        estimated_camera = world_base @ base_camera
        predicted, references = [], []
        for row in checks:
            predicted.append(
                apply_transform(
                    board_points(), np.asarray(row["T_camera_target_m"])
                )
            )
            references.append(
                apply_transform(
                    board_points(),
                    world_base @ np.asarray(row["T_base_gripper_m"]) @ mount,
                )
            )
        camera_points = np.vstack(predicted)
        world_points = np.vstack(references)
        holdout = residuals(camera_points, world_points, estimated_camera)
        baseline.update(
            successful_views=len(records),
            training_views=len(training),
            independent_check_views=len(checks),
            capture_failures=failures,
            motion_excitation=excitation,
            T_base_camera_estimated_m=base_camera.tolist(),
            T_world_camera_estimated_m=estimated_camera.tolist(),
            T_gripper_target_estimated_m=estimated_mount.tolist(),
            camera_truth_error=pose_error(estimated_camera, true_camera),
            mount_truth_error=pose_error(estimated_mount, mount),
            reprojection_mean_rms_px=float(
                np.mean([row["reprojection_rms_px"] for row in records])
            ),
            independent_points=holdout,
            full_scene_visibility=visibility,
            full_scene_board_detections=sum(
                row["detected"] for row in visibility
            ),
            calibration_visual_scope=(
                "isolated checkerboard: CAD visual group 1 and proxy group 3 "
                "hidden for estimator images; full-cell images scored separately; "
                "no visibility or collision-free motion certification"
            ),
            truth_usage=(
                "camera/mount truth selects and renders fixture views and "
                "scores independent points only; estimator uses actual detected "
                "corners and logged ESTUN FK; configured K is not estimated"
            ),
        )
        baseline["calibration_passed"] = (
            baseline["camera_truth_error"]["translation_mm"] < 2
            and baseline["camera_truth_error"]["rotation_deg"] < 0.3
            and holdout["max_mm"] < 2
        )
        comparisons = []
        for name, candidate in (
            ("estimated_camera", estimated_camera),
            ("inverse_direction", inverse(estimated_camera)),
            ("base_camera_used_as_world", base_camera),
            ("mujoco_axes_used_as_optical", mj_camera),
            (
                "camera_translation_bias_8mm",
                transform(t=[0.008, 0, 0]) @ estimated_camera,
            ),
            (
                "camera_rotation_bias_0_5deg",
                estimated_camera
                @ transform(
                    Rotation.from_euler("y", 0.5, degrees=True).as_matrix()
                ),
            ),
        ):
            errors = residuals(camera_points, world_points, candidate)
            comparisons.append(
                {
                    "case": name,
                    "independent_points": errors,
                    "accepted": errors["max_mm"] < 2,
                    "expected_accepted": name == "estimated_camera",
                    "behaved_as_expected": (errors["max_mm"] < 2)
                    == (name == "estimated_camera"),
                    "T_world_camera_candidate_m": candidate.tolist(),
                }
            )
        wrongly_scaled = [
            np.asarray(row["T_camera_target_m"]).copy() for row in training
        ]
        for observed in wrongly_scaled:
            observed[:3, 3] *= 1000
        scaled_camera, _ = solve_eye_to_hand(
            [np.asarray(row["T_base_gripper_m"]) for row in training],
            wrongly_scaled,
        )
        scaled_points = []
        for row in checks:
            observed = np.asarray(row["T_camera_target_m"]).copy()
            observed[:3, 3] *= 1000
            scaled_points.append(apply_transform(board_points(), observed))
        errors = residuals(
            np.vstack(scaled_points), world_points, world_base @ scaled_camera
        )
        comparisons.append(
            {
                "case": "camera_target_distance_mm_as_m",
                "independent_points": errors,
                "accepted": errors["max_mm"] < 2,
                "expected_accepted": False,
                "behaved_as_expected": errors["max_mm"] >= 2,
            }
        )
        blank_reason = None
        try:
            estimate_board_pose(
                np.zeros((config["height"], config["width"], 3), np.uint8),
                intrinsics,
            )
        except ValueError as error:
            blank_reason = str(error)
        comparisons.append(
            {
                "case": "unobserved_checkerboard",
                "accepted": blank_reason is None,
                "reason": blank_reason,
                "behaved_as_expected": blank_reason
                == "checkerboard_not_detected",
            }
        )
        baseline["bias_comparisons"] = comparisons
        baseline["all_bias_controls_behaved_as_expected"] = all(
            row["behaved_as_expected"] for row in comparisons
        )
        _write(
            output / "evaluation_only_truth.json",
            {
                "T_world_camera_m": true_camera.tolist(),
                "T_gripper_board_m": mount.tolist(),
                "scope": "rendering and scoring; excluded from solver inputs",
            },
        )
        _write(output / "camera_calibration.json", baseline)
        return baseline
    finally:
        fixture.close()


def _source_files():
    importer = _importer()
    files = {
        importer.LAYOUT_STP,
        importer.TOOLING_STP,
        importer.OFFICIAL_ROBOT_STEP_ZIP,
        project.ROOT / "6102152200-底座打磨抓手-V0.stp",
        project.ROOT / "6102152210-底座定位夹具-V0.stp",
        ASSETS / "manifest.json",
        ASSETS / "scene.xml",
        ASSETS / "subassembly_tooling.xml",
        project.ROOT / "config/workstation.json",
        project.ROOT / "config/workpieces/wp_097.json",
        IMPORTER,
    }
    manifest = json.loads((ASSETS / "manifest.json").read_text())
    for kind in ("station", "robot", "workpiece"):
        for items in manifest[kind].values():
            files.update(Path(item[1]) for item in items)
    for kind in ("fixture", "gripper"):
        files.update(Path(item[1]) for item in manifest[kind])
    for name in (
        "layout_alignment.py",
        "layout_alignment_experiment.py",
        "calibration.py",
        "robot_model.py",
        "cad_defects.py",
        "workpiece_packages.py",
        "workstation_model.py",
    ):
        files.add(project.SOURCE / name)
    return sorted(files)


def run(output=DEFAULT_OUTPUT, *, seed=20261202, poses=30):
    """Run in new storage, acquiring the shared lock only for MuJoCo work."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    from importlib.metadata import version

    from .workpiece_packages import load_workpiece_package

    package = load_workpiece_package("097")
    sources = _source_files()
    hashes = {str(path): _sha(path) for path in sources}
    _write(output / "input_hashes.json", hashes)
    _write(
        output / "software_versions.json",
        {
            name: version(name)
            for name in (
                "mujoco",
                "numpy",
                "scipy",
                "opencv-python-headless",
                "cadquery-ocp",
                "trimesh",
                "pillow",
            )
        },
    )
    snapshot = output / "source_snapshot"
    snapshot.mkdir()
    for path in sources:
        if path.suffix == ".py":
            shutil.copyfile(path, snapshot / path.name)
    status = {
        "stage": "cad",
        "seed": seed,
        "poses": poses,
        "simulation_only": True,
        "enterprise_measured": False,
        "started_at": datetime.now().astimezone().isoformat(),
        "environment": {
            name: os.environ.get(name)
            for name in (
                "MUJOCO_GL",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
            )
        },
    }
    _write(output / "status.json", status)
    receipt = {}
    try:
        cad, landmarks = audit_cad(output)
        controls = landmark_controls(
            output,
            cad,
            landmarks,
            hashes[str(project.ROOT / "华科实验平台布局图.stp")],
            seed,
        )
        status["stage"] = "waiting_for_mujoco_lock"
        _write(output / "status.json", status)
        print(
            "CAD audit complete; waiting for the shared MuJoCo lock.",
            flush=True,
        )
        camera_output = output / "camera"
        camera_output.mkdir()
        with _mujoco_lock(receipt):
            status["stage"] = "camera"
            _write(output / "status.json", status)
            _write(output / "mujoco_lock.json", receipt)
            camera = camera_experiment(
                camera_output, cad, seed, poses, package=package
            )
        after = {str(path): _sha(path) for path in sources}
        unchanged = hashes == after
        result = {
            "schema": "daiyi-layout-alignment-experiment-v1",
            "simulation_only": True,
            "enterprise_measured": False,
            "cad_dimension_checks_passed": cad["all_dimension_checks_passed"],
            "landmark_controls_passed": controls[
                "all_controls_behaved_as_expected"
            ],
            "compiled_geometry_passed": camera[
                "all_compiled_dimensions_passed"
            ],
            "robot_base_cad_pose_passed": camera["base_cad_pose_passed"],
            "camera_calibration_passed": camera["calibration_passed"],
            "camera_bias_controls_passed": camera[
                "all_bias_controls_behaved_as_expected"
            ],
            "source_inputs_unchanged": unchanged,
            "source_revision_review_required": cad[
                "source_revision_review_required"
            ],
            "geometry_equivalence_certified": False,
            "source_hashes_after": after,
            "scope": (
                "source STEP -> existing STL -> compiled MJCF dimensions, "
                "synthetic landmark registration, actual rendered pixels -> "
                "PnP -> ESTUN FK hand-eye -> independent points; no integrated "
                "robot movement, material removal or physical commissioning"
            ),
        }
        result["offline_checks_passed"] = all(
            result[key]
            for key in (
                "cad_dimension_checks_passed",
                "landmark_controls_passed",
                "compiled_geometry_passed",
                "robot_base_cad_pose_passed",
                "camera_calibration_passed",
                "camera_bias_controls_passed",
                "source_inputs_unchanged",
            )
        )
        _write(output / "result.json", result)
        status["stage"] = "complete"
        _write(output / "status.json", status)
        return result
    except Exception as error:
        status.update(
            stage="failed", error_type=type(error).__name__, error=str(error)
        )
        _write(output / "status.json", status)
        raise
    finally:
        _write(output / "mujoco_lock.json", receipt)


def main():
    parser = argparse.ArgumentParser(
        description="离线 CAD 工位配准、尺寸与 ESTUN 相机观测核验"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--poses", type=int, default=30)
    args = parser.parse_args()
    if args.poses < 15:
        parser.error("--poses 至少 15，以保留三个独立检查姿态")
    result = run(args.output, seed=args.seed, poses=args.poses)
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "offline_checks_passed": result["offline_checks_passed"],
                "enterprise_measured": False,
            },
            ensure_ascii=False,
        )
    )
    return 0 if result["offline_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
