"""Explicit research mappings from company photo approximations into the cell.

The 901--903 identifiers are local simulation packages, never company part
numbers. Original sample vertices stay in metres in their source CAD frame.
All generated declarations, tooling and source scenes live in run storage.
"""

from __future__ import annotations

import copy
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .project import ROOT
from .workpiece_packages import load_workpiece_package

RUN_ROOT = ROOT / "runs/enterprise_offline_20261123/company_expansion_20261202"
SAMPLE_DIRECTORY = RUN_ROOT / "sample_cads"
RESEARCH_IDS = {"s01": "901", "s02": "902", "s03": "903"}
SOURCE_SCENE = ROOT / "assets/ier220_workstation/scene.xml"


def _save(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _numbers(values):
    return " ".join(f"{value:.12g}" for value in np.asarray(values).ravel())


def _reference(path):
    path = Path(path).resolve()
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _section_intersections(mesh, height, axis, coordinate):
    """Intersect a real CAD horizontal section with a second datum plane."""
    import trimesh

    section = trimesh.intersections.mesh_plane(mesh, [0, 0, 1], [0, 0, height])
    distances = section[:, :, axis] - coordinate
    crosses = distances[:, 0] * distances[:, 1] <= 0
    lines, distances = section[crosses], distances[crosses]
    usable = np.abs(distances[:, 1] - distances[:, 0]) > 1e-10
    lines, distances = lines[usable], distances[usable]
    return (
        lines[:, 0]
        + (lines[:, 1] - lines[:, 0])
        * (-distances[:, 0] / (distances[:, 1] - distances[:, 0]))[:, None]
    )


def _research_gripper(output, mesh, grip, sample_id):
    """Build a visible side fork with matching convex pieces and jaw contact.

    The fork sits outside the cup walls. Parallel pads touch the two outer
    Y tangencies; an ideal rigid grasp stands for unmeasured jaw actuation.
    Its upper stem stays lateral to the top machining patch.
    """
    import trimesh

    bounds = mesh.bounds
    center = bounds[:, :2].mean(axis=0)
    top = bounds[1, 2]
    middle = bounds[0, 2] + np.ptp(bounds[:, 2]) * 0.4
    if sample_id == "s03":
        center[0] = bounds[1, 0] - 0.030
        middle = bounds[0, 2] + 0.0105
    intersections = _section_intersections(mesh, middle, 0, center[0])
    if len(intersections) < 2:
        raise ValueError("研究侧夹在该 CAD 中截面没有成对实际接触点")
    contacts = intersections[
        [intersections[:, 1].argmin(), intersections[:, 1].argmax()]
    ]
    left_y, right_y = contacts[:, 1]
    side = bounds[0, 0] - 0.08
    thickness = 0.003 if sample_id == "s03" else 0.018
    wrist = np.linalg.solve(grip[:3, :3], -grip[:3, 3])
    specifications = [
        (
            "fork_crossbar",
            [side, (left_y + right_y) / 2, middle],
            [0.018, right_y - left_y + 0.04, thickness],
        ),
        (
            "fork_left",
            [(side + center[0]) / 2, left_y - 0.01, middle],
            [center[0] - side + 0.018, 0.012, thickness],
        ),
        (
            "fork_right",
            [(side + center[0]) / 2, right_y + 0.01, middle],
            [center[0] - side + 0.018, 0.012, thickness],
        ),
        (
            "jaw_left",
            [center[0], left_y - 0.004, middle],
            [0.028, 0.008, 0.004 if sample_id == "s03" else 0.006],
        ),
        (
            "jaw_right",
            [center[0], right_y + 0.004, middle],
            [0.028, 0.008, 0.004 if sample_id == "s03" else 0.006],
        ),
        ("wrist_flange", wrist, [0.065, 0.065, 0.018]),
    ]
    meshes = []
    for name, position, extent in specifications:
        mesh = trimesh.creation.box(extents=extent)
        mesh.apply_translation(position)
        meshes.append((name, mesh))
    start = wrist - [0, 0, 0.01]
    end = np.array([side, center[1], middle])
    stem = trimesh.creation.cylinder(
        radius=0.012, segment=np.array([start, end]), sections=12
    )
    meshes.append(("fork_stem", stem))
    files = []
    centers, volumes = [], []
    for name, mesh in meshes:
        mesh.apply_transform(grip)
        centers.append(mesh.center_mass)
        volumes.append(mesh.volume)
        path = output / f"research_{name}.stl"
        mesh.export(path)
        files.append(str(path.resolve()))
    return files, {
        "kind": "research_parallel_side_fork",
        "mass_kg": 4.0,
        "measured": False,
        "jaw_actuation": "ideal rigid weld, not measured or controller certified",
        "contact": "two outer Y tangencies below the top rim",
        "contact_points_workpiece_m": contacts.tolist(),
        "contact_source": "actual CAD horizontal-section intersections; s03 grips the base instead of its thin cavity wall",
        "cad_bounds_m": bounds.tolist(),
        "top_m": float(top),
        "center_of_mass_gripper_m": np.average(
            centers, weights=volumes, axis=0
        ).tolist(),
    }


def prepare_package(sample_id, output, *, sample_directory=SAMPLE_DIRECTORY):
    """Materialize one strict numeric package without changing registration.

    Args:
        sample_id: Explicit photo-geometry identity, s01, s02 or s03.
        output: A new package directory. Existing packages are never replaced.
        sample_directory: Directory containing wp_sXX_c0.stl and wp_sXX.json.

    Returns:
        Validated WorkpiecePackage with an explicit non-enterprise mapping.
    """
    import trimesh

    if sample_id not in RESEARCH_IDS:
        raise ValueError("未登记的照片近似研究工件")
    sample_directory = Path(sample_directory).resolve()
    mesh_path = sample_directory / f"wp_{sample_id}_c0.stl"
    source_json = sample_directory / f"wp_{sample_id}.json"
    if not mesh_path.is_file() or not source_json.is_file():
        raise ValueError("照片近似 CAD 及其来源声明均须先生成")
    source = json.loads(source_json.read_text())
    if (
        source.get("units") != "m"
        or source.get("workpiece_id") != sample_id
        or source.get("coordinate_frame") != f"workpiece_{sample_id}"
        or source.get("cad_sha256")
        != hashlib.sha256(mesh_path.read_bytes()).hexdigest()
    ):
        raise ValueError("照片近似 CAD 的身份、米制坐标或内容摘要不一致")
    mesh = trimesh.load_mesh(mesh_path, process=True)
    bounds = np.asarray(mesh.bounds)
    if not np.isfinite(bounds).all() or np.any(np.ptp(bounds, axis=0) <= 0):
        raise ValueError("照片近似 CAD 边界无效")
    expected_extents = {
        "s01": [0.120, 0.120, 0.069],
        "s02": [0.175, 0.175, 0.060],
        "s03": [0.170, 0.150, 0.150],
    }
    if not np.allclose(
        np.ptp(bounds, axis=0), expected_extents[sample_id], atol=0.0001, rtol=0
    ):
        raise ValueError("照片近似 CAD 与已声明的名义尺寸不符")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    research_id = RESEARCH_IDS[sample_id]
    original = load_workpiece_package("097")
    row = copy.deepcopy(original.declaration)
    frame = f"workpiece_{research_id}"
    center = bounds[:, :2].mean(axis=0)
    wrist = np.r_[
        center - [np.ptp(bounds[:, 0]) / 2 + 0.2, 0], bounds[1, 2] + 0.12
    ]
    loading_rotation = np.diag([-1.0, -1, 1])
    grip = np.eye(4)
    grip[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    if sample_id == "s03":
        # Keep the fork distal to the robot flange (+gripper Z). Placing the
        # stem above the housing would point it back through links 4 and 5.
        wrist = np.array([bounds[0, 0] - 0.08, 0, bounds[0, 2] - 0.18])
        loading_rotation = np.array([[0.0, -1, 0], [0, 0, -1], [1, 0, 0]])
        original_world_gripper = np.diag([-1.0, -1, 1]) @ grip[:3, :3].T
        grip[:3, :3] = original_world_gripper.T @ loading_rotation
    grip[:3, 3] = -grip[:3, :3] @ wrist
    gripper_files, tooling = _research_gripper(output, mesh, grip, sample_id)
    cell = copy.deepcopy(original.cell.config)
    loading = np.array([-0.4, -1.8, 0.76 - bounds[0, 2]])
    if sample_id == "s03":
        loading[2] = 1.02 - wrist[0]
        cell["turntable"]["disk_offset_m"] = 0.615 - loading[2]
    target = loading + loading_rotation @ bounds.mean(axis=0)
    cell["workpiece"] = (
        f"photo approximation {sample_id}, research {research_id}"
    )
    cell["camera"].update(
        position_world_m=(target + [0, 0.34, 0.32]).tolist(),
        target_world_m=target.tolist(),
        pose_source="research fixed camera; no measured calibration",
    )
    cell["turntable"]["axis_world_m"] = loading.tolist()
    # Preserve the supplied 097 staging wrist pose while changing the carried
    # object's datum and lateral jaw offset. This is a research layout input.
    staging = np.eye(4)
    staging[:3, :3] = np.diag([-1, -1, 1])
    staging[:3, 3] = [-0.6, -0.65, 1.10]
    original_grip = original.grasp_frames()[0]
    cell["planning"]["staging_position_world_m"] = (
        staging @ np.linalg.inv(original_grip) @ grip
    )[:3, 3].tolist()
    cell_path = output / "cell.json"
    _save(cell_path, cell)
    scene = ET.parse(SOURCE_SCENE).getroot()
    scene.find("compiler").set("meshdir", str(SOURCE_SCENE.parent / "meshes"))
    assets = scene.find("asset")
    assets.find("mesh[@name='wp_097_m0']").set("file", str(mesh_path))
    assets.find("material[@name='wp_097_mat0']").set(
        "name", f"wp_{research_id}_mat0"
    )
    workpiece = scene.find(".//body[@name='workpiece_097']")
    workpiece.set("name", frame)
    workpiece.find("geom[@name='wp_0']").set(
        "material", f"wp_{research_id}_mat0"
    )
    mass = {"s01": 1.5, "s02": 2.5, "s03": 4.0}[sample_id]
    extents = np.ptp(bounds, axis=0)
    inertia = (
        mass
        / 12
        * np.array(
            [
                extents[1] ** 2 + extents[2] ** 2,
                extents[0] ** 2 + extents[2] ** 2,
                extents[0] ** 2 + extents[1] ** 2,
            ]
        )
    )
    payload = workpiece.find("inertial")
    payload.set("mass", str(mass))
    payload.set("pos", _numbers(bounds.mean(axis=0)))
    payload.set("diaginertia", _numbers(inertia))
    workpiece.find("site[@name='workpiece_datum']").set(
        "pos", _numbers([*center, bounds[0, 2]])
    )
    workpiece.find("site[@name='workpiece_top']").set(
        "pos", _numbers([*center, bounds[1, 2]])
    )
    gripper = scene.find(".//body[@name='grinding_gripper']")
    for geom in list(gripper.findall("geom")):
        if geom.get("name") not in {"grip_board_col", "grip_frame_col"}:
            gripper.remove(geom)
    for index, path in enumerate(gripper_files):
        name = f"research_grip_{index}"
        ET.SubElement(assets, "mesh", name=name, file=path, inertia="shell")
        ET.SubElement(
            gripper,
            "geom",
            name=name,
            type="mesh",
            mesh=name,
            rgba="0.24 0.43 0.55 1",
            contype="0",
            conaffinity="0",
            mass="0",
        )
    gripper_inertial = gripper.find("inertial")
    gripper_inertial.set("mass", str(tooling["mass_kg"]))
    gripper_inertial.set(
        "pos", _numbers(grip[:3, :3] @ (wrist + [0.07, 0, -0.05]) + grip[:3, 3])
    )
    if sample_id == "s03":
        gripper_inertial.set(
            "pos", _numbers(tooling["center_of_mass_gripper_m"])
        )
    gripper_inertial.set("diaginertia", "0.04 0.04 0.04")
    fixture = scene.find(".//body[@name='base_fixture']")
    for child in list(fixture):
        fixture.remove(child)
    # Open centre admits the side fork; separated pads support the lower face.
    for side in () if sample_id == "s03" else (-1, 1):
        ET.SubElement(
            fixture,
            "geom",
            name=f"fix_research_post_{side}",
            type="box",
            pos=_numbers(
                [
                    center[0] + side * (extents[0] / 2 + 0.025),
                    center[1],
                    bounds[0, 2] - 0.08,
                ]
            ),
            size="0.012 0.020 0.080",
            rgba="0.36 0.42 0.5 1",
            contype="1",
            conaffinity="11",
        )
        ET.SubElement(
            fixture,
            "geom",
            name=f"fix_research_pad_{side}",
            type="box",
            pos=_numbers(
                [
                    center[0] + side * (extents[0] / 2 - 0.012),
                    center[1],
                    bounds[0, 2] - 0.006,
                ]
            ),
            size="0.026 0.018 0.006",
            rgba="0.38 0.46 0.55 1",
            contype="1",
            conaffinity="11",
        )
    if sample_id == "s03":
        support_points = []
        bottom = 0.629 - loading[2]
        for side in (-1, 1):
            y, z = side * 0.05, 0.0035
            intersections = _section_intersections(mesh, z, 1, y)
            if not len(intersections):
                raise ValueError("侧置壳体底板没有实际托座接触面")
            point = intersections[intersections[:, 0].argmin()]
            support_points.append(point.tolist())
            top = point[0] - 0.008
            ET.SubElement(
                fixture,
                "geom",
                name=f"fix_research_post_{side}",
                type="box",
                pos=_numbers([(bottom + top) / 2, y, z]),
                size=_numbers([(top - bottom) / 2, 0.010, 0.002]),
                rgba="0.36 0.42 0.5 1",
                contype="1",
                conaffinity="11",
            )
            ET.SubElement(
                fixture,
                "geom",
                name=f"fix_research_pad_{side}",
                type="box",
                pos=_numbers([point[0] - 0.004, y, z]),
                size="0.004 0.012 0.002",
                rgba="0.38 0.46 0.55 1",
                contype="1",
                conaffinity="11",
            )
        tooling["fixture_support_points_workpiece_m"] = support_points
        tooling["fixture_rotation"] = (
            "co-rotates with the measured inspection turntable; supports remain paired during all six views"
        )
        ET.SubElement(
            fixture,
            "inertial",
            mass="6",
            pos=_numbers([(bottom + top) / 2, 0, 0.0035]),
            diaginertia="0.01 0.18 0.18",
        )
    scene_path = output / "source_scene.xml"
    ET.indent(scene, space="  ")
    scene_path.write_text(ET.tostring(scene, encoding="unicode") + "\n")
    row.update(
        workpiece_id=research_id,
        label=f"研究 {research_id} · 公司照片近似 {sample_id}（非企业料号）",
        coordinate_frame=frame,
        body_name=frame,
        material_name=f"wp_{research_id}_mat0",
        cad_path=str(mesh_path),
        scene_path=str(scene_path),
        cell_config_path=str(cell_path),
        fixture_id=f"research_open_side_cradle_{sample_id}",
        loading_position_world_m=loading.tolist(),
        bounds_m=bounds.tolist(),
        grasp_setups=[
            {
                "name": "original",
                "gripper_from_workpiece": grip.tolist(),
                "loading_rotation_world": loading_rotation.tolist(),
                "simulation_only": True,
            }
        ],
        protected_zones=[],
        collision={
            "cache_path": None,
            "slice_boundaries_m": np.linspace(
                bounds[0, 2] - 1e-6, bounds[1, 2] + 1e-6, 5
            ).tolist(),
            "angular_slices": 24,
        },
        research_gripper_collision_meshes=gripper_files,
        research_fixture_on_turntable=sample_id == "s03",
        research_chart_normal=[1, 0, 0] if sample_id == "s03" else [0, 0, 1],
        research_mapping={
            "sample_id": sample_id,
            "research_workpiece_id": research_id,
            "is_enterprise_part_number": False,
            "approximation": True,
            "source_declaration": _reference(source_json),
            "source_cad": _reference(mesh_path),
            "coordinate_mapping": "identity; original metric vertices preserved",
        },
        research_tooling=tooling,
        payload_assumption={
            "mass_kg": mass,
            "principal_inertia_kg_m2": inertia.tolist(),
            "source": "independent box envelope assumption; not measured",
            "measured": False,
        },
        grasp_provenance="research side fork and open loading cradle; ideal rigid jaw weld; no physical validation",
        protected_zone_status="no enterprise protected surfaces supplied for photo approximations; loading supports remain collision constraints and independent top guards are remeasured",
    )
    path = output / f"wp_{research_id}.json"
    _save(path, row)
    return load_workpiece_package(research_id, package_path=path)
