"""Photo-informed metric proxies for the three company sample castings.

Only the approximate outer dimensions and visible topology come from the
sample overview. Wall thickness, bore sizes, hidden surfaces and all fixtures
are research assumptions. These meshes are neither measured CAD nor defect
ground truth. Materialization does not load MuJoCo or modify cell defaults.
"""

from __future__ import annotations

import hashlib
import io
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from . import project

SOURCE_DOCUMENT = (
    "feishu_docs/工件样品概况__wiki-PgR0wKBsZitEVtk7LSzchUaKn5c.md"
)
SOURCE_COLLECTION_ID = "company_sample_overview_20261019"
SAMPLE_SPECS = {
    "s01": {
        "label": "工件1 杯状壳体照片近似",
        "extents_mm": [120.0, 120.0, 69.0],
        "photos": ["215910", "215948", "215938"],
        "topology": "open_cup_with_small_offset_floor_aperture",
        "parameters_mm": {
            "wall_thickness": 7.0,
            "floor_thickness": 6.0,
            "mouth_inner_radius": 47.0,
            "floor_aperture_radius": 5.0,
            "floor_aperture_y": -33.0,
            "lip_depth": 11.0,
        },
        "normal_structures": [
            "杯口唇缘和四个圆钝凸耳保留；唇缘轴向厚11 mm、径向约10至13 mm。",
            "保留杯底及照片俯视中可见的偏心小孔；小孔尺寸和功能未经测量。",
        ],
    },
    "s02": {
        "label": "工件2 方圆盘照片近似",
        "extents_mm": [175.0, 175.0, 60.0],
        "photos": ["220703", "220623"],
        "topology": "rounded_square_flange_with_axial_through_bore",
        "parameters_mm": {
            "bore_radius": 9.0,
            "square_flange_thickness": 8.0,
            "skirt_radius": 82.0,
            "upper_lip_inner_radius": 64.0,
            "upper_lip_outer_radius": 75.0,
            "central_boss_radius": 18.0,
        },
        "normal_structures": [
            "保留方圆外法兰、圆形座、中心贯通孔及孔旁凸台；贯通孔名义直径18 mm。",
            "保留上环唇缘（内径128、外径150 mm）和连续裙边；照片破损薄边不作为正常CAD的一部分。",
        ],
    },
    "s03": {
        "label": "工件3 非对称腔壳照片近似",
        "extents_mm": [170.0, 150.0, 150.0],
        "photos": ["222144", "222119", "222108", "222100", "222044"],
        "topology": "asymmetric_connected_cavity_with_opposed_unequal_side_ports",
        "parameters_mm": {
            "large_port_inner_radius": 40.0,
            "large_port_outer_radius": 51.0,
            "small_port_inner_radius": 18.0,
            "small_port_outer_radius": 31.0,
            "side_flange_thickness": 10.0,
            "top_boss_radius": 10.0,
            "implicit_grid_spacing": 3.5,
        },
        "normal_structures": [
            "保留+Y大腔口、-Y小圆口和连通内部空腔；不把腔口填实为圆柱。",
            "保留非对称支承、底脚、孔口法兰及顶部圆柱凸台；这些结构均不标为缺陷。",
            "大口原语内/外径80/102 mm、小口36/62 mm、法兰厚10 mm；网格外廓拟合会缩放这些假设尺寸。",
        ],
    },
}


def _ring_solid(rings):
    """Join a closed sequence of equal-size rings into an oriented solid."""
    count = len(rings[0])
    faces = []
    for row in range(len(rings)):
        for col in range(count):
            a = row * count + col
            b = row * count + (col + 1) % count
            c = ((row + 1) % len(rings)) * count + (col + 1) % count
            d = ((row + 1) % len(rings)) * count + col
            faces.extend(((a, b, c), (a, c, d)))
    mesh = trimesh.Trimesh(np.vstack(rings), np.asarray(faces), process=True)
    mesh.fix_normals()
    return mesh


def _circle(radius, height, *, center=(0.0, 0.0), square=False, lobes=False):
    angle = np.linspace(0.0, 2 * np.pi, 128, endpoint=False)
    c, s = np.cos(angle), np.sin(angle)
    radial = np.full(128, radius, dtype=float)
    if square:
        radial /= (c**8 + s**8) ** (1 / 8)
    if lobes:
        radial -= 2.5 * (1 - np.maximum(np.cos(4 * angle), 0) ** 8)
    return np.column_stack(
        [center[0] + radial * c, center[1] + radial * s, np.full(128, height)]
    )


def _cup(parameters):
    p = parameters
    wall = p["wall_thickness"]
    hole = p["floor_aperture_radius"]
    center = (0.0, p["floor_aperture_y"])
    shoulder = 69 - p["lip_depth"]
    return _ring_solid(
        [
            _circle(48, 0),
            _circle(53, 7),
            _circle(54, shoulder),
            _circle(60, shoulder, lobes=True),
            _circle(60, 69, lobes=True),
            _circle(p["mouth_inner_radius"], 69),
            _circle(54 - wall, 12),
            _circle(45, p["floor_thickness"]),
            _circle(hole, p["floor_thickness"], center=center),
            _circle(hole, 0, center=center),
        ]
    )


def _square_dish(parameters):
    bore = parameters["bore_radius"]
    flange = parameters["square_flange_thickness"]
    return _ring_solid(
        [
            _circle(87.5, 0, square=True),
            _circle(87.5, flange, square=True),
            _circle(parameters["skirt_radius"], flange),
            _circle(80, 46),
            _circle(parameters["upper_lip_outer_radius"], 60),
            _circle(parameters["upper_lip_inner_radius"], 60),
            _circle(59, 43),
            _circle(22, 39),
            _circle(parameters["central_boss_radius"], 47),
            _circle(bore, 47),
            _circle(bore, 0),
        ]
    )


def _tetra_surface(values, axes):
    """Triangulate a scalar solid using conforming marching tetrahedra.

    Negative values are material. Shared grid-edge identities weld triangles
    before export, without requiring a Boolean or marching-cubes dependency.
    """
    offsets = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ]
    )
    cells = [
        values[
            dx : values.shape[0] - 1 + dx,
            dy : values.shape[1] - 1 + dy,
            dz : values.shape[2] - 1 + dz,
        ]
        for dx, dy, dz in offsets
    ]
    active = (np.minimum.reduce(cells) < 0) & (np.maximum.reduce(cells) > 0)
    origins = np.argwhere(active)
    corners = origins[:, None, :] + offsets
    corner_ids = np.ravel_multi_index(corners.transpose(2, 0, 1), values.shape)
    tetrahedra = np.array(
        [
            [0, 5, 1, 6],
            [0, 1, 2, 6],
            [0, 2, 3, 6],
            [0, 3, 7, 6],
            [0, 7, 4, 6],
            [0, 4, 5, 6],
        ]
    )
    ids = corner_ids[:, tetrahedra].reshape(-1, 4)
    flat = values.ravel()
    codes = ((flat[ids] < 0) * [1, 2, 4, 8]).sum(axis=1)
    triangle_edges = []
    for code in range(1, 15):
        rows = ids[codes == code]
        inside = [i for i in range(4) if code & (1 << i)]
        outside = [i for i in range(4) if not code & (1 << i)]
        if len(inside) in (1, 3):
            if len(inside) == 3:
                inside, outside = outside, inside
            edges = [(inside[0], other) for other in outside]
        else:
            a, b = inside
            c, d = outside
            quad = [(a, c), (a, d), (b, d), (b, c)]
            edges = [quad[i] for i in (0, 1, 2, 0, 2, 3)]
        triangle_edges.append(rows[:, edges].reshape(-1, 2))
    edges, inverse = np.unique(
        np.sort(np.vstack(triangle_edges), axis=1), axis=0, return_inverse=True
    )
    coordinates = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    endpoints = coordinates.reshape(-1, 3)[edges]
    weight = flat[edges[:, 0]] / (flat[edges[:, 0]] - flat[edges[:, 1]])
    vertices = (
        endpoints[:, 0] + weight[:, None] * np.diff(endpoints, axis=1)[:, 0]
    )
    mesh = trimesh.Trimesh(vertices, inverse.reshape(-1, 3), process=True)
    mesh.fix_normals()
    return mesh


def _side_housing(parameters):
    spacing = parameters["implicit_grid_spacing"]
    axes = [
        np.arange(-95, 96, spacing),
        np.arange(-85, 86, spacing),
        np.arange(-10, 166, spacing),
    ]
    x, y, z = np.meshgrid(*axes, indexing="ij")

    def ellipsoid(center, radii):
        return (
            np.sqrt(
                sum(
                    ((v - c) / r) ** 2
                    for v, c, r in zip((x, y, z), center, radii, strict=True)
                )
            )
            - 1
        ) * min(radii)

    def box(low, high):
        return np.maximum.reduce(
            [
                np.maximum(lo - v, v - hi)
                for v, lo, hi in zip((x, y, z), low, high, strict=True)
            ]
        )

    def side_cylinder(radius, low, high):
        return np.maximum.reduce(
            [np.hypot(x + 18, z - 90) - radius, low - y, y - high]
        )

    outer = np.minimum.reduce(
        [
            ellipsoid((-18, 0, 90), (65, 48, 60)),
            side_cylinder(48, 25, 56),
            side_cylinder(
                parameters["large_port_outer_radius"],
                55,
                55 + parameters["side_flange_thickness"],
            ),
            side_cylinder(28, -56, -25),
            side_cylinder(
                parameters["small_port_outer_radius"],
                -55 - parameters["side_flange_thickness"],
                -55,
            ),
            box((15, -23, 12), (72, 23, 48)),
            box((15, -75, 0), (85, 75, 14)),
            np.maximum(
                np.hypot(x + 30, y) - parameters["top_boss_radius"],
                np.maximum(135 - z, z - 150),
            ),
            np.maximum(np.hypot(x - 65, y) - 10, np.maximum(22 - z, z - 55)),
        ]
    )
    cavity = np.minimum.reduce(
        [
            ellipsoid((-18, 0, 90), (54, 39, 49)),
            side_cylinder(parameters["large_port_inner_radius"], 0, 85),
            side_cylinder(parameters["small_port_inner_radius"], -85, 0),
        ]
    )
    # An isovalue coincident with grid-aligned faces produces vanishing tetra
    # edges which collapse in STL float32. A 0.03125 mm inward offset separates
    # those intersections; the subsequently fitted outer envelope is unchanged.
    field = np.maximum(outer, -cavity) + 0.03125
    return _tetra_surface(field, axes)


def _fit_mesh(mesh, extents_mm):
    """Fit the stated approximate envelope; this is not physical calibration."""
    low, high = mesh.bounds.copy()
    scale = np.asarray(extents_mm) / (high - low)
    mesh.vertices = (mesh.vertices - (low + high) / 2) * scale
    mesh.vertices[:, 2] += extents_mm[2] / 2
    mesh.vertices /= 1000
    return scale, (low + high) / 2


def _root_candidates(mesh, key, scale, center, extents_mm):
    theta = np.linspace(0, 2 * np.pi, 49)
    c, s = np.cos(theta), np.sin(theta)
    if key == "s01":
        curves = [("upper_outer_joint", np.c_[54 * c, 54 * s, 58 + 0 * c])]
    elif key == "s02":
        curves = [("circular_skirt_edge", np.c_[82 * c, 82 * s, 8 + 0 * c])]
    else:
        curves = [
            (
                "large_side_flange_outer",
                np.c_[-18 + 51 * c, 60 + 0 * c, 90 + 51 * s],
            ),
            ("upper_interface", np.c_[-30 + 10 * c, 10 * s, 147 + 0 * c]),
        ]
    tree = cKDTree(mesh.triangles_center)
    records = []
    for name, points in curves:
        points = (points - center) * scale
        points[:, 2] += extents_mm[2] / 2
        points /= 1000
        _, indices = tree.query(points, k=12)
        triangles = mesh.triangles[indices].reshape(-1, 3, 3)
        projected = trimesh.triangles.closest_point(
            triangles, np.repeat(points, 12, axis=0)
        )
        projected = projected.reshape(-1, 12, 3)
        best = np.linalg.norm(projected - points[:, None, :], axis=2).argmin(
            axis=1
        )
        roots = projected[np.arange(len(points)), best]
        records.append(
            {
                "name": name,
                "points_m": roots.tolist(),
                "closed": True,
                "roi_bounds_m": [
                    (roots.min(axis=0) - 0.004).tolist(),
                    (roots.max(axis=0) + 0.004).tolist(),
                ],
                "status": "photo_unconfirmed_mesh_projected_hypothesis",
                "normal_stock_at_root": True,
                "removal_authorized": False,
                "purpose": "采集根部可见性和合成缺陷附着位置对照；不是实物去除边界。",
            }
        )
    return records


def _write_new_or_identical(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError(
                f"Refusing to replace an existing artifact: {path}"
            )
        return
    with path.open("xb") as stream:
        stream.write(content)


def _json_bytes(value):
    return (
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    ).encode()


def _research_scene(mesh_name, workpiece_id, bounds):
    root = ET.Element("mujoco", model=f"{workpiece_id}_isolated_research")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", gravity="0 0 0")
    assets = ET.SubElement(root, "asset")
    ET.SubElement(assets, "mesh", name="sample_mesh", file=mesh_name)
    world = ET.SubElement(root, "worldbody")
    body = ET.SubElement(world, "body", name=f"workpiece_{workpiece_id}")
    ET.SubElement(
        body,
        "geom",
        name="wp_0",
        type="mesh",
        mesh="sample_mesh",
        contype="0",
        conaffinity="0",
        rgba="0.55 0.48 0.39 1",
    )
    ET.SubElement(
        body,
        "geom",
        name="conservative_envelope",
        type="box",
        size=" ".join(str(v) for v in (bounds[1] - bounds[0]) / 2 + 0.001),
        pos=" ".join(str(v) for v in bounds.mean(axis=0)),
        group="3",
        rgba="0.4 0.7 0.8 0.12",
    )
    ET.indent(root)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def materialize_sample_castings(output, *, variants_per_family=0):
    """Write three nominal packages and optional deterministic family variants.

    Args:
        output: New artifact directory. Identical re-materialization is allowed;
            differing existing artifacts are never overwritten.
        variants_per_family: Nonnegative count in addition to each nominal.
            All variants must share their nominal's ``source_family_id`` when
            splitting datasets. They are synthetic shapes, not physical parts.

    Returns:
        Records with absolute ``mesh_path`` and ``package_path``, compatible with
        dataset_pipeline and scaled_dataset. Package-internal paths are relative.
        ``wp_s01.json`` through ``wp_s03.json`` are always the nominal packages.
        Independent XML scenes use a padded solid AABB for conservative exterior
        collision; this deliberately blocks cavity entry. No station registration
        or real gripper transform is claimed or installed.
    """
    if type(variants_per_family) is not int or variants_per_family < 0:
        raise ValueError("variants_per_family must be a nonnegative integer")
    target = Path(output).resolve()
    target.mkdir(parents=True, exist_ok=True)
    records = []
    builders = {"s01": _cup, "s02": _square_dish, "s03": _side_housing}
    for key, spec in SAMPLE_SPECS.items():
        for variant in range(variants_per_family + 1):
            workpiece_id = key if variant == 0 else f"{key}v{variant:03d}"
            variant_id = "nominal" if variant == 0 else f"v{variant:03d}"
            parameters = dict(spec["parameters_mm"])
            extents = np.asarray(spec["extents_mm"], dtype=float)
            if variant:
                rng = np.random.default_rng(int(key[1:]) * 100000 + variant)
                extents *= rng.uniform(0.94, 1.06, 3)
                for name in parameters:
                    if name != "implicit_grid_spacing":
                        parameters[name] *= float(rng.uniform(0.94, 1.06))
            mesh = builders[key](parameters)
            scale, center = _fit_mesh(mesh, extents)
            if (
                not mesh.is_watertight
                or not mesh.is_winding_consistent
                or mesh.volume <= 0
            ):
                raise ValueError(f"Invalid sample solid: {workpiece_id}")
            stem = f"wp_{workpiece_id}"
            mesh_path = target / f"{stem}_c0.stl"
            stl = mesh.export(file_type="stl")
            round_trip = trimesh.load_mesh(
                io.BytesIO(stl), file_type="stl", process=True
            )
            if (
                not round_trip.is_watertight
                or not round_trip.is_winding_consistent
            ):
                raise ValueError(
                    f"STL quantization broke the sample solid: {workpiece_id}"
                )
            if len(round_trip.split(only_watertight=False)) != 1:
                raise ValueError(
                    f"Sample casting must be a single solid: {workpiece_id}"
                )
            roots = _root_candidates(mesh, key, scale, center, extents)
            coordinate_frame = f"workpiece_{workpiece_id}"
            geometry = {
                "schema_version": "daiyi-sample-geometry-v1",
                "workpiece_id": workpiece_id,
                "source_family_id": f"{SOURCE_COLLECTION_ID}_{key}",
                "units": "m",
                "coordinate_frame": coordinate_frame,
                "origin": "XY外廓包围盒中心，名义模型最低点Z=0；右手系。",
                "axes": {
                    "+Z": "杯口/盘顶方向；s03为支承向顶部凸台方向",
                    "+Y": "s03大腔口方向，-Y为小口；s01/s02为人为周向零位",
                },
                "outer_extents_mm": extents.tolist(),
                "topology": spec["topology"],
                "normal_structures": spec["normal_structures"],
                "candidate_roots": roots,
                "parameters_mm_before_envelope_fit": parameters,
                "envelope_fit_scale_xyz": scale.tolist(),
                "parameters_are_measured": False,
                "unobserved_details": [
                    "内径、壁厚、底厚、圆角、精确凸台和背面结构按研究假设近似。",
                    "照片中的锈蚀和未确认薄片未写入正常CAD；需实物确认其根部和保留/去除边界。",
                    "外廓来自约尺寸，逐轴拟合不构成标定；坐标与企业图纸、相机、夹具均未配准。",
                ],
            }
            payload = {
                "schema_version": "daiyi-photo-sample-package-v1",
                "workpiece_id": workpiece_id,
                "package_id": f"photo_sample_{workpiece_id}",
                "label": spec["label"],
                "mesh_path": mesh_path.name,
                "units": "m",
                "coordinate_frame": coordinate_frame,
                "cad_source": "company_sample_photo_parametric_proxy",
                "cad_sha256": hashlib.sha256(stl).hexdigest(),
                "source_collection_id": SOURCE_COLLECTION_ID,
                "source_family_id": geometry["source_family_id"],
                "nominal_workpiece_id": key,
                "variant_id": variant_id,
                "variant_is_physical_sample": False,
                "split_group": geometry["source_family_id"],
                "source_document": SOURCE_DOCUMENT,
                "source_document_sha256": hashlib.sha256(
                    (project.ROOT / SOURCE_DOCUMENT).read_bytes()
                ).hexdigest(),
                "source_photos": [
                    f"IMG_20261019_{name}.jpg" for name in spec["photos"]
                ],
                "bounds_m": mesh.bounds.tolist(),
                "extents_mm": extents.tolist(),
                "source_approximate_extents_mm": spec["extents_mm"],
                "geometry_path": f"{stem}_geometry.json",
                "geometry_notes": geometry,
                "protected_zones": [],
                "protected_zone_status": "No measured process protection supplied; normal CAD is retained stock.",
                "real_grasp_calibrated": False,
                "physical_changeover_validated": False,
                "research_simulation": {
                    "scene_path": f"{stem}_research.xml",
                    "simulation_only": True,
                    "collision": {
                        "type": "padded_outer_aabb",
                        "padding_m": 0.001,
                        "cavity_entry_supported": False,
                    },
                    "fixture": {
                        "mode": "isolated_fixed_body",
                        "measured": False,
                        "gripper_from_workpiece": None,
                        "note": "无实体夹持；工位适配须另选三位数字仿真别名、研究场景和夹持假设。",
                    },
                    "mujoco_lock": "runs/enterprise_offline_20261123/mujoco.lock",
                },
            }
            _write_new_or_identical(mesh_path, stl)
            _write_new_or_identical(
                target / f"{stem}_geometry.json", _json_bytes(geometry)
            )
            _write_new_or_identical(
                target / f"{stem}_research.xml",
                _research_scene(mesh_path.name, workpiece_id, mesh.bounds),
            )
            _write_new_or_identical(
                target / f"{stem}.json", _json_bytes(payload)
            )
            records.append(
                {
                    "workpiece_id": workpiece_id,
                    "package_id": payload["package_id"],
                    "package_path": str(target / f"{stem}.json"),
                    "mesh_path": str(mesh_path),
                    "geometry_path": str(target / f"{stem}_geometry.json"),
                    "scene_path": str(target / f"{stem}_research.xml"),
                    "source_family_id": payload["source_family_id"],
                    "variant_id": variant_id,
                    "vertices": len(mesh.vertices),
                    "faces": len(mesh.faces),
                    "extents_mm": extents.tolist(),
                }
            )
    return records
