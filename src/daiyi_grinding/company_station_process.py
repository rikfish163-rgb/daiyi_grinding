"""Nominal surface charts and isolated plant stock for photo-derived research CAD."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .workpiece_packages import load_workpiece_package


def surface_basis(normal):
    """Return right-handed tangent/tangent/normal axes in the CAD frame."""
    normal = np.asarray(normal, dtype=float)
    if (
        normal.shape != (3,)
        or not np.isfinite(normal).all()
        or not np.isclose(np.linalg.norm(normal), 1)
    ):
        raise ValueError("研究加工法向须为有限单位向量")
    tangent = (
        np.array([1.0, 0, 0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1, 0])
    )
    tangent -= normal * np.dot(tangent, normal)
    tangent /= np.linalg.norm(tangent)
    return np.column_stack([tangent, np.cross(normal, tangent), normal])


def cad_surface_distance(mesh, points):
    """Return metric CAD distances and normals with well-conditioned triangles.

    Trimesh's absolute degeneracy tolerance can reject micrometre-scale edges
    in a metric marching-tetrahedra mesh. Query in millimetres internally, then
    return metres; the source CAD and the admission tolerance stay unchanged.
    """
    import trimesh

    conditioned = mesh.copy()
    conditioned.apply_scale(1000)
    _, distances, faces = trimesh.proximity.closest_point_naive(
        conditioned, np.asarray(points) * 1000
    )
    return distances / 1000, mesh.face_normals[faces]


def surface_heights(mesh, xy, normal):
    """Project onto actual triangles along a declared CAD normal; retain holes."""
    xy = np.asarray(xy, dtype=float)
    basis = surface_basis(normal)
    triangles = (
        mesh.triangles[mesh.face_normals @ basis[:, 2] > 0.999999] @ basis
    )
    a, b, c = triangles.transpose(1, 0, 2)
    determinant = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (
        c[:, 0] - b[:, 0]
    ) * (a[:, 1] - c[:, 1])
    usable = np.abs(determinant) > 1e-14
    a, b, c, determinant = a[usable], b[usable], c[usable], determinant[usable]
    if not len(a):
        return np.full(len(xy), np.nan)
    heights = []
    for points in np.array_split(xy, max(1, len(xy) // 100 + 1)):
        first = (
            (b[:, 1] - c[:, 1]) * (points[:, None, 0] - c[:, 0])
            + (c[:, 0] - b[:, 0]) * (points[:, None, 1] - c[:, 1])
        ) / determinant
        second = (
            (c[:, 1] - a[:, 1]) * (points[:, None, 0] - c[:, 0])
            + (a[:, 0] - c[:, 0]) * (points[:, None, 1] - c[:, 1])
        ) / determinant
        third = 1 - first - second
        inside = (first >= -1e-7) & (second >= -1e-7) & (third >= -1e-7)
        z = first * a[:, 2] + second * b[:, 2] + third * c[:, 2]
        z[~inside] = -np.inf
        heights.append(np.max(z, axis=1))
    result = np.concatenate(heights)
    result[~np.isfinite(result)] = np.nan
    return result


def top_heights(mesh, xy):
    """Query the unchanged +Z chart for cup/dish compatibility."""
    return surface_heights(mesh, xy, [0, 0, 1])


def nominal_chart(package):
    """Find a complete exterior CAD face chart before adding synthetic stock."""
    import trimesh

    package = load_workpiece_package(package)
    if not package.declaration.get("research_mapping", {}).get("approximation"):
        raise ValueError("整站研究入口须显式选择照片近似研究包")
    mesh = trimesh.load_mesh(package.mesh_path, process=True)
    normal = np.asarray(
        package.declaration.get("research_chart_normal", [0, 0, 1]), dtype=float
    )
    basis = surface_basis(normal)
    projected = mesh.vertices @ basis
    triangles = mesh.triangles @ basis
    top = projected[:, 2].max()
    horizontal = (mesh.face_normals @ normal > 0.999999) & (
        np.max(np.abs(triangles[:, :, 2] - top), axis=1) < 1e-7
    )
    candidates = mesh.triangles_center[horizontal] @ basis
    if not len(candidates):
        raise ValueError("照片近似 CAD 在声明方向没有完整外侧平面")
    candidates = candidates[np.argsort(-candidates[:, 0], kind="stable")]
    grid = np.linspace(-0.0015, 0.0015, 13)
    u, v = np.meshgrid(grid, grid)
    offsets = np.c_[u.ravel(), v.ravel()]
    face_spans = np.ptp(triangles[horizontal, :, :2].reshape(-1, 2), axis=0)
    guard_axis = 0 if face_spans[0] > face_spans[1] * 1.5 else 1
    guards = np.zeros((2, 2))
    guards[:, guard_axis] = [-0.008, 0.008]
    for point in candidates:
        xy = point[:2] + np.vstack([offsets, guards])
        z = surface_heights(mesh, xy, normal)
        if np.isfinite(z).all() and np.allclose(z, top, atol=1e-7, rtol=0):
            center = point.copy()
            break
    else:
        raise ValueError("照片近似 CAD 没有完整平面加工及对照图")
    offsets = np.zeros((3, 3))
    offsets[:, 1 - guard_axis] = [-0.0006, 0, 0.0006]
    points = (center + offsets) @ basis.T
    return {
        "workpiece_id": package.workpiece_id,
        "coordinate_frame": package.coordinate_frame,
        "units": "m",
        "source": "exterior triangles along the declared CAD normal; no stock input",
        "surface_basis_workpiece": basis.tolist(),
        "cad_sha256": hashlib.sha256(
            package.mesh_path.read_bytes()
        ).hexdigest(),
        "paths": [
            {
                "segment_id": 1,
                "detection_id": 1,
                "kind": "burr",
                "coordinate_frame": package.coordinate_frame,
                "nominal_xyz": points.tolist(),
                "normal": normal.tolist(),
                "recipe": {"feed_mm_s": 7},
                "material_allowance_mm": package.cell.config["planning"][
                    "material_allowance_mm"
                ],
                "root_source": "CAD-only reproducible chart; fresh signed RGB-D confirmation required",
            }
        ],
        "guard_points": (
            np.c_[center[:2] + guards, np.full(2, top)] @ basis.T
        ).tolist(),
    }


def registered_targets(chart):
    """Freeze three process anchors and two CAD guard points before machining."""
    points = chart["paths"][0]["nominal_xyz"]
    return [
        {
            "id": 1,
            "kind": "burr",
            "points": points,
            "normals": [chart["paths"][0]["normal"]] * len(points),
        },
        {
            "id": 2,
            "kind": "normal",
            "points": chart["guard_points"],
            "normals": [chart["paths"][0]["normal"]]
            * len(chart["guard_points"]),
        },
    ]


def process_input(package, chart):
    """Supply synthetic plant parameters, separately from nominal control data."""
    package = load_workpiece_package(package)
    return {
        "workpiece_id": package.workpiece_id,
        "package_path": str(package.path),
        "coordinate_frame": package.coordinate_frame,
        "units": "m",
        "nominal_xyz": chart["paths"][0]["nominal_xyz"],
        "normal": chart["paths"][0]["normal"],
        "peak_height_mm": 0.65,
        "height_variation_mm": 0.02,
        "footprint_radius_mm": 1.5,
        "scope": "explicit_synthetic_process",
    }


def generate_process_stock(mesh_path, seed, profile):
    """Attach bounded positive stock to an explicit, validated research chart."""
    import trimesh

    try:
        package = load_workpiece_package(
            profile["workpiece_id"], package_path=profile["package_path"]
        )
        points = np.asarray(profile["nominal_xyz"], dtype=float)
        normal = np.asarray(profile["normal"], dtype=float)
        peak = float(profile["peak_height_mm"])
        variation = float(profile["height_variation_mm"])
        radius = float(profile["footprint_radius_mm"]) / 1000
        if (
            not package.declaration.get("research_mapping", {}).get(
                "approximation"
            )
            or package.mesh_path != Path(mesh_path).resolve()
            or profile["coordinate_frame"] != package.coordinate_frame
            or profile["units"] != "m"
            or profile["scope"] != "explicit_synthetic_process"
            or points.ndim != 2
            or points.shape[1] != 3
            or len(points) < 2
            or not np.isfinite(points).all()
            or normal.shape != (3,)
            or not np.array_equal(
                normal,
                package.declaration.get("research_chart_normal", [0, 0, 1]),
            )
            or not np.isfinite([peak, variation, radius]).all()
            or not 0 <= variation < peak
            or radius <= 0
        ):
            raise ValueError("研究余料的 CAD 身份、米制顶面图或正余量无效")
    except (KeyError, TypeError, OverflowError) as error:
        raise ValueError("研究余料输入不完整") from error
    mesh = trimesh.load_mesh(package.mesh_path, process=True)
    center = points.mean(axis=0)
    basis = surface_basis(normal)
    chart_center = center @ basis
    grid = np.linspace(-radius, radius, 29)
    u, v = np.meshgrid(grid, grid, indexing="ij")
    xy = chart_center[:2] + np.c_[u.ravel(), v.ravel()]
    z = surface_heights(mesh, xy, normal)
    if not np.isfinite(z).all() or not np.allclose(
        z, chart_center[2], atol=1e-7, rtol=0
    ):
        raise ValueError("研究余料图足迹超出实际 CAD 平面")
    base = np.c_[xy, z] @ basis.T
    height = peak + np.random.default_rng(seed).uniform(-variation, variation)
    heights = (
        height
        / 1000
        * np.maximum(0, 1 - (u.ravel() ** 2 + v.ravel() ** 2) / radius**2)
        ** 1.3
    )
    normals = np.tile(normal, (len(base), 1))
    vertices = base + normals * (heights - 0.00008)[:, None]
    faces = []
    for row in range(28):
        for col in range(28):
            first = row * 29 + col
            faces.extend(
                (
                    [first, first + 29, first + 30],
                    [first, first + 30, first + 1],
                )
            )
    return [
        (
            trimesh.Trimesh(vertices, faces, process=False),
            {
                "workpiece_id": package.workpiece_id,
                "kind": "burr",
                "label": 2,
                "region": "research_surface_chart",
                "surface_normal": normal.tolist(),
                "height_peak_mm": float(heights.max() * 1000 - 0.08),
                "nominal_plane_normal_workpiece": normal.tolist(),
                "nominal_plane_offset_m": float(center @ normal),
                **(
                    {"nominal_plane_z_m": float(center[2])}
                    if np.array_equal(normal, [0, 0, 1])
                    else {}
                ),
                "original_vertices": vertices.tolist(),
                "base_vertices": base.tolist(),
                "vertex_normals": normals.tolist(),
                "scope": "explicit_synthetic_process",
            },
        )
    ]
