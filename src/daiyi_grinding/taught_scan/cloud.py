"""Rigid fusion retains raw witnesses; root admission never uses voxel means."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def rigid_transform(value, name):
    """Validate an optical-to-parent rigid transform expressed in meters."""
    matrix = np.asarray(value, dtype=float)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-9)
        or not np.allclose(
            matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-7
        )
        or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-7)
    ):
        raise ValueError(f"{name} 须为米制刚体变换")
    return matrix.copy()


@dataclass(frozen=True)
class CapturedView:
    """One settled measurement; requested joints cannot replace camera feedback.

    Depth is optical forward Z in meters. ``T_workpiece_camera`` and
    ``T_world_camera`` are sampled from the same integrated state as the depth.
    The CAD reference mask identifies the nominal workpiece, without defect
    labels or generated roots.
    """

    view_id: str
    rgb: np.ndarray
    depth: np.ndarray
    reference_depth: np.ndarray
    reference_object_mask: np.ndarray
    K: np.ndarray
    T_workpiece_camera: np.ndarray
    T_world_camera: np.ndarray
    actual_q: np.ndarray
    requested_q: np.ndarray
    simulation_time_s: float

    def __post_init__(self):
        shape = np.asarray(self.depth).shape
        if (
            len(shape) != 2
            or np.asarray(self.rgb).shape != (*shape, 3)
            or np.asarray(self.reference_depth).shape != shape
            or np.asarray(self.reference_object_mask).shape != shape
        ):
            raise ValueError("采集 RGB、深度与 CAD 掩膜形状须一致")
        intrinsics = np.asarray(self.K, dtype=float)
        if (
            intrinsics.shape != (3, 3)
            or not np.isfinite(intrinsics).all()
            or intrinsics[0, 0] <= 0
            or intrinsics[1, 1] <= 0
            or not np.allclose(intrinsics[2], [0, 0, 1])
        ):
            raise ValueError("采集相机内参非法")
        object.__setattr__(self, "K", intrinsics.copy())
        for name in ("T_workpiece_camera", "T_world_camera"):
            object.__setattr__(
                self, name, rigid_transform(getattr(self, name), name)
            )
        for name in ("actual_q", "requested_q"):
            joints = np.asarray(getattr(self, name), dtype=float)
            if joints.shape != (6,) or not np.isfinite(joints).all():
                raise ValueError(f"{name} 须为六个有限弧度关节读数")
            object.__setattr__(self, name, joints.copy())
        if (
            not isinstance(self.view_id, str)
            or not self.view_id
            or not np.isfinite(self.simulation_time_s)
            or self.simulation_time_s < 0
        ):
            raise ValueError("采集须带有效视角身份与反馈时刻")

    @property
    def valid(self):
        """Actual sensor returns on the registered nominal workpiece."""
        return (
            np.isfinite(self.depth)
            & (self.depth > 0.05)
            & (self.depth < 10)
            & np.asarray(self.reference_object_mask, dtype=bool)
        )

    def save(self, path):
        """Persist raw samples and the feedback needed to reproduce fusion."""
        np.savez_compressed(
            path,
            view_id=np.asarray(self.view_id),
            rgb=self.rgb,
            depth=self.depth,
            reference_depth=self.reference_depth,
            reference_object_mask=self.reference_object_mask,
            K=self.K,
            T_workpiece_camera=self.T_workpiece_camera,
            T_world_camera=self.T_world_camera,
            actual_q=self.actual_q,
            requested_q=self.requested_q,
            simulation_time_s=np.asarray(self.simulation_time_s),
        )

    @classmethod
    def load(cls, path: Path):
        """Read the public sensor artifact, without evaluator geometry."""
        with np.load(path, allow_pickle=False) as data:
            return cls(
                **{
                    name: (
                        str(data[name].item())
                        if name == "view_id"
                        else float(data[name])
                        if name == "simulation_time_s"
                        else data[name].copy()
                    )
                    for name in cls.__dataclass_fields__
                }
            )


@dataclass(frozen=True)
class FusedCloud:
    """Raw workpiece points, camera pixels and a separate display voxel cloud."""

    points: np.ndarray
    view_indices: np.ndarray
    pixels: np.ndarray
    voxel_points: np.ndarray
    voxel_indices: np.ndarray
    voxel_counts: np.ndarray

    def __post_init__(self):
        if (
            np.asarray(self.points).shape != (len(self.view_indices), 3)
            or np.asarray(self.pixels).shape != (len(self.points), 2)
            or np.asarray(self.voxel_indices).shape != (len(self.points),)
            or np.asarray(self.voxel_points).shape
            != (len(self.voxel_counts), 3)
            or not np.isfinite(self.points).all()
            or not np.isfinite(self.voxel_points).all()
            or np.any(self.view_indices < 0)
            or np.any(self.voxel_indices < 0)
            or (
                len(self.voxel_indices)
                and self.voxel_indices.max() >= len(self.voxel_points)
            )
            or int(np.sum(self.voxel_counts)) != len(self.points)
        ):
            raise ValueError("融合点云与原始见证索引须一致且有限")

    def save(self, path):
        """Keep raw witnesses alongside each voxel's membership."""
        np.savez_compressed(
            path,
            **{name: getattr(self, name) for name in self.__dataclass_fields__},
        )

    @classmethod
    def load(cls, path):
        """Read raw witnesses without replacing them with display centroids."""
        with np.load(path, allow_pickle=False) as data:
            return cls(
                **{name: data[name].copy() for name in cls.__dataclass_fields__}
            )


def fuse_views(views, voxel_size_m=0.0005, voxel_origin_m=(0, 0, 0)):
    """Transform actual camera samples and retain every original support point."""
    from ..perception import unproject

    if not np.isfinite(voxel_size_m) or voxel_size_m <= 0:
        raise ValueError("融合网格尺寸须为正米数")
    origin = np.asarray(voxel_origin_m, float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("融合网格起点须为三个有限米制坐标")
    parts, identities, pixels = [], [], []
    for index, view in enumerate(views):
        selected = np.argwhere(view.valid)
        measured = unproject(view.depth, view.K, view.T_workpiece_camera)
        parts.append(measured[tuple(selected.T)])
        identities.append(np.full(len(selected), index, dtype=np.int32))
        pixels.append(selected.astype(np.int32))
    points = np.concatenate(parts) if parts else np.empty((0, 3))
    view_indices = (
        np.concatenate(identities) if identities else np.empty(0, np.int32)
    )
    raw_pixels = (
        np.concatenate(pixels) if pixels else np.empty((0, 2), np.int32)
    )
    if not len(points):
        return FusedCloud(
            points,
            view_indices,
            raw_pixels,
            points.copy(),
            np.empty(0, np.int32),
            np.empty(0, np.int32),
        )
    keys = np.floor((points - origin) / voxel_size_m).astype(np.int64)
    _, inverse, counts = np.unique(
        keys, axis=0, return_inverse=True, return_counts=True
    )
    sums = np.zeros((len(counts), 3))
    np.add.at(sums, inverse, points)
    return FusedCloud(
        points,
        view_indices,
        raw_pixels,
        sums / counts[:, None],
        inverse.astype(np.int32),
        counts,
    )


@dataclass(frozen=True)
class RootSupportPolicy:
    """The recorded 2026-11-24 local root check, without threshold fitting.

    These dimensions came from sample 01's local window. Their use on simulated
    097 is a conservative experiment, not a calibrated machining guarantee.
    """

    axial_half_width_m: float = 0.00025
    cross_section_radius_m: float = 0.00065
    sample_spacing_m: float = 0.00025

    def __post_init__(self):
        if any(
            not np.isfinite(value) or value <= 0
            for value in (
                self.axial_half_width_m,
                self.cross_section_radius_m,
                self.sample_spacing_m,
            )
        ):
            raise ValueError("根部支持检查须使用有限正距离")


def _sample_polyline(points, spacing):
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = np.r_[True, lengths > 1e-12]
    points = points[keep]
    if len(points) < 2:
        raise ValueError("根部候选须有两个不同点")
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    distances = np.linspace(0, arc[-1], int(np.ceil(arc[-1] / spacing)) + 1)
    sampled = np.column_stack(
        [np.interp(distances, arc, points[:, axis]) for axis in range(3)]
    )
    tangent = np.gradient(sampled, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-12)
    return sampled, tangent, distances


def split_supported_root(path, cloud: FusedCloud, policy=RootSupportPolicy()):
    """Cut unsupported sections before fitting, including between coarse knots.

    A support witness must lie in the local axial slab and near the root in its
    normal cross section. Points on the rest of that cross section cannot bridge
    a missing root. Voxel centroids and projected CAD points are never witnesses.
    """
    points = np.asarray(path, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or len(points) < 2
        or not np.isfinite(points).all()
    ):
        raise ValueError("根部候选须为有限 Nx3 米制折线")
    sampled, tangent, distances = _sample_polyline(
        points, policy.sample_spacing_m
    )
    witness = np.full(len(sampled), -1, dtype=int)
    cross_distance = np.full(len(sampled), np.nan)
    if len(cloud.points):
        tree = cKDTree(cloud.points)
        radius = np.hypot(
            policy.axial_half_width_m, policy.cross_section_radius_m
        )
        for index, neighbors in enumerate(
            tree.query_ball_point(sampled, radius)
        ):
            if not neighbors:
                continue
            indices = np.asarray(neighbors)
            offset = cloud.points[indices] - sampled[index]
            axial = offset @ tangent[index]
            lateral = np.linalg.norm(
                offset - axial[:, None] * tangent[index], axis=1
            )
            allowed = (np.abs(axial) <= policy.axial_half_width_m + 1e-12) & (
                lateral <= policy.cross_section_radius_m + 1e-12
            )
            if allowed.any():
                eligible = np.flatnonzero(allowed)
                nearest = eligible[lateral[eligible].argmin()]
                witness[index] = indices[nearest]
                cross_distance[index] = lateral[nearest]
    supported = witness >= 0
    boundaries = np.flatnonzero(np.diff(supported.astype(int))) + 1
    groups = np.split(np.arange(len(sampled)), boundaries)
    segments = [
        sampled[group]
        for group in groups
        if len(group) >= 2 and supported[group[0]]
    ]
    witness_views = np.full(len(sampled), -1, dtype=int)
    witness_views[supported] = cloud.view_indices[witness[supported]]
    return segments, {
        "sampled_root_m": sampled.tolist(),
        "arc_mm": (distances * 1000).tolist(),
        "supported": supported.tolist(),
        "raw_witness_indices": witness.tolist(),
        "witness_view_indices": witness_views.tolist(),
        "cross_section_distance_mm": [
            float(value * 1000) if np.isfinite(value) else None
            for value in cross_distance
        ],
        "supported_samples": int(supported.sum()),
        "unsupported_samples": int((~supported).sum()),
        "segment_count": len(segments),
        "source": "original measured points at actual camera feedback poses",
        "voxel_centroids_used_for_support": False,
    }
