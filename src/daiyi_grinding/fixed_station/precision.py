"""Measured ridge profiles and local tool axes for the fixture-held station."""

from dataclasses import replace

import mujoco
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from ..perception import unproject
from ..sample_acquisition import NoiseModel


def depth_stress(ideal, intrinsics, sigma, dropout):
    """Generate a distance and incidence stress field from simulated depth only."""
    noise = NoiseModel()
    points = unproject(ideal, intrinsics, np.eye(4))
    normals = np.cross(np.gradient(points, axis=1), np.gradient(points, axis=0))
    denominator = np.linalg.norm(normals, axis=2) * np.linalg.norm(
        points, axis=2
    )
    cosine = np.abs(np.einsum("ijk,ijk->ij", normals, points)) / np.maximum(
        denominator, 1e-15
    )
    edges = (
        ndimage.maximum_filter(ideal, size=3)
        - ndimage.minimum_filter(ideal, size=3)
        > 0.002
    )
    loss = (
        dropout
        + noise.grazing_dropout * (1 - cosine) ** 2
        + noise.boundary_dropout * edges
    )
    loss[cosine < noise.minimum_incidence_cosine] = 1
    return {
        "sigma_m": np.maximum(
            sigma, noise.sigma_at_450_m * (ideal / 0.45) ** 2
        ),
        "dropout": np.clip(loss, 0, 1),
        "frame_bias_sigma_m": noise.frame_bias_sigma_m,
    }


def depth_uncertainty(depth, counts, sigma, bias, floor_mm):
    """Bound measurement uncertainty using observed ranges and valid returns."""
    sigma_m = np.maximum(
        sigma, NoiseModel().sigma_at_450_m * (np.nan_to_num(depth) / 0.45) ** 2
    )
    return np.maximum(
        floor_mm, 1000 * np.sqrt((sigma_m**2 + bias**2) / np.maximum(counts, 1))
    )


def refine_normals(points, axes):
    """Average on a 2 mm arc-length scale without crossing sharp creases."""
    points = np.asarray(points)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    weights = np.exp(-0.5 * ((arc[:, None] - arc) / 0.002) ** 2)
    weights[axes @ axes.T < np.cos(np.deg2rad(12))] = 0
    blended = weights @ axes
    return blended / np.linalg.norm(blended, axis=1, keepdims=True)


def footprint_lift(points, axes, target, radius_m, available_m):
    """Find the outward shift at each knot for a flat circular tool face."""
    anchors = np.asarray(target["points"])
    normals = np.asarray(target["normals"])
    lift = []
    for point, axis in zip(points, axes, strict=True):
        relative = anchors - point
        axial = relative @ axis
        radial = np.linalg.norm(relative - axial[:, None] * axis, axis=1)
        support = (radial <= radius_m) & (normals @ axis > 0.9)
        if not support.any():
            raise ValueError("磨头覆盖范围内缺少同面支持")
        height = max(0.0, float(axial[support].max()))
        if height > available_m:
            raise ValueError("磨头端面避让所需余量超过复检限值")
        lift.append(height)
    return np.asarray(lift)


def collision_lift(model, scratch, tool, points, axes, lift, allowance, limit):
    """Check a flat cylindrical head against nominal CAD proxies in world metres."""
    head = model.geom(tool).id
    proxies = np.array(
        [
            index
            for index in range(model.ngeom)
            if model.geom(index).name.startswith("wp_proxy_")
        ],
        dtype=int,
    )
    if not len(proxies):
        raise ValueError("缺少工件碰撞几何，无法检查磨头间隙")
    radii = model.geom_rbound[proxies] + model.geom_rbound[head]
    saved = scratch.geom_xpos[head].copy(), scratch.geom_xmat[head].copy()
    result = []
    try:
        for point, axis, shift in zip(points, axes, lift, strict=True):
            rotation = Rotation.align_vectors([-axis], [[0, 0, 1]])[0]
            scratch.geom_xmat[head] = rotation.as_matrix().ravel()
            centre = point + axis * model.geom_size[head, 1]
            distances = np.linalg.norm(
                scratch.geom_xpos[proxies] - centre, axis=1
            )
            nearby = proxies[distances <= radii + limit + allowance]

            def clears(offset):
                scratch.geom_xpos[head] = centre + axis * offset
                return all(
                    mujoco.mj_geomDistance(
                        model, scratch, head, int(other), allowance, None
                    )
                    >= allowance
                    for other in nearby
                )

            low, high = allowance + shift, limit
            if clears(low):
                result.append(shift)
                continue
            if not clears(high):
                raise ValueError("复检限值内没有足够的磨头间隙")
            while high - low > 1e-6:
                middle = (low + high) / 2
                if clears(middle):
                    high = middle
                else:
                    low = middle
            result.append(high - allowance)
    finally:
        scratch.geom_xpos[head], scratch.geom_xmat[head] = saved
    return np.asarray(result)


def _end_peaks(item, observation):
    """Detect compact lateral lobes against the adjacent measured ridge width."""
    pixels = tuple(item.pixels.T)
    normals = observation["normals"][pixels]
    normal = np.median(normals, axis=0)
    if np.linalg.norm(normal) < 0.9:
        return []
    normal /= np.linalg.norm(normal)
    points = (item.xyz - item.xyz.mean(axis=0)) * 1000
    planar = points - np.outer(points @ normal, normal)
    axes = np.linalg.svd(planar, full_matrices=False)[2]
    along, across = (planar @ axes[:2].T).T
    heights = observation["residual"][pixels] * 1000
    peaks = []
    for distance in (along - along.min(), along.max() - along):
        neck = (distance >= 6) & (distance < 14)
        if neck.sum() < 12:
            continue
        lateral = across - np.median(across[neck])
        radius = max(0.65, np.quantile(np.abs(lateral[neck]), 0.95))
        side = np.sign(np.median(lateral[distance < 6]))
        offset = lateral * side
        peak = (distance < 6) & (offset > 1.5 * radius)
        ridge = (distance < 6) & (offset <= 0) & (offset >= -1.5 * radius)
        if (
            peak.sum() < 12
            or ridge.sum() < 3
            or np.ptp(distance[ridge]) < 1.5
            or np.quantile(offset[peak], 0.9) < 3 * radius
            or np.quantile(heights[peak], 0.8) < 0.4
            or np.ptp(distance[peak]) < 1.5
            or np.ptp(offset[peak]) < 1.5
            or np.any(normals[peak] @ normal < 0.95)
        ):
            continue
        peaks.append(peak)
    return peaks


def split_seam_ends(detections, observation):
    """Partition observed pixels only, retaining protected and short regions."""
    result = []
    next_id = max((item.id for item in detections), default=0) + 1
    for item in detections:
        peaks = (
            _end_peaks(item, observation)
            if item.kind == "seam" and item.length_mm >= 32
            else []
        )
        if not peaks:
            result.append(item)
            continue
        ridge = ~np.logical_or.reduce(peaks)
        for mask in [ridge, *peaks]:
            points = item.xyz[mask]
            pixels = item.pixels[mask]
            centered = points - points.mean(axis=0)
            axes = np.linalg.svd(centered, full_matrices=False)[2]
            length, width = np.ptp(centered @ axes[:2].T, axis=0) * 1000
            height = (
                np.quantile(observation["residual"][tuple(pixels.T)], 0.95)
                * 1000
            )
            result.append(
                replace(
                    item,
                    id=item.id if mask is ridge else next_id,
                    kind="seam" if mask is ridge else "burr",
                    pixels=pixels,
                    xyz=points,
                    length_mm=float(length),
                    width_mm=item.width_mm if mask is ridge else float(width),
                    height_mm=float(height),
                    confidence=float(np.clip(height / 2.5, 0.4, 0.98)),
                    reason="measured ridge and compact lateral peak separated",
                )
            )
            if mask is not ridge:
                next_id += 1
    return result
