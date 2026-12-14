"""Classify side-camera observations and retain scan support for reinspection."""

from dataclasses import replace
from itertools import combinations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ..perception import unproject
from ..workstation_inspection import CELL_DETECTOR_CONFIG, Inspection
from ..workstation_model import CELL_CONFIG
from . import CLEARANCE_MM
from .precision import split_seam_ends

LIMITS = CELL_CONFIG["planning"]


def interrupted_seams(detections):
    """Recognize aligned, separated ridge fragments without filling the gaps."""
    fragments = {}
    result = list(detections)
    for index, item in enumerate(detections):
        if (
            item.kind != "burr"
            or item.width_mm > CELL_DETECTOR_CONFIG.seam_max_width_mm
            or item.length_mm
            < CELL_DETECTOR_CONFIG.seam_min_aspect * item.width_mm
        ):
            continue
        center = item.xyz.mean(axis=0)
        _, _, axes = np.linalg.svd(item.xyz - center, full_matrices=False)
        fragments[index] = center, axes[0]
    for first, second in combinations(fragments, 2):
        start, tangent = fragments[first]
        end, other = fragments[second]
        span = np.linalg.norm(end - start)
        half_lengths = (
            detections[first].length_mm + detections[second].length_mm
        ) / 2
        if not 0 < span * 1000 - half_lengths <= 10:
            continue
        direction = (end - start) / span
        if (
            span * 1000 + half_lengths < CELL_DETECTOR_CONFIG.seam_min_length_mm
            or min(abs(direction @ tangent), abs(direction @ other)) < 0.94
        ):
            continue
        for index in (first, second):
            result[index] = replace(
                detections[index],
                kind="seam",
                reason="separate aligned fragments of an interrupted ridge",
            )
    return result


class SideInspection(Inspection):
    """Classify oblique views by normal height and retain averaged depths."""

    normal_height = True
    save_depth_frames = False
    anchor_limit = None
    seam_height_quantile = 0.95

    def classify_components(self, detections, observation=None):
        """Separate attached peaks before linking short collinear fragments."""
        if getattr(self.sim, "precision", False) and observation is not None:
            detections = split_seam_ends(detections, observation)
        return interrupted_seams(detections)

    def _merge(self, detection, paths, observation, view_index):
        for path in paths:
            path["root_source"] = self.reference_source
            path["clearance_mm"] = CLEARANCE_MM
        super()._merge(detection, paths, observation, view_index)

    def capture(self, index):
        observation = super().capture(index)
        if self.reinspection is not None:
            isolated = sparse_excess(observation)
            if isolated:
                self.geometric_review.append(
                    {"view": index, "isolated_positive_pixels": isolated}
                )
        return observation


class PlaneInspection(SideInspection):
    """Infer a level flange from depth alone inside a fixed fixture volume."""

    reference_source = "dominant observed horizontal plane, no CAD depth"

    def reference_view(self, depth, intrinsics, camera):
        return measured_plane(depth, intrinsics, camera)


def measured_plane(depth, intrinsics, camera):
    """Keep bounded deviations surrounded by observed coplanar support."""
    points = unproject(depth, intrinsics, camera)
    height = points[..., 2]
    inside = (
        (np.abs(points[..., 0]) < 0.27)
        & (np.abs(points[..., 1]) < 0.23)
        & (height > 0.15)
        & (height < 0.41)
    )
    bins, counts = np.unique(np.round(height[inside], 4), return_counts=True)
    if not len(counts) or counts.max() < 1000:
        raise ValueError("可见水平面支持不足，拒绝推断未知件轨迹")
    plane = bins[counts.argmax()]
    support = inside & (np.abs(height - plane) < 0.00015)
    plane = np.median(height[support])
    filled = ndimage.binary_fill_holes(
        ndimage.binary_closing(support, iterations=1)
    )
    rays = (
        unproject(np.ones_like(depth), intrinsics, camera)[..., 2]
        - camera[2, 3]
    )
    reference = np.full_like(depth, np.nan, dtype=float)
    np.divide(plane - camera[2, 3], rays, out=reference, where=rays < -0.01)
    return reference, filled & inside & (np.abs(height - plane) < 0.015)


def covered_fragments(paths, radius):
    """Find short, differently classified views already inside a seam sweep."""
    seams = [path["nominal_xyz"] for path in paths if path["kind"] == "seam"]
    if not seams:
        return set()
    tree = cKDTree(np.vstack(seams))
    burrs = {}
    for path in paths:
        if path["kind"] == "burr":
            burrs.setdefault(path["detection_id"], []).extend(
                path["nominal_xyz"]
            )
    return {
        identity
        for identity, points in burrs.items()
        if tree.query(points)[0].max() < radius
    }


def sparse_excess(observation):
    """Check repeated, above-tolerance pixels below the component size gate."""
    selected = (
        observation["surface"]
        & ~observation["mask"]
        & (observation["depth_sample_counts"] >= 2)
    )
    displacement = (
        observation["xyz"][selected] - observation["reference_xyz"][selected]
    )
    height = np.einsum(
        "ij,ij->i", displacement, observation["normals"][selected]
    )
    sigma = observation["noise_sigma_mm"]
    if "pixel_sigma_mm" in observation:
        sigma = observation["pixel_sigma_mm"][selected]
    return int(
        np.count_nonzero(
            height * 1000 - 2 * sigma > LIMITS["target_remaining_height_mm"]
        )
    )
