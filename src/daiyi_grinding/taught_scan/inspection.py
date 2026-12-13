"""Existing geometric detection consumes fused measured views and raw roots."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from .capture import write_json
from .cloud import RootSupportPolicy, fuse_views, split_supported_root


def root_guard(cloud, records, *, policy=RootSupportPolicy()):
    """Make a root callback that records every accepted and held raw sample."""

    def guard(points):
        segments, report = split_supported_root(points, cloud, policy)
        records.append(report)
        # Keep the existing 1.5 mm planner knot spacing. Dense raw checks are
        # retained in the report and repeated after filtering and human edits.
        stride = max(1, int(0.0015 / policy.sample_spacing_m))
        return [
            part[
                np.unique(np.r_[np.arange(0, len(part), stride), len(part) - 1])
            ]
            for part in segments
        ]

    return guard


def analyze_views(
    views,
    output,
    *,
    revision=0,
    roi=None,
    roi_view=0,
    targets=None,
    permitted_paths=None,
    policy=RootSupportPolicy(),
):
    """Run the unchanged detector, protect structures and emit planning input."""
    from ..perception import overlay
    from ..thin_reference import detect_thin_reference
    from ..workpiece_packages import load_workpiece_package
    from ..workstation_inspection import (
        BOUNDS,
        CELL_DETECTOR_CONFIG,
        Inspection,
        surface_normals,
    )

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if not views:
        raise ValueError("几何识别须有至少一帧实际采集观测")
    package = load_workpiece_package("097")
    sim = SimpleNamespace(
        tool=package.cell.fixed_tool("belt"),
        workpiece_package=package,
    )
    cloud = fuse_views(views)
    cloud.save(output / "fused_cloud.npz")
    inspector = Inspection(
        sim,
        120483,
        revision=revision,
        targets=targets,
        permitted_paths=permitted_paths,
        whole_workpiece=False,
    )
    root_checks, failures, observations = [], [], []
    guard = root_guard(cloud, root_checks, policy=policy)
    for index, view in enumerate(views):
        # A manual ROI is a saved-view selection. Do not apply its pixels to
        # other cameras, whose field of view and projection are different.
        if roi is not None and index != roi_view:
            continue
        try:
            detections, measured = detect_thin_reference(
                view.rgb,
                view.depth,
                view.reference_depth,
                view.K,
                view.T_workpiece_camera,
                inspection_bounds=BOUNDS,
                roi=roi,
                config=CELL_DETECTOR_CONFIG,
                reference_object_mask=view.reference_object_mask,
                allow_sloped_surface=True,
            )
        except ValueError as error:
            failures.append(
                {
                    "view_index": index,
                    "view_id": view.view_id,
                    "reason": str(error),
                }
            )
            continue
        measured.update(
            normals=surface_normals(
                measured["reference_xyz"], view.T_workpiece_camera
            ),
            coordinate_frame="workpiece_097",
            tool=sim.tool,
            depth_frame_count=1,
            depth_sample_counts=np.isfinite(view.depth).astype(np.uint8),
        )
        detected, paths = inspector.register_observation(
            detections, measured, index, root_support=guard
        )
        if inspector.reinspection is not None:
            excluded = np.zeros(view.depth.shape, bool)
            for detection in detected:
                if detection.kind in {"seam", "burr", "review"}:
                    excluded[tuple(detection.pixels.T)] = True
            inspector.reinspection.observe(
                measured, index, excluded_mask=excluded
            )
        view.save(output / f"view_{index:02d}_observation.npz")
        Image.fromarray(view.rgb).save(output / f"view_{index:02d}_rgb.png")
        Image.fromarray(
            overlay(view.rgb, detected, paths, view.K, view.T_workpiece_camera)
        ).save(output / f"view_{index:02d}_paths.png")
        inspector.views.append(
            {
                "index": index,
                "view_id": view.view_id,
                "simulation_time_s": view.simulation_time_s,
                "valid_workpiece_points": int(view.valid.sum()),
                "T_world_camera": view.T_world_camera.tolist(),
                "T_workpiece_camera": view.T_workpiece_camera.tolist(),
                "actual_q": view.actual_q.tolist(),
                "requested_q": view.requested_q.tolist(),
                "detections": len(detected),
                "paths": len(paths),
                "noise_sigma_mm": measured["noise_sigma_mm"],
            }
        )
        observations.append(measured)
    paths = inspector.paths()
    for path in paths:
        path["root_support_source"] = "fused_cloud.npz original measured points"
        path["root_support_policy"] = asdict(policy)
    perception = {
        "prediction_revision": revision,
        "camera_fixed": False,
        "camera_pose_source": "actual integrated cam_xpos/cam_xmat at capture",
        "truth_used_for_inference": False,
        "truth_used_for_control": False,
        "truth_used_for_decision": False,
        "view_count": len(inspector.views),
        "raw_point_count": len(cloud.points),
        "display_voxel_count": len(cloud.voxel_points),
        "root_support_policy": asdict(policy),
        "root_checks": len(root_checks),
        "unsupported_root_samples": sum(
            row["unsupported_samples"] for row in root_checks
        ),
        "review_path_guard": inspector.review_path_guard,
        "invalid_observations": failures,
        "whole_workpiece_coverage_certified": False,
        "observational_release": False,
        "enterprise_measured": False,
    }
    if inspector.reinspection is not None:
        perception["region_reinspection"] = inspector.reinspection.report(
            package.cell.config["planning"]["target_remaining_height_mm"],
            whole_workpiece_scan=False,
        )
    result = {
        "detections": inspector.summaries(),
        "paths": paths,
        "perception": perception,
        "registered_regions": inspector.registered_targets(
            include_unselected=True
        ),
        "protected_points": [
            point.tolist()
            for points in inspector.review_points
            for point in points
        ],
        "views": inspector.views,
        "observations": [
            f"view_{index:02d}_observation.npz"
            for index in range(len(views))
            if (output / f"view_{index:02d}_observation.npz").exists()
        ],
    }
    write_json(output / "root_support.json", root_checks)
    write_json(output / "scan.json", result)
    return result


def make_input_variants(views, candidate_path, *, sparse_voxel_m=0.002):
    """Derive complete/local root occlusion/sparse inputs from observed evidence.

    The deletion center is from a measured candidate, never generated geometry.
    All conditions retain exactly the same measured camera feedback.
    """
    from ..perception import unproject

    path = np.asarray(candidate_path, float)
    center = path[len(path) // 2]
    tangent = path[-1] - path[0]
    tangent /= np.linalg.norm(tangent)
    complete, occluded, sparse = list(views), [], []
    changes = []
    for view in views:
        points = unproject(view.depth, view.K, view.T_workpiece_camera)
        offset = points - center
        axial = np.einsum("ijk,k->ij", offset, tangent)
        lateral = np.linalg.norm(offset - axial[..., None] * tangent, axis=-1)
        missing = view.valid & (np.abs(axial) < 0.0005) & (lateral <= 0.0011)
        depth = view.depth.copy()
        depth[missing] = np.nan
        occluded.append(replace(view, depth=depth))
        indices = np.argwhere(view.valid)
        raw = points[tuple(indices.T)]
        _, first = np.unique(
            np.floor(raw / sparse_voxel_m).astype(np.int64),
            axis=0,
            return_index=True,
        )
        sparse_depth = view.depth.copy()
        sparse_depth[view.valid] = np.nan
        retained = indices[first]
        sparse_depth[tuple(retained.T)] = view.depth[tuple(retained.T)]
        sparse.append(replace(view, depth=sparse_depth))
        changes.append(
            {
                "view_id": view.view_id,
                "complete_points": int(view.valid.sum()),
                "removed_local_root_points": int(missing.sum()),
                "retained_sparse_points": len(retained),
            }
        )
    return {
        "complete": complete,
        "occluded": occluded,
        "sparse": sparse,
    }, {
        "center_workpiece_m": center.tolist(),
        "tangent": tangent.tolist(),
        "occlusion_axial_width_mm": 1.0,
        "occlusion_cross_section_radius_mm": 1.1,
        "sparse_voxel_mm": sparse_voxel_m * 1000,
        "source": "complete-input observed candidate only; no truth labels",
        "views": changes,
    }


def compare_root_support(variants, candidate_path, output):
    """Keep same-root/raw-point results, including eight display grid origins."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for condition, views in variants.items():
        cloud = fuse_views(views)
        cloud.save(output / f"{condition}_raw_cloud.npz")
        segments, support = split_supported_root(candidate_path, cloud)
        origin_results = []
        for offset in np.ndindex(2, 2, 2):
            shifted = fuse_views(
                views,
                voxel_origin_m=np.asarray(offset) * 0.00025,
            )
            shifted_segments, shifted_support = split_supported_root(
                candidate_path, shifted
            )
            origin_results.append(
                {
                    "origin_m": (np.asarray(offset) * 0.00025).tolist(),
                    "voxel_count": len(shifted.voxel_points),
                    "segment_count": len(shifted_segments),
                    "unsupported_samples": shifted_support[
                        "unsupported_samples"
                    ],
                    "same_raw_witnesses": (
                        shifted_support["raw_witness_indices"]
                        == support["raw_witness_indices"]
                    ),
                }
            )
        # Whole-section coverage is an explicit diagnostic ablation. It is
        # never passed to the machining callback.
        points = np.asarray(support["sampled_root_m"])
        tangent = np.gradient(points, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        whole_section = []
        tree = cKDTree(cloud.points) if len(cloud.points) else None
        for point, direction in zip(points, tangent):
            neighbors = tree.query_ball_point(point, 0.004) if tree else []
            whole_section.append(
                bool(neighbors)
                and bool(
                    np.any(
                        np.abs((cloud.points[neighbors] - point) @ direction)
                        <= 0.00025
                    )
                )
            )
        row = {
            "condition": condition,
            "raw_points": len(cloud.points),
            "display_voxels": len(cloud.voxel_points),
            "root_segments": [part.tolist() for part in segments],
            "support": support,
            "whole_section_supported_samples": sum(whole_section),
            "whole_section_bridges_all_samples": all(whole_section),
            "grid_origin_checks": origin_results,
        }
        rows.append(row)
        write_json(output / f"{condition}_support.json", row)
    write_json(output / "comparison.json", rows)
    return rows
