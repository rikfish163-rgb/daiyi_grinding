"""CPU pinhole observations of the three photo-derived company sample meshes.

The z buffer resolves the first triangle along each pixel ray. Observations
are noisy axial depths, backprojected with the saved calibration; evaluation
surface samples never become observed points. All lengths are metres.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

SAMPLE_IDS = ("s01", "s02", "s03")
POSE_DIRECTIONS = {
    "front": (0.0, -1.0, 0.30),
    "oblique": (1.0, -1.0, 0.85),
    "side": (1.0, 0.0, 0.15),
}
MISSING_REASONS = {
    0: "valid",
    1: "no_triangle_intersection",
    2: "outside_working_range",
    3: "grazing_incidence",
    4: "simulated_stochastic_dropout",
    5: "injected_missing_segment_control",
}


@dataclass(frozen=True)
class CameraCalibration:
    """Pinhole assumption matched to both documented 450 mm FOV dimensions.

    Coordinates: camera +X right, +Y down, +Z forward; integer UV are pixel
    centres. Independent fx/fy retain the documented non-square FOV scaling.
    Native resolution is 1936 x 1464; default simulation uses one quarter in
    each dimension. No measured intrinsics or distortion are available.
    """

    width: int = 484
    height: int = 366
    near_m: float = 0.300
    far_m: float = 0.600

    def __post_init__(self):
        for size in (self.width, self.height):
            if isinstance(size, bool) or not isinstance(size, int) or size < 2:
                raise ValueError("Camera dimensions must be integers >= 2")
        if not 0 < self.near_m < self.far_m < np.inf:
            raise ValueError("Camera working range must be finite and positive")

    @property
    def intrinsic(self):
        return np.array(
            [
                [self.width * 0.450 / 0.435, 0, (self.width - 1) / 2],
                [0, self.height * 0.450 / 0.260, (self.height - 1) / 2],
                [0, 0, 1],
            ],
            dtype=float,
        )

    def record(self):
        return {
            **asdict(self),
            "K": self.intrinsic.tolist(),
            "source_model": "ALSONTECH AT-S1000-05C-S1-M",
            "source_native_resolution": [1936, 1464],
            "source_fov_at_450_mm": [435, 260],
            "source_single_point_repeatability_at_450_mm": 0.045,
            "source_typical_acquisition_time_s": 0.6,
            "intrinsics_kind": "assumed_pinhole_from_documented_fov",
            "distortion_kind": "assumed_zero_not_measured",
            "pixel_centres": "integer_uv; boundaries at -0.5 and size-0.5",
            "depth_convention": "camera_Z_m; NaN means unobserved",
            "axes": "+X right, +Y down, +Z forward",
            "rgb": "not_simulated",
            "exposure_time_ms": None,
            "enhanced_mode": None,
            "decode_threshold": None,
            "sdk_pointcloud_denoise": "not_applied",
            "acquisition_settings_kind": "no_optical_sdk_or_exposure_simulation",
            "physical_calibration": False,
        }


@dataclass(frozen=True)
class NoiseModel:
    """Explicit simulation assumptions, not an identified optical noise model.

    The documented repeatability is used as an assumed Gaussian depth sigma,
    with quadratic distance scaling, independent pixel noise and a common
    frame bias. Image discontinuities and grazing incidence lose more data.
    """

    sigma_at_450_m: float = 0.000045
    frame_bias_sigma_m: float = 0.000015
    dropout_probability: float = 0.02
    grazing_dropout: float = 0.35
    boundary_dropout: float = 0.25
    minimum_incidence_cosine: float = 0.12

    def __post_init__(self):
        for sigma in (self.sigma_at_450_m, self.frame_bias_sigma_m):
            if not np.isfinite(sigma) or sigma < 0:
                raise ValueError("Noise sigma must be finite and nonnegative")
        for probability in (
            self.dropout_probability,
            self.grazing_dropout,
            self.boundary_dropout,
            self.minimum_incidence_cosine,
        ):
            if not np.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("Noise probabilities/cosine must be in [0,1]")


@dataclass(frozen=True)
class Condition:
    sample_id: str
    distance_mm: int
    pose_id: str

    @property
    def condition_id(self):
        return f"{self.sample_id}_d{self.distance_mm}_{self.pose_id}"


@dataclass
class RenderedSurface:
    depth_m: np.ndarray
    face_index: np.ndarray
    incidence_cosine: np.ndarray


@dataclass
class Observation:
    depth_m: np.ndarray
    missing_reason: np.ndarray
    pixels_uv: np.ndarray
    points_camera_m: np.ndarray
    points_workpiece_m: np.ndarray
    frame_bias_m: float


@dataclass
class SurfaceReference:
    points_m: np.ndarray
    face_index: np.ndarray
    regions: dict[str, np.ndarray]
    region_definitions: dict[str, str]
    root_sector_ids: dict[str, np.ndarray] = field(default_factory=dict)


def acquisition_schedule():
    """Return 18 unique conditions and ten additional fixed-condition frames."""
    matrix = [
        Condition(sample_id, distance, pose)
        for sample_id in SAMPLE_IDS
        for distance in (300, 450)
        for pose in POSE_DIRECTIONS
    ]
    fixed = Condition("s03", 450, "oblique")
    return [(condition, 0) for condition in matrix] + [
        (fixed, repeat) for repeat in range(1, 11)
    ]


def independent_seed(base_seed, scope, index):
    """Bind repeatable independent PCG64 streams to dataset scope and frame."""
    return int(
        np.random.SeedSequence([base_seed, scope, index]).generate_state(
            1, dtype=np.uint64
        )[0]
    )


def camera_transform(mesh, condition, *, opposite=False):
    """Return T_camera_workpiece; nearest mesh camera-Z equals the condition.

    Working distance here means the smallest camera-Z of any nominal vertex,
    not distance to the bounding-box centre. This keeps the whole casting
    within the stated 300 mm lower limit when requesting a 300 mm standoff.
    The camera's optical axis crosses the nominal bounding-box centre.
    """
    direction = np.array(POSE_DIRECTIONS[condition.pose_id], dtype=float)
    if opposite:
        direction[:2] *= -1
    forward = -direction / np.linalg.norm(direction)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.vstack([right, down, forward])
    centre = mesh.bounds.mean(axis=0)
    relative_depth = (mesh.vertices - centre) @ forward
    translation = -rotation @ centre
    translation[2] += condition.distance_mm * 0.001 - relative_depth.min()
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def _validate_transform(transform):
    transform = np.asarray(transform, float)
    if (
        transform.shape != (4, 4)
        or not np.isfinite(transform).all()
        or not np.allclose(transform[3], [0, 0, 0, 1])
        or not np.allclose(
            transform[:3, :3] @ transform[:3, :3].T, np.eye(3), atol=1e-8
        )
        or not np.isclose(np.linalg.det(transform[:3, :3]), 1)
    ):
        raise ValueError("T_camera_workpiece must be a rigid metre transform")
    return transform


def _positive_depth_triangles(triangle):
    """Clip a triangle crossing the camera plane before pinhole projection."""
    plane = 1e-7
    if np.all(triangle[:, 2] >= plane):
        return [triangle]
    polygon = []
    for a, b in zip(triangle, np.roll(triangle, -1, axis=0)):
        a_inside, b_inside = a[2] >= plane, b[2] >= plane
        if a_inside:
            polygon.append(a)
        if a_inside != b_inside:
            polygon.append(a + (b - a) * ((plane - a[2]) / (b[2] - a[2])))
    return [
        np.array([polygon[0], polygon[i], polygon[i + 1]])
        for i in range(1, len(polygon) - 1)
    ]


def render_mesh(mesh, transform, calibration):
    """Rasterize first-hit triangle depth, with perspective-correct Z.

    Both sides of triangles occlude. Working-range rejection happens after
    first-hit selection, so an unmeasurable foreground cannot reveal a rear
    surface. Missing rays remain NaN and are never resampled from a CAD cloud.
    """
    transform = _validate_transform(transform)
    vertices = np.asarray(mesh.vertices, float)
    if not len(mesh.faces) or not np.isfinite(vertices).all():
        raise ValueError("Rendering requires a nonempty finite triangle mesh")
    camera_vertices = vertices @ transform[:3, :3].T + transform[:3, 3]
    intrinsic = calibration.intrinsic
    depth = np.full((calibration.height, calibration.width), np.inf)
    face_index = np.full(depth.shape, -1, np.int32)
    for face_id, indices in enumerate(mesh.faces):
        source_triangle = camera_vertices[indices]
        for triangle in _positive_depth_triangles(source_triangle):
            projected = triangle @ intrinsic.T
            uv = projected[:, :2] / projected[:, 2, None]
            left, top = np.maximum(np.ceil(uv.min(axis=0)), 0).astype(int)
            right, bottom = np.minimum(
                np.floor(uv.max(axis=0)),
                [calibration.width - 1, calibration.height - 1],
            ).astype(int)
            if left > right or top > bottom:
                continue
            a, b, c = uv
            denominator = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (
                a[1] - c[1]
            )
            if abs(denominator) < 1e-12:
                continue
            px, py = np.meshgrid(
                np.arange(left, right + 1), np.arange(top, bottom + 1)
            )
            wa = (
                (b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])
            ) / denominator
            wb = (
                (c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])
            ) / denominator
            wc = 1 - wa - wb
            inside = (wa >= -1e-10) & (wb >= -1e-10) & (wc >= -1e-10)
            inverse_z = (
                wa / triangle[0, 2] + wb / triangle[1, 2] + wc / triangle[2, 2]
            )
            candidate = np.divide(
                1.0,
                inverse_z,
                out=np.full_like(inverse_z, np.inf),
                where=inverse_z > 0,
            )
            current = depth[top : bottom + 1, left : right + 1]
            replace = inside & (candidate < current)
            current[replace] = candidate[replace]
            face_index[top : bottom + 1, left : right + 1][replace] = face_id
    depth[~np.isfinite(depth)] = np.nan
    rows, cols = np.indices(depth.shape)
    rays = np.stack(
        [
            (cols - intrinsic[0, 2]) / intrinsic[0, 0],
            (rows - intrinsic[1, 2]) / intrinsic[1, 1],
            np.ones_like(depth),
        ],
        axis=-1,
    )
    normals = np.asarray(mesh.face_normals) @ transform[:3, :3].T
    incidence = np.zeros(depth.shape)
    hit = face_index >= 0
    incidence[hit] = np.abs(
        np.einsum("ij,ij->i", normals[face_index[hit]], rays[hit])
    ) / np.linalg.norm(rays[hit], axis=1)
    return RenderedSurface(depth, face_index, incidence)


def backproject(depth, calibration):
    """Return finite measured points and their original integer pixels."""
    row, col = np.nonzero(np.isfinite(depth))
    z = depth[row, col]
    intrinsic = calibration.intrinsic
    points = np.column_stack(
        [
            (col - intrinsic[0, 2]) * z / intrinsic[0, 0],
            (row - intrinsic[1, 2]) * z / intrinsic[1, 1],
            z,
        ]
    )
    return points, np.column_stack([col, row]).astype(np.int32)


def observe_surface(
    surface, transform, calibration, noise, seed, *, missing_mask=None
):
    """Apply independent noise/dropout to depth and backproject only returns."""
    transform = _validate_transform(transform)
    rng = np.random.default_rng(seed)
    ideal = surface.depth_m
    reason = np.zeros(ideal.shape, np.uint8)
    reason[~np.isfinite(ideal)] = 1
    outside_range = (ideal < calibration.near_m - 1e-8) | (
        ideal > calibration.far_m + 1e-8
    )
    reason[outside_range] = 2
    reason[
        (reason == 0)
        & (surface.incidence_cosine < noise.minimum_incidence_cosine)
    ] = 3
    local_max = maximum_filter(np.nan_to_num(ideal, nan=0), size=3)
    local_min = minimum_filter(np.nan_to_num(ideal, nan=np.inf), size=3)
    discontinuity = (local_max - local_min > 0.002) | (
        minimum_filter(np.isfinite(ideal).astype(np.uint8), size=3) == 0
    )
    dropout = np.clip(
        noise.dropout_probability
        + noise.grazing_dropout * (1 - surface.incidence_cosine) ** 2
        + noise.boundary_dropout * discontinuity,
        0,
        1,
    )
    reason[(reason == 0) & (rng.random(ideal.shape) < dropout)] = 4
    if missing_mask is not None:
        missing_mask = np.asarray(missing_mask, bool)
        if missing_mask.shape != ideal.shape:
            raise ValueError("Missing-segment mask must match the depth image")
        reason[(reason == 0) & missing_mask] = 5
    sigma = noise.sigma_at_450_m * (np.nan_to_num(ideal, nan=0) / 0.450) ** 2
    bias = float(rng.normal(0, noise.frame_bias_sigma_m))
    measured = ideal + rng.normal(size=ideal.shape) * sigma + bias
    reason[
        (reason == 0)
        & ((measured < calibration.near_m) | (measured > calibration.far_m))
    ] = 2
    measured[reason != 0] = np.nan
    camera_points, pixels = backproject(measured, calibration)
    workpiece_points = (camera_points - transform[:3, 3]) @ transform[:3, :3]
    return Observation(
        measured, reason, pixels, camera_points, workpiece_points, bias
    )


def surface_reference(mesh, regions, definitions, *, seed, count=30000):
    """Sample area-uniform evaluation points, with separately declared ROIs.

    ``regions`` maps names to callables of workpiece points and sampled face
    indices. Labels describe geometry to inspect, never material to remove.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 100:
        raise ValueError("Reference count must be an integer >= 100")
    rng = np.random.default_rng(seed)
    areas = np.asarray(mesh.area_faces)
    faces = rng.choice(len(areas), count, p=areas / areas.sum())
    uv = rng.random((count, 2))
    root = np.sqrt(uv[:, 0])
    weights = np.column_stack(
        [1 - root, root * (1 - uv[:, 1]), root * uv[:, 1]]
    )
    points = np.einsum("ij,ijk->ik", weights, mesh.triangles[faces])
    masks = {
        name: function(points, faces) for name, function in regions.items()
    }
    return SurfaceReference(points, faces, masks, definitions)


def evaluate_coverage(
    mesh, reference, surface, observation, transform, calibration
):
    """Evaluate coverage without supplying truth geometry to the observation.

    A projected sample must share the first-hit triangle's local plane and
    normal. This excludes hidden back surfaces even when a thin sheet's two
    sides lie inside the 1.5 mm point-spacing tolerance. Adjacent coplanar
    triangles are allowed; curved silhouettes can be conservatively excluded.
    """
    points = reference.points_m @ transform[:3, :3].T + transform[:3, 3]
    projected = points @ calibration.intrinsic.T
    uv = projected[:, :2] / projected[:, 2, None]
    pixel = np.rint(uv).astype(int)
    inside = (
        (points[:, 2] > 0)
        & (pixel[:, 0] >= 0)
        & (pixel[:, 0] < calibration.width)
        & (pixel[:, 1] >= 0)
        & (pixel[:, 1] < calibration.height)
    )
    visible = np.zeros(len(points), bool)
    covered = visible.copy()
    indices = np.flatnonzero(inside)
    u, v = pixel[indices].T
    hits = surface.face_index[v, u]
    indices, u, v, hits = (array[hits >= 0] for array in (indices, u, v, hits))
    if len(indices):
        face_normals = np.asarray(mesh.face_normals) @ transform[:3, :3].T
        normals = face_normals[hits]
        face_origins = (
            mesh.triangles[hits, 0] @ transform[:3, :3].T + transform[:3, 3]
        )
        ray_at_reference = points[indices] / points[indices, 2, None]
        divisor = np.einsum("ij,ij->i", normals, ray_at_reference)
        plane_depth = np.divide(
            np.einsum("ij,ij->i", normals, face_origins),
            divisor,
            out=np.full(len(indices), np.inf),
            where=np.abs(divisor) > 1e-12,
        )
        same_surface = (hits == reference.face_index[indices]) | (
            (np.abs(plane_depth - points[indices, 2]) <= 0.00001)
            & (
                np.einsum(
                    "ij,ij->i",
                    normals,
                    face_normals[reference.face_index[indices]],
                )
                > 0.98
            )
        )
        visible[indices] = same_surface
        measured_z = observation.depth_m[v, u]
        intrinsic = calibration.intrinsic
        measured_points = np.column_stack(
            [
                (u - intrinsic[0, 2]) * measured_z / intrinsic[0, 0],
                (v - intrinsic[1, 2]) * measured_z / intrinsic[1, 1],
                measured_z,
            ]
        )
        distance = np.linalg.norm(measured_points - points[indices], axis=1)
        covered[indices] = same_surface & (distance <= 0.0015)
    metrics = {}
    for name, mask in reference.regions.items():
        total = int(mask.sum())
        metrics[name] = {
            "reference_samples": total,
            "in_fov_samples": int((inside & mask).sum()),
            "first_surface_visible_samples": int((visible & mask).sum()),
            "covered_samples": int((covered & mask).sum()),
            "effective_coverage_fraction": (
                float(covered[mask].mean()) if total else None
            ),
            "geometry_visibility_fraction": (
                float(visible[mask].mean()) if total else None
            ),
            "status": (
                "no_reference_samples"
                if not total
                else "observed"
                if (covered & mask).any()
                else "missing"
            ),
        }
    return covered, visible, metrics


def repeat_statistics(depth_frames):
    """Compute fixed-pixel repeatability, leaving never-observed pixels empty."""
    frames = np.asarray(depth_frames, float)
    if frames.ndim != 3 or len(frames) < 2:
        raise ValueError("Repeat statistics require at least two depth images")
    finite = np.isfinite(frames)
    counts = finite.sum(axis=0)
    total = np.where(finite, frames, 0).sum(axis=0)
    mean = np.divide(
        total, counts, out=np.full(total.shape, np.nan), where=counts > 0
    )
    squares = np.where(finite, frames - mean, 0) ** 2
    variance = np.divide(
        squares.sum(axis=0),
        counts - 1,
        out=np.full(total.shape, np.nan),
        where=counts > 1,
    )
    std_mm = np.sqrt(variance) * 1000
    valid_counts = finite.sum(axis=(1, 2))
    common = counts == len(frames)
    values = std_mm[common]
    summary = {
        "frames": len(frames),
        "valid_points_min": int(valid_counts.min()),
        "valid_points_max": int(valid_counts.max()),
        "valid_points_mean": float(valid_counts.mean()),
        "valid_points_sample_std": float(valid_counts.std(ddof=1)),
        "all_frame_common_pixels": int(common.sum()),
        "never_observed_pixels": int((counts == 0).sum()),
        "repeat_depth_std_common_median_mm": float(np.median(values))
        if len(values)
        else None,
        "repeat_depth_std_common_p95_mm": float(np.quantile(values, 0.95))
        if len(values)
        else None,
        "std_convention": "sample_standard_deviation_ddof_1",
    }
    return summary, {
        "mean_depth_m": mean,
        "depth_std_mm": std_mm,
        "valid_frame_count": counts,
    }
