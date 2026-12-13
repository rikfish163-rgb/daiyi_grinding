"""Same-workpiece RGB-D reinspection for a measured post-grinding surface."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .company_evaluation import observation_status, save_evaluation

FEATURES = (
    "post_red",
    "post_green",
    "post_blue",
    "post_detail",
    "prior_detail",
    "post_depth_valid",
    "prior_depth_valid",
    "cad_valid",
    "cad_depth",
    "cad_incidence",
    "post_cad_residual",
    "local_post_residual",
    "local_post_residual_wide",
    "prior_cad_residual",
    "removed_depth",
    "removed_depth_local_mean",
    "removed_depth_wide_mean",
    "fitted_post_excess",
    "post_axial_gradient_x",
    "post_axial_gradient_y",
)
VERSION = "thin-stock-paired-rgbd-v1"


@dataclass(frozen=True)
class SurfaceFrame:
    """Observed optical depth and registered parent-CAD depth in metres, OpenCV camera."""

    rgb: np.ndarray
    depth: np.ndarray
    nominal: np.ndarray
    K: np.ndarray
    pose: np.ndarray
    instance: str | None = None

    def __post_init__(self):
        h, w = self.depth.shape
        if (
            min(h, w) < 8
            or self.nominal.shape != (h, w)
            or self.rgb.shape != (h, w, 3)
            or self.rgb.dtype != np.uint8
            or self.K.shape != (3, 3)
            or self.pose.shape != (4, 4)
            or not np.isfinite(self.K).all()
            or min(self.K[0, 0], self.K[1, 1]) <= 0
            or not np.isfinite(self.pose).all()
            or not np.allclose(self.pose[-1], [0, 0, 0, 1])
            or not np.allclose(
                self.pose[:3, :3].T @ self.pose[:3, :3], np.eye(3), atol=1e-5
            )
            or not np.isclose(np.linalg.det(self.pose[:3, :3]), 1, atol=1e-5)
        ):
            raise ValueError(
                "Invalid RGB-D shapes, intrinsics or camera-to-workpiece pose"
            )


def load_frame(path, instance=None):
    """Read only public image, measured depth, parent CAD and calibration fields."""
    path = Path(path)
    if path.is_dir():
        meta = json.loads((path / "meta.json").read_text())
        cam = meta["camera"]
        identity = meta.get("case_id", instance)
        if instance is not None and identity != instance:
            raise ValueError(
                "Declared workpiece instance differs from the observation"
            )
        with (
            np.load(path / "arrays.npz", allow_pickle=False) as z,
            Image.open(path / "rgb.png") as image,
        ):
            return SurfaceFrame(
                np.array(image.convert("RGB")),
                z["depth_m"],
                z["depth_nominal_m"],
                np.asarray(cam["K"]),
                np.asarray(cam["T_workpiece_from_camera"]),
                identity,
            )
    with np.load(path, allow_pickle=False) as z:
        if "T_workpiece_from_camera" in z:
            return SurfaceFrame(
                z["rgb"],
                z["depth_m"],
                z["depth_nominal_m"],
                z["K"],
                z["T_workpiece_from_camera"],
                instance,
            )
        # Raw workstation inspection uses the same optical convention.
        return SurfaceFrame(
            z["rgb"],
            z["depth"],
            z["reference_depth"],
            z["K"],
            z["T_workpiece_camera"],
            instance,
        )


def valid_depth(z):
    return np.isfinite(z) & (z > 0.05) & (z < 10.0)


def candidate_points(frame, mask):
    """Return source rows/columns and measured points in the workpiece frame, in metres."""
    if mask.shape != frame.depth.shape:
        raise ValueError("Candidate mask and measured image dimensions differ")
    y, x = np.nonzero(mask & valid_depth(frame.depth))
    depth = frame.depth[y, x]
    xyz = np.column_stack(
        (
            (x - frame.K[0, 2]) * depth / frame.K[0, 0],
            (y - frame.K[1, 2]) * depth / frame.K[1, 1],
            depth,
        )
    )
    return {
        "source_pixels_rc": np.column_stack((y, x)).astype(np.int32),
        "workpiece_points_m": xyz @ frame.pose[:3, :3].T + frame.pose[:3, 3],
    }


def align_prior(prior, current):
    """Z-buffer measured prior points at the current calibrated camera, retaining holes."""
    if (
        prior.instance is not None
        and current.instance is not None
        and prior.instance != current.instance
    ):
        raise ValueError(
            "Pre and post observations belong to different workpiece instances"
        )
    if (
        prior.depth.shape == current.depth.shape
        and np.array_equal(prior.K, current.K)
        and np.allclose(prior.pose, current.pose, rtol=0, atol=1e-10)
    ):
        return prior.depth, prior.rgb
    valid = valid_depth(prior.depth)
    y, x = np.nonzero(valid)
    z = prior.depth[y, x]
    xyz = np.column_stack(
        (
            (x - prior.K[0, 2]) * z / prior.K[0, 0],
            (y - prior.K[1, 2]) * z / prior.K[1, 1],
            z,
        )
    )
    rotation = current.pose[:3, :3].T @ prior.pose[:3, :3]
    offset = current.pose[:3, :3].T @ (prior.pose[:3, 3] - current.pose[:3, 3])
    pts = xyz @ rotation.T + offset
    height, width = current.depth.shape
    optical = pts[:, 2]
    denom = np.where(optical > 0, optical, 1.0)
    col = np.rint(current.K[0, 0] * pts[:, 0] / denom + current.K[0, 2]).astype(
        np.int64
    )
    row = np.rint(current.K[1, 1] * pts[:, 1] / denom + current.K[1, 2]).astype(
        np.int64
    )
    visible = (
        valid_depth(optical)
        & (col >= 0)
        & (col < width)
        & (row >= 0)
        & (row < height)
    )
    idx = np.flatnonzero(visible)
    flat = row[idx] * width + col[idx]
    order = np.lexsort((optical[idx], flat))
    sorted_flat = flat[order]
    first = (
        np.r_[True, sorted_flat[1:] != sorted_flat[:-1]]
        if len(order)
        else np.empty(0, bool)
    )
    source = idx[order[first]]
    dest = sorted_flat[first]
    depth = np.full(height * width, np.nan, np.float32)
    rgb = np.zeros((height * width, 3), np.uint8)
    depth[dest] = optical[source]
    rgb[dest] = prior.rgb[y[source], x[source]]
    return depth.reshape(height, width), rgb.reshape(height, width, 3)


def _smooth(values, weights, sigma):
    weight = weights.astype(np.float32, copy=False)
    numerator = cv2.GaussianBlur(values * weight, (0, 0), sigma)
    mass = cv2.GaussianBlur(weight, (0, 0), sigma)
    return np.divide(
        numerator, mass, out=np.zeros_like(numerator), where=mass > 1e-4
    )


def _compress(value, scale):
    return np.arcsinh(value / scale) / 3.0


def _detail(rgb, valid):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    return np.where(valid, (gray - _smooth(gray, valid, 3)) * 6, 0)


def pair_features(prior, current, *, aligned=None):
    """Build local surface and removed-depth evidence from the two observations."""
    before, rgb_before = (
        align_prior(prior, current) if aligned is None else aligned
    )
    depth = current.depth.astype(np.float32, copy=False)
    nominal = current.nominal.astype(np.float32, copy=False)
    good, pgood, cgood = (
        valid_depth(depth),
        valid_depth(before),
        valid_depth(nominal),
    )
    paired = good & pgood
    nominal_safe = np.where(cgood, nominal, 0)
    gx = cv2.Sobel(nominal_safe, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    gy = cv2.Sobel(nominal_safe, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    fx, fy = current.K[0, 0], current.K[1, 1]
    slope_x = gx * float(fx) / np.maximum(nominal_safe, 0.05)
    slope_y = gy * float(fy) / np.maximum(nominal_safe, 0.05)
    incidence = (1.0 / np.sqrt(1 + slope_x**2 + slope_y**2)).astype(np.float32)
    # The optical-to-normal scale is approximate; preserve the gradient at CAD edges separately.
    scale = np.where(cgood, np.clip(incidence, 0.15, 1.0), 1.0) * 1000
    delta = np.where(paired, np.clip((depth - before) * scale, -12, 24), 0)
    valid = good & cgood
    post = np.where(valid, np.clip((nominal - depth) * scale, -20, 20), 0)
    pre = np.where(
        pgood & cgood, np.clip((nominal - before) * scale, -20, 20), 0
    )
    for field, mask in ((delta, paired), (post, valid), (pre, pgood & cgood)):
        sample = field[::5, ::5][mask[::5, ::5]]
        if sample.size:
            field[mask] -= np.median(sample)
    small = _smooth(post, valid, 2)
    wide = _smooth(post, valid, 9)
    ds = _smooth(delta, paired, 2)
    dw = _smooth(delta, paired, 8)
    # Estimate parent CAD bias on unchanged neighbouring measurements. No clean
    # same-part observation enters this estimator, even during training.
    stable = (valid & paired).astype(np.float32) / (
        1 + (np.maximum(ds, 0) / 0.27) ** 4
    )
    bias = _smooth(post, stable, 16)
    rgb = current.rgb.astype(np.float32) / 127.5 - 1.0
    channels = [
        *rgb.transpose(2, 0, 1),
        _detail(current.rgb, good),
        _detail(rgb_before, pgood),
        good,
        pgood,
        cgood,
        np.where(cgood, np.log(np.maximum(nominal_safe, 0.05) / 0.3), 0),
        incidence,
        _compress(post, 0.45),
        _compress(post - small, 0.18),
        _compress(small - wide, 0.09),
        _compress(pre, 0.7),
        _compress(delta, 0.30),
        _compress(ds, 0.25),
        _compress(dw, 0.25),
        _compress(small - bias, 0.12),
        _compress(slope_x, 0.5),
        _compress(slope_y, 0.5),
    ]
    return np.clip(np.stack(channels).astype(np.float32), -3, 3)


def quantize(features):
    return np.rint(np.clip(features, -3, 3) * 40).astype(np.int8)


def filtered_mask(probability, threshold, min_area):
    mask = (probability >= threshold).astype(np.uint8)
    if min_area <= 1 or not mask.any():
        return mask.astype(bool)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    return keep[labels]


def load_network(width):
    from torch import nn

    from .defect_network import DefectUNet

    model = DefectUNet(len(FEATURES), width)
    model.head = nn.Conv2d(width, 1, 1)
    return model


PRIOR_CHANNELS = [
    FEATURES.index(name)
    for name in (
        "prior_detail",
        "prior_depth_valid",
        "prior_cad_residual",
        "removed_depth",
        "removed_depth_local_mean",
        "removed_depth_wide_mean",
        "fitted_post_excess",
    )
]


class ThinStockDetector:
    """Frozen binary detector, returning a post-frame candidate mask and support status."""

    def __init__(self, checkpoint, device="cpu"):
        import torch

        package = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (
            package["version"] != VERSION
            or list(FEATURES) != package["features"]
        ):
            raise ValueError("Incompatible thin-stock detector checkpoint")
        self.model = load_network(package["width"]).eval().to(device)
        self.model.load_state_dict(package["weights"], strict=True)
        self.device = device
        self.post_only = package.get("post_only", False)
        self.threshold = package["threshold"]
        self.min_area = package["min_area"]

    def probabilities(self, prior, current):
        import torch

        status = observation_status(current.depth, current.nominal)
        aligned = align_prior(prior, current)
        before = aligned[0]
        overlap = valid_depth(before) & valid_depth(current.depth)
        status["paired_valid_pixels"] = int(overlap.sum())
        status["eligible"] = bool(
            status["eligible"] and overlap.sum() >= max(1, 0.005 * overlap.size)
        )
        if not status["eligible"]:
            return np.zeros(current.depth.shape, np.float32), status
        x = (
            quantize(pair_features(prior, current, aligned=aligned)).astype(
                np.float32
            )
            / 40
        )
        if self.post_only:
            x[PRIOR_CHANNELS] = 0
        with torch.inference_mode():
            prob = (
                self.model(torch.from_numpy(x[None]).to(self.device))
                .sigmoid()[0, 0]
                .cpu()
                .numpy()
            )
        prob[~valid_depth(current.depth)] = 0
        return prob, status

    def predict(self, prior, current):
        prob, status = self.probabilities(prior, current)
        return filtered_mask(prob, self.threshold, self.min_area), status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--instance",
        help="Same physical or simulated part identifier, required for unlabelled sensor archives",
    )
    a = parser.parse_args()
    before, after = (
        load_frame(a.before, a.instance),
        load_frame(a.after, a.instance),
    )
    if not before.instance or not after.instance:
        parser.error(
            "Provide --instance for measurements without an embedded part identity"
        )
    mask, status = ThinStockDetector(a.checkpoint, a.device).predict(
        before, after
    )
    a.output.mkdir(parents=True, exist_ok=False)
    Image.fromarray(mask.astype(np.uint8) * 255).save(
        a.output / "candidate.png"
    )
    np.savez_compressed(
        a.output / "candidate_points.npz", **candidate_points(after, mask)
    )
    save_evaluation(
        a.output / "status.json",
        {
            "sensor_status": status,
            "candidate_pixels": int(mask.sum()),
            "physical_release": False,
            "scope": "image candidates for independent measurement",
        },
    )


if __name__ == "__main__":
    main()
