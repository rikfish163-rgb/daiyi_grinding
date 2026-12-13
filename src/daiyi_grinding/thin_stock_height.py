"""Estimate micrometre-scale positive stock on a visible, registered nominal CAD.

The reported heights are normal-direction distances in millimetres. A candidate
is an observation for review, not a tolerance decision or an executable path.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.special import expit

from .thin_stock_detector import align_prior, filtered_mask, valid_depth


@dataclass(frozen=True)
class HeightObservation:
    height_mm: np.ndarray
    standard_error_mm: np.ndarray
    usable: np.ndarray
    registration_residual_mad_mm: float
    rigid_bias_mm_mrad: np.ndarray
    stable_reference: np.ndarray
    optical_bias_mm: np.ndarray | None = None


def estimate_height(depth, nominal, k):
    """Estimate relative height after a small robust point-to-plane bias fit.

    Measurements on CAD depth discontinuities and grazing or unobserved
    surfaces are ineligible. Bias is estimated from the same observation;
    the method assumes that most of the fitted nominal surface is retained.
    """
    z = np.where(valid_depth(nominal), nominal, 0.0).astype(np.float32)
    h, w = z.shape
    yy, xx = np.indices(z.shape, dtype=np.float32)
    rx = (xx - float(k[0, 2])) / float(k[0, 0])
    ry = (yy - float(k[1, 2])) / float(k[1, 1])
    dzdx = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    dzdy = cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    sx = dzdx * float(k[0, 0]) / np.maximum(z, 0.05)
    sy = dzdy * float(k[1, 1]) / np.maximum(z, 0.05)
    nz = 1 + rx * sx + ry * sy
    norm = np.sqrt(sx * sx + sy * sy + nz * nz)
    inv = 1 / np.maximum(norm, 1e-6)
    normal = np.stack((-sx * inv, -sy * inv, nz * inv), axis=-1)
    inside = (
        cv2.erode(
            (z > 0).astype(np.uint8),
            np.ones((3, 3), np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        > 0
    )
    inverse_z = np.divide(1, z, out=np.zeros_like(z), where=z > 0)
    curvature = np.zeros(z.shape, np.float32)
    curvature[1:-1, 1:-1] = (
        (
            np.abs(np.diff(inverse_z, n=2, axis=0)[:, 1:-1])
            + np.abs(np.diff(inverse_z, n=2, axis=1)[1:-1])
        )
        * z[1:-1, 1:-1] ** 2
        * 1000
    )
    geometric = inside & (inv > 0.28) & (curvature < 0.33)
    stable = (
        cv2.erode(
            geometric.astype(np.uint8),
            np.ones((5, 5), np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        > 0
    )
    usable = geometric & valid_depth(depth)
    # Work in camera coordinates. Translation coefficients have units mm and
    # small rotational coefficients mrad, with the cross-product arm in metres.
    xyz = np.stack((rx * z, ry * z, z), axis=-1)
    # An axial depth offset and image-plane slope are not a single rigid
    # translation on several differently oriented CAD facets. Fit their
    # optical-ray components as well, rather than mistaking a minority facet
    # for positive stock. Coefficients are mm per unit normalized camera ray.
    optical = np.stack((inv, inv * rx, inv * ry), axis=-1)
    design = np.concatenate((normal, np.cross(xyz, normal), optical), axis=-1)
    raw = np.where(usable, (z - depth) * inv * 1000, 0).astype(np.float32)
    stride = max(1, int(np.sqrt(max(1, usable.sum() / 5500))))
    sampled = usable[::stride, ::stride]
    coeff = np.zeros(9)
    if sampled.sum() < 40:
        return HeightObservation(
            np.zeros_like(z),
            np.ones_like(z),
            np.zeros_like(usable),
            0.0,
            coeff[:6],
            stable,
            coeff[6:],
        )
    a = design[::stride, ::stride][sampled].astype(float)
    b = raw[::stride, ::stride][sampled].astype(float)
    weights = np.ones_like(b)
    for _ in range(5):
        aw = a * weights[:, None]
        coeff = np.linalg.solve(
            aw.T @ a + np.diag([0.002] * 3 + [0.01] * 3 + [0.002] * 3),
            aw.T @ b,
        )
        err = b - a @ coeff
        mad = max(
            0.018, float(1.4826 * np.median(np.abs(err - np.median(err))))
        )
        weights = 1 / (1 + (err / (2.25 * mad)) ** 2)
    residual = raw - np.einsum("ijk,k->ij", design, coeff.astype(np.float32))
    # Low-sample holes do not acquire a height estimate from their neighbours.
    kernel = cv2.getGaussianKernel(5, 0.95, cv2.CV_32F)
    weight = usable.astype(np.float32)
    mass = cv2.sepFilter2D(weight, -1, kernel, kernel)
    mass2 = cv2.sepFilter2D(weight, -1, kernel**2, kernel**2)
    height = cv2.sepFilter2D(
        np.clip(residual, -8, 8) * weight, -1, kernel, kernel
    ) / np.maximum(mass, 1e-6)
    usable &= mass > 0.40
    standard_error = np.maximum(
        0.012, mad * np.sqrt(mass2) / np.maximum(mass, 1e-6)
    )
    height[~usable] = 0
    return HeightObservation(
        height, standard_error, usable, mad, coeff[:6], stable, coeff[6:]
    )


def height_evidence(before, after, *, require_prior=True):
    """Return signed residual and support probability from physically observable inputs."""
    prior, _ = align_prior(before, after)
    old = estimate_height(prior, after.nominal, after.K)
    new = estimate_height(after.depth, after.nominal, after.K)
    prob = expit(
        (new.height_mm - 0.035) / np.maximum(new.standard_error_mm, 0.012) - 2.0
    ).astype(np.float32)
    support = new.usable.copy()
    if require_prior:
        prior_excess = old.usable & (
            old.height_mm > np.maximum(0.14, 2.5 * old.standard_error_mm)
        )
        support &= cv2.dilate(
            prior_excess.astype(np.uint8), np.ones((5, 5), np.uint8)
        ).astype(bool)
    prob[~support] = 0
    return prob, new


def corroborated_masks(captures):
    """Require post-height evidence at corresponding measurements in two distinct views."""
    from .thin_stock_fusion import choose_maps, fuse_measured

    frames, probs, ok = captures[0]
    local, _ = choose_maps(
        "repeat" if len(captures) == 3 else "single",
        frames,
        probs,
        ok,
        captures[1:],
    )
    result = []
    for i, (anchor, prob) in enumerate(zip(frames, local, strict=True)):
        corroborated = np.zeros(prob.shape, bool)
        for j, (other, evidence) in enumerate(zip(frames, local, strict=True)):
            if (
                j == i
                or not ok[j]
                or np.allclose(anchor.pose, other.pose, rtol=0, atol=1e-6)
            ):
                continue
            # A foreground vote is only made by a measured, non-occluded corresponding pixel.
            votes, _ = fuse_measured(
                anchor,
                np.zeros_like(prob),
                [(other, (evidence >= 0.5).astype(np.float32), True)],
            )
            corroborated |= votes > 0
        result.append(filtered_mask(np.where(corroborated, prob, 0), 0.5, 3))
    return result


def height_mask(probability):
    return filtered_mask(probability, 0.5, 3)
