"""Pinhole camera projection utilities."""

from __future__ import annotations

import numpy as np


def intrinsics(K: np.ndarray) -> tuple[float, float, float, float]:
    K = np.asarray(K, dtype=np.float64)
    if K.shape != (3, 3):
        raise ValueError(f"K must have shape (3, 3), got {K.shape}")
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    return fx, fy, cx, cy


def depth_to_points(
    depth: np.ndarray,
    K: np.ndarray,
    *,
    homogeneous: bool = False,
) -> np.ndarray:
    """Project a depth map to camera-frame 3D points.

    Uses the pinhole model::

        X = (u - cx) * Z / fx
        Y = (v - cy) * Z / fy
        Z = depth

    Args:
        depth: (H, W) depth image (Z in camera frame).
        K: (3, 3) camera intrinsic matrix.
        homogeneous: If True, return (H, W, 4) with a trailing ones channel

    Returns:
        (H, W, 3) or (H, W, 4) float32 points.
    """
    depth = np.asarray(depth)
    if depth.ndim != 2:
        raise ValueError(f"depth must be (H, W), got {depth.shape}")

    fx, fy, cx, cy = intrinsics(K)
    h, w = depth.shape
    u, v = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32),
    )
    z = depth.astype(np.float32, copy=False)
    x = (u - np.float32(cx)) * z / np.float32(fx)
    y = (v - np.float32(cy)) * z / np.float32(fy)

    if homogeneous:
        return np.stack([x, y, z, np.ones_like(z)], axis=-1)
    return np.stack([x, y, z], axis=-1)


def points_to_depth(
    points: np.ndarray,
    K: np.ndarray,
    *,
    height: int | None = None,
    width: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | np.ndarray:
    """Project camera-frame 3D points to pixel coordinates.

    Uses::

        u = fx * X / Z + cx
        v = fy * Y / Z + cy

    Args:
        points: (..., 3) or (..., 4) points; only XYZ are used. Z is depth.
        K: (3, 3) camera intrinsic matrix.
        height: If set with width, rasterize into an (H, W) depth image
            (later points overwrite earlier ones). Otherwise return (u, v, z).
        width: See height.

    Returns:
        If height/width are omitted: (u, v, z) each with shape points.shape[:-1].
        If both are set: (H, W) float32 depth image (zeros where empty).
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[-1] not in (3, 4):
        raise ValueError(f"points last dim must be 3 or 4, got {pts.shape}")

    fx, fy, cx, cy = intrinsics(K)
    x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]

    # Avoid divide-by-zero; invalid depths get NaN u/v.
    z_safe = np.where(np.abs(z) > 1e-12, z, np.nan)
    u = fx * x / z_safe + cx
    v = fy * y / z_safe + cy

    if height is None and width is None:
        return u, v, z

    if height is None or width is None:
        raise ValueError("height and width must both be set to rasterize a depth map")

    depth_img = np.zeros((height, width), dtype=np.float32)
    flat_u = u.reshape(-1)
    flat_v = v.reshape(-1)
    flat_z = z.reshape(-1)
    valid = (
        np.isfinite(flat_u)
        & np.isfinite(flat_v)
        & np.isfinite(flat_z)
        & (flat_z > 0)
    )
    ui = np.rint(flat_u[valid]).astype(np.intp)
    vi = np.rint(flat_v[valid]).astype(np.intp)
    in_bounds = (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
    ui, vi = ui[in_bounds], vi[in_bounds]
    depth_img[vi, ui] = flat_z[valid][in_bounds].astype(np.float32)
    return depth_img
