"""Point cloud construction utilities."""

from __future__ import annotations

import cv2
import numpy as np
import open3d as o3d

from core.projection import depth_to_points, points_to_depth


def image_to_pc(
    raw_depth: np.ndarray,
    K: np.ndarray,
    max_depth: float,
) -> o3d.geometry.PointCloud:
    """Build a camera-frame point cloud from a metric depth image.

    Args:
        raw_depth: (H, W) depth in meters.
        K: (3, 3) camera intrinsics.
        max_depth: Truncate depths beyond this (meters).
    Returns:
        pcd: Open3D point cloud.
    """
    h, w = raw_depth.shape
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, fx, fy, cx, cy)
    return o3d.geometry.PointCloud.create_from_depth_image(
        o3d.geometry.Image(np.asarray(raw_depth, dtype=np.float32)),
        intrinsic,
        depth_scale=1.0,
        depth_trunc=max_depth,
    )


def compute_normals(
    pcd: o3d.geometry.PointCloud,
    K: np.ndarray,
    height: int,
    width: int,
    *,
    max_depth: float | None = None,
    window_size: int = 5,
) -> o3d.geometry.PointCloud:
    """Estimate OpenCV FALS normals from pcd and write them in place.

    Args:
        pcd: Open3D point cloud.
        K: (3, 3) camera intrinsics.
        height: Image height.
        width: Image width.
        max_depth: Truncate depths beyond this (meters).
        window_size: Window size for FALS.
    """
    depth = points_to_depth(
        np.asarray(pcd.points), K, height=height, width=width
    )
    estimator = cv2.RgbdNormals_create(
        height,
        width,
        cv2.CV_32F,
        np.asarray(K, dtype=np.float32),
        window_size,
        cv2.RgbdNormals_RGBD_NORMALS_METHOD_FALS,
    )
    points = depth_to_points(depth, K, homogeneous=True)
    normals = estimator.apply(points)

    pts = np.asarray(points[..., :3], dtype=np.float64)
    nrm = np.asarray(normals[..., :3], dtype=np.float64)
    valid = (depth > 0) & np.isfinite(nrm).all(axis=-1)
    if max_depth is not None:
        valid &= depth < max_depth
    pts, nrm = pts[valid], nrm[valid]
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True).clip(min=1e-8)

    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.normals = o3d.utility.Vector3dVector(nrm)
    pcd.colors = o3d.utility.Vector3dVector(np.clip(0.5 * (nrm + 1.0), 0.0, 1.0))
    pcd.orient_normals_towards_camera_location(np.zeros(3))
