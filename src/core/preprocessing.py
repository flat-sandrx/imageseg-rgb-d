from collections import defaultdict

import numpy as np
import open3d as o3d

def view_filter_difference(
    pcd: o3d.geometry.PointCloud,
    keep_indices,
    *,
    kept_color: tuple[float, float, float] = (0.65, 0.65, 0.65),
    removed_color: tuple[float, float, float] = (1.0, 0.15, 0.15),
) -> None:
    """Show kept vs removed points after filtering (default: gray=kept, red=removed)   

    Args:
        pcd: Original (unfiltered) point cloud
        keep_indices: Indices of points retained by the filter
        kept_color: RGB color for retained points 
        removed_color: RGB color for removed outliers 
    """
    n = len(pcd.points)
    keep = np.zeros(n, dtype=bool)
    keep[np.asarray(keep_indices, dtype=np.intp)] = True

    kept = pcd.select_by_index(np.flatnonzero(keep))
    removed = pcd.select_by_index(np.flatnonzero(~keep))
    kept.paint_uniform_color(kept_color)
    removed.paint_uniform_color(removed_color)

    print(f"kept={len(kept.points)}  removed={len(removed.points)}")
    o3d.visualization.draw_geometries(
        [kept, removed],
        window_name=f"Filter difference (kept={kept_color}, removed={removed_color})",
    )
