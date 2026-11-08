"""Open3D visualization helpers."""

from __future__ import annotations

import open3d as o3d


def compare_point_clouds(
    pcd_a: o3d.geometry.PointCloud,
    pcd_b: o3d.geometry.PointCloud,
    *,
    color_a: tuple[float, float, float] = (0.65, 0.65, 0.65),
    color_b: tuple[float, float, float] = (1.0, 0.15, 0.15),
) -> None:
    """Draw two point clouds together (default: gray vs red)."""
    a, b = o3d.geometry.PointCloud(pcd_a), o3d.geometry.PointCloud(pcd_b)
    a.paint_uniform_color(color_a)
    b.paint_uniform_color(color_b)
    print(f"a={len(a.points)}  b={len(b.points)}")
    draw_geometries([a, b], window_name=f"compare (a={color_a}, b={color_b})")


def draw_geometries(geometry_list, *, flip_camera_frame: bool = True, **kwargs) -> None:
    """Open3D visualization with an OpenCV camera-frame view by default."""
    if not flip_camera_frame:
        o3d.visualization.draw_geometries(geometry_list, **kwargs)
        return

    kwargs.setdefault("front", [0.0, 0.0, -1.0])
    kwargs.setdefault("up", [0.0, -1.0, 0.0])
    kwargs.setdefault("zoom", 0.1)
    kwargs.setdefault("lookat", [0.0, 0.0, 1.0])

    def reset(vis):
        c = vis.get_view_control()
        c.set_front(kwargs["front"])
        c.set_up(kwargs["up"])
        c.set_lookat(kwargs["lookat"])
        c.set_zoom(kwargs["zoom"])
        return False

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name=kwargs.get("window_name", "Open3D"))
    for g in geometry_list:
        vis.add_geometry(g)

    opt = vis.get_render_option()
    for key, value in kwargs.items():
        if hasattr(opt, key):
            setattr(opt, key, value)

    reset(vis)
    vis.register_key_callback(ord("R"), reset)
    vis.register_key_callback(ord("r"), reset)
    vis.run()
    vis.destroy_window()
