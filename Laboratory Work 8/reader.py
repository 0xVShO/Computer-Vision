from pathlib import Path
import numpy as np
import open3d as o3d


def view_ply(ply_path: Path, point_size: float = 2.0) -> None:
    """Швидкий перегляд збереженої 3D-хмари точок (.ply)"""
    if not ply_path.exists():
        raise FileNotFoundError(f"Файл не знайдено: {ply_path}")

    pcd = o3d.io.read_point_cloud(str(ply_path))
    print(f"[ІНФО] Завантажено точок: {len(pcd.points)}")

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=f"PLY Viewer — {ply_path.name}", width=1024, height=768)
    vis.add_geometry(pcd)

    opt = vis.get_render_option()
    opt.background_color = np.asarray([0.07, 0.07, 0.07])
    opt.point_size = point_size

    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    view_ply(Path("logs/aloe_multiview.ply"), point_size=2.0)