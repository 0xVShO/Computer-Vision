import math
import cv2
import numpy as np


class CubeRenderer:
    """Клас 3D-перетворень та відмальовки голографічного куба засобами NumPy і OpenCV"""

    CUBE_VERTS = np.array([
        [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
        [-0.5, -0.5,  0.5], [0.5, -0.5,  0.5], [0.5, 0.5,  0.5], [-0.5, 0.5,  0.5],
    ], dtype=np.float32)

    CUBE_FACES = [
        [0, 1, 2, 3], [4, 5, 6, 7],
        [0, 1, 5, 4], [2, 3, 7, 6],
        [1, 2, 6, 5], [0, 3, 7, 4],
    ]

    CUBE_EDGES = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]

    @staticmethod
    def create_gradient_bg(width: int = 640, height: int = 480) -> np.ndarray:
        """Метод генерації темно-синього радіального градієнту для фону стану спокою"""
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        nx = (xx / width - 0.5) * (width / height)
        ny = yy / height - 0.5
        dist = np.clip(np.sqrt(nx * nx + ny * ny) * 1.45, 0.0, 1.0)

        # Блок змішування кольорів у просторі BGR від центру до країв
        center_color = np.array([92, 42, 14], dtype=np.float32)
        edge_color = np.array([22, 8, 3], dtype=np.float32)
        bg = center_color * (1.0 - dist[..., None]) + edge_color * dist[..., None]
        return np.clip(bg, 0, 255).astype(np.uint8)

    @staticmethod
    def euler_rotation(rx: float, ry: float, rz: float = 0.0) -> np.ndarray:
        """Побудова матриці обертання 3x3 за кутами Ейлера"""
        cx, sx = math.cos(rx), math.sin(rx)
        cy, sy = math.cos(ry), math.sin(ry)
        cz, sz = math.cos(rz), math.sin(rz)

        rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
        rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
        rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
        return rot_z @ rot_y @ rot_x

    @staticmethod
    def palm_rotation(landmarks: list) -> np.ndarray:
        """Побудова 3D-базису обертання долоні за точками зап'ястя (0), вказівного (5) та мізинця (17)"""
        def to_3d(idx: int) -> np.ndarray:
            return np.array([
                landmarks[idx].x,
                -landmarks[idx].y,
                -landmarks[idx].z,
            ], dtype=np.float32)

        wrist = to_3d(0)
        index_mcp = to_3d(5)
        pinky_mcp = to_3d(17)

        # Блок ортонормування осей локальної системи координат долоні
        y_approx = 0.5 * (index_mcp + pinky_mcp) - wrist
        x_axis = index_mcp - pinky_mcp

        norm_y = float(np.linalg.norm(y_approx))
        norm_x = float(np.linalg.norm(x_axis))
        if norm_y < 1e-5 or norm_x < 1e-5:
            return np.eye(3, dtype=np.float32)

        y_approx /= norm_y
        x_axis /= norm_x

        z_axis = np.cross(x_axis, y_approx)
        norm_z = float(np.linalg.norm(z_axis))
        if norm_z < 1e-5:
            return np.eye(3, dtype=np.float32)

        z_axis /= norm_z
        y_axis = np.cross(z_axis, x_axis)
        return np.column_stack([x_axis, y_axis, z_axis]).astype(np.float32)

    @staticmethod
    def draw_cube(
        frame: np.ndarray,
        center_px: tuple[float, float],
        scale: float,
        rot_mat: np.ndarray,
        alpha: float = 1.0,
        color_bgr: tuple[int, int, int] = (255, 220, 60)
    ) -> np.ndarray:
        """Метод перспективної проєкції та відмальовки напівпрозорого 3D-куба поверх кадру"""
        if alpha <= 0.02 or scale <= 0.05:
            return frame

        # 1. Обертання вершин у 3D та зсув уздовж осі глибини Z
        verts_3d = (CubeRenderer.CUBE_VERTS * scale) @ rot_mat.T
        verts_3d[:, 2] += 3.2

        # 2. Перспективна проєкція на площину зображення
        focal = 460.0
        cx, cy = center_px
        depth = np.maximum(verts_3d[:, 2], 0.2)
        pts_2d = np.stack([
            cx + focal * (verts_3d[:, 0] / depth),
            cy - focal * (verts_3d[:, 1] / depth),
        ], axis=1)
        pts_int = pts_2d.astype(np.int32)

        # 3. Відмальовка напівпрозорих граней (алгоритм художника: від дальніх до ближніх)
        faces_sorted = sorted(
            CubeRenderer.CUBE_FACES,
            key=lambda f: float(np.mean(verts_3d[f, 2])),
            reverse=True
        )
        face_overlay = frame.copy()
        fill_bgr = (
            int(color_bgr[0] * 0.70),
            int(color_bgr[1] * 0.60),
            int(color_bgr[2] * 0.35),
        )
        for face in faces_sorted:
            cv2.fillConvexPoly(face_overlay, pts_int[face], fill_bgr)

        blended = cv2.addWeighted(
            face_overlay, 0.28 * alpha, frame, 1.0 - 0.28 * alpha, 0
        )

        # 4. Відмальовка яскравого каркаса ребер куба
        edge_overlay = blended.copy()
        for start_idx, end_idx in CubeRenderer.CUBE_EDGES:
            cv2.line(
                edge_overlay,
                tuple(pts_int[start_idx]),
                tuple(pts_int[end_idx]),
                color_bgr,
                2,
                cv2.LINE_AA
            )

        return cv2.addWeighted(
            edge_overlay, 0.90 * alpha, blended, 1.0 - 0.90 * alpha, 0
        )  # Повертаємо кадр із накладеною голограмою