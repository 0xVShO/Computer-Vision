from pathlib import Path
import cv2
import numpy as np
import open3d as o3d
from PIL import Image


class MultiViewStereoFusion:
    """Загальний клас для 3D-реконструкції об'єкта за серією знімків (>2 камер)"""

    def __init__(
        self,
        image_dir: Path,
        downscale: bool = True,
        base_max_disp: int = 36,
        block_size: int = 5,
        max_step: int = 2,
    ):
        """Ініціалізація початкових параметрів стереореконструкції"""
        self.image_dir = image_dir
        self.downscale = downscale
        self.base_max_disp = base_max_disp
        self.block_size = block_size
        self.max_step = max_step

        self.images: list[np.ndarray] = []
        self.ref_idx: int = 0
        self.ref_disp: np.ndarray | None = None

        # Перевірка наявності WLS-фільтра в модулі ximgproc
        self.has_wls = hasattr(cv2, "ximgproc") and hasattr(
            cv2.ximgproc, "createDisparityWLSFilter"
        )

    def load_images(self) -> None:
        """Метод завантаження та підготовки серії знімків"""
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        paths = sorted(
            [p for p in self.image_dir.iterdir() if p.suffix.lower() in exts]
        )
        if len(paths) < 3:
            raise ValueError(f"Потрібно щонайменше 3 фото у {self.image_dir}")

        for p in paths:
            img = cv2.imread(str(p))
            if img is None:
                continue
            if self.downscale:
                img = cv2.pyrDown(img)
            self.images.append(img)

        self.ref_idx = len(self.images) // 2
        h, w = self.images[0].shape[:2]
        wls_status = "УВІМКНЕНО" if self.has_wls else "ВИМКНЕНО"
        print(f"[ІНФО] Завантажено {len(self.images)} камер ({w}x{h}) | WLS: {wls_status}")

    def _compute_pair_disparity(
        self, base_img: np.ndarray, other_img: np.ndarray, step: int
    ) -> np.ndarray:
        """Обчислення карти невідповідності для пари камер методом StereoSGBM"""
        abs_step = abs(step)
        num_disp = int(np.ceil((self.base_max_disp * abs_step) / 16.0)) * 16

        # Блок ініціалізації алгоритму StereoSGBM
        left_matcher = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=num_disp,
            blockSize=self.block_size,
            P1=8 * 3 * self.block_size**2,
            P2=32 * 3 * self.block_size**2,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32,
            preFilterCap=63,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

        # Віддзеркалення для лівих камер, щоб опорна завжди була зліва
        if step < 0:
            left_img = cv2.flip(base_img, 1)
            right_img = cv2.flip(other_img, 1)
        else:
            left_img = base_img
            right_img = other_img

        # Блок WLS-фільтрації для згладжування та збереження границь
        if self.has_wls:
            right_matcher = cv2.ximgproc.createRightMatcher(left_matcher)
            disp_l = left_matcher.compute(left_img, right_img)
            disp_r = right_matcher.compute(right_img, left_img)

            wls_filter = cv2.ximgproc.createDisparityWLSFilter(matcher_left=left_matcher)
            wls_filter.setLambda(8000.0)
            wls_filter.setSigmaColor(1.5)
            disp = wls_filter.filter(disp_l, left_img, None, disp_r).astype(np.float32) / 16.0
        else:
            disp = left_matcher.compute(left_img, right_img).astype(np.float32) / 16.0

        if step < 0:
            disp = cv2.flip(disp, 1)

        # Відсікання невалідних значень та нормалізація на базу
        disp[disp <= 0.5] = np.nan
        return disp / float(abs_step)

    def _compute_view_disparity(self, view_idx: int) -> np.ndarray:
        """Злиття карт невідповідності для обраного ракурсу за медіаною"""
        base_img = self.images[view_idx]
        disp_stack: list[np.ndarray] = []

        for other_idx, other_img in enumerate(self.images):
            if other_idx == view_idx:
                continue
            step = other_idx - view_idx
            if abs(step) > self.max_step:
                continue
            norm_disp = self._compute_pair_disparity(base_img, other_img, step)
            disp_stack.append(norm_disp)

        # Об'єднання карт по медіані для зменшення шуму
        stack_arr = np.stack(disp_stack, axis=0)
        with np.errstate(all="ignore"):
            fused = np.nanmedian(stack_arr, axis=0).astype(np.float32)

        valid_mask = np.isfinite(fused)
        fused_clean = np.where(valid_mask, fused, 0.0).astype(np.float32)
        fused_clean = cv2.medianBlur(fused_clean, 3)
        fused_clean[~valid_mask] = 0.0
        return fused_clean

    @staticmethod
    def _build_inpainted_hole_patch(
        img_bgr: np.ndarray, disp: np.ndarray, Q: np.ndarray, margin: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Метод відновлення прихованих ділянок фону (оклюзій) за об'єктом"""
        h, w = disp.shape
        bg_row_disp = np.zeros(h, dtype=np.float32)

        # Оцінка базової глибини фону по рядках
        for y in range(h):
            row_vals = disp[y][disp[y] > 1.0]
            if len(row_vals) > 20:
                bg_row_disp[y] = np.percentile(row_vals, 15)
            elif y > 0:
                bg_row_disp[y] = bg_row_disp[y - 1]

        bg_row_disp = cv2.GaussianBlur(bg_row_disp.reshape(-1, 1), (1, 31), 0).ravel()
        fg_mask = disp > (bg_row_disp[:, None] + 3.0)

        # Створення маски дір із невеликим розширенням
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        hole_mask = cv2.dilate(fg_mask.astype(np.uint8) * 255, kernel) > 0
        mask_u8 = hole_mask.astype(np.uint8) * 255

        # Блок інтерполяції глибини фону в зоні оклюзій
        valid_vals = disp[disp > 0]
        d_min = float(valid_vals.min()) if len(valid_vals) > 0 else 1.0
        d_max = float(valid_vals.max()) if len(valid_vals) > 0 else 40.0

        disp_norm = np.clip(
            (disp - d_min) / max(d_max - d_min, 1e-5) * 255.0, 0, 255
        ).astype(np.uint8)
        disp_inpainted_u8 = cv2.inpaint(disp_norm, mask_u8, 9, cv2.INPAINT_TELEA)
        bg_disp = disp_inpainted_u8.astype(np.float32) / 255.0 * (d_max - d_min) + d_min
        bg_disp = cv2.GaussianBlur(bg_disp, (7, 7), 0)

        # Блок домальовки кольору фону через SimpleLama або OpenCV
        try:
            from simple_lama_inpainting import SimpleLama

            print("[ІНФО] Закриття дір фону через SimpleLama...")
            lama = SimpleLama()
            img_rgb_pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            res_pil = lama(img_rgb_pil, Image.fromarray(mask_u8))
            bg_rgb = np.array(res_pil.convert("RGB"))[:h, :w]
        except Exception as e:
            print(f"[УВАГА] SimpleLama недоступна ({e}), використовується cv2.inpaint...")
            bg_bgr = cv2.inpaint(img_bgr, mask_u8, 7, cv2.INPAINT_TELEA)
            bg_rgb = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB)

        # Проекція в 3D лише відновлених ділянок фону
        pts_3d = cv2.reprojectImageTo3D(bg_disp, Q)
        valid = hole_mask & (bg_disp > 1.0) & np.isfinite(pts_3d[:, :, 2])
        valid[:margin, :] = valid[-margin:, :] = False
        valid[:, :margin] = valid[:, -margin:] = False

        return pts_3d[valid], bg_rgb[valid] / 255.0

    def build_and_visualize(self, output_ply: Path) -> None:
        """Основний метод побудови 3D-хмари точок, збереження та візуалізації"""
        h, w = self.images[0].shape[:2]
        f = 0.8 * w

        # Матриця репроекції Q для переходу в 3D-координати
        Q = np.float32(
            [
                [1, 0, 0, -0.5 * w],
                [0, -1, 0, 0.5 * h],
                [0, 0, 0, -f],
                [0, 0, 1, 0],
            ]
        )

        all_points: list[np.ndarray] = []
        all_colors: list[np.ndarray] = []
        edge_kernel = np.ones((3, 3), np.uint8)
        margin = 8

        # Блок формування 3D-шарів з усіх ракурсів
        for v_idx in range(len(self.images)):
            print(f"[ІНФО] Обробка ракурсу {v_idx + 1}/{len(self.images)}...")
            disp = self._compute_view_disparity(v_idx)
            if v_idx == self.ref_idx:
                self.ref_disp = disp

            # Відсікання артефактів на різких перепадах глибини
            disp_grad = cv2.morphologyEx(disp, cv2.MORPH_GRADIENT, edge_kernel)
            no_flying = disp_grad < 2.2

            pts_3d = cv2.reprojectImageTo3D(disp, Q)
            colors_rgb = cv2.cvtColor(self.images[v_idx], cv2.COLOR_BGR2RGB)

            valid = (disp > 1.0) & no_flying & np.isfinite(pts_3d[:, :, 2])
            valid[:margin, :] = valid[-margin:, :] = False
            valid[:, :margin] = valid[:, -margin:] = False

            pts = pts_3d[valid]
            cols = colors_rgb[valid] / 255.0

            # Зсув координат відносно опорної камери
            pts[:, 0] += float(v_idx - self.ref_idx)

            all_points.append(pts)
            all_colors.append(cols)

        # Додавання відновлених ділянок фону
        if self.ref_disp is not None:
            hole_pts, hole_cols = self._build_inpainted_hole_patch(
                self.images[self.ref_idx], self.ref_disp, Q, margin
            )
            all_points.append(hole_pts)
            all_colors.append(hole_cols)

        # Блок об'єднання точок та очищення хмари від шуму
        merged_pts = np.vstack(all_points)
        merged_cols = np.vstack(all_colors)

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(merged_pts)
        pcd.colors = o3d.utility.Vector3dVector(merged_cols)

        pcd = pcd.voxel_down_sample(voxel_size=0.04)
        pcd_clean, _ = pcd.remove_statistical_outlier(nb_neighbors=24, std_ratio=1.8)

        output_ply.parent.mkdir(parents=True, exist_ok=True)
        o3d.io.write_point_cloud(str(output_ply), pcd_clean)
        print(f"[УСПІХ] Збережено {len(pcd_clean.points)} точок у {output_ply}")

        # Відображення опорного кадру та карти невідповідності
        if self.ref_disp is not None:
            disp_vis = cv2.normalize(
                self.ref_disp, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U
            )
            disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_INFERNO)
            cv2.imshow("Reference View", self.images[self.ref_idx])
            cv2.imshow("Fused Multi-View Disparity (WLS)", disp_color)
            cv2.waitKey(1)

        # Блок 3D-візуалізації в Open3D
        vis = o3d.visualization.Visualizer()
        vis.create_window(
            window_name="Multi-View Dense 3D Reconstruction", width=1024, height=768
        )
        vis.add_geometry(pcd_clean)

        opt = vis.get_render_option()
        opt.background_color = np.asarray([0.07, 0.07, 0.07])
        opt.point_size = 2.0

        vis.run()
        vis.destroy_window()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    mvs = MultiViewStereoFusion(
        image_dir=Path("sources/dataset"),
        downscale=True,
        base_max_disp=36,
        block_size=5,
        max_step=2,
    )
    mvs.load_images()
    mvs.build_and_visualize(Path("logs/aloe_multiview.ply"))