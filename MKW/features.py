import cv2
import numpy as np
from skimage.morphology import h_maxima
from skimage.segmentation import watershed


class FeaturesLib:
    @staticmethod
    def preprocess(image: np.ndarray) -> np.ndarray:
        """Метод первинної обробки зображення для вирівнювання контрасту та згладжування шумів"""
        # Створення об'єкта адаптивного вирівнювання гістограми CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        # Конвертація зображення до колірного простору LAB
        lab_img = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab_img)

        # Фільтрація шумів білатеральним фільтром та підсилення локального контрасту
        l_filtered = cv2.bilateralFilter(l_channel, d=9, sigmaColor=75, sigmaSpace=75)
        l_clahe = clahe.apply(l_filtered)

        # Повернення обробленого зображення у колірний простір BGR
        merged_lab = cv2.merge((l_clahe, a_channel, b_channel))
        return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)

    @staticmethod
    def mask_creation(preprocessed_img: np.ndarray) -> np.ndarray:
        """Побудова глобальної бінарної маски контурів за морфологічним градієнтом та порогом Отсу"""
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        grayscaled_img = cv2.cvtColor(preprocessed_img, cv2.COLOR_BGR2GRAY)
        morph_grad = cv2.morphologyEx(grayscaled_img, cv2.MORPH_GRADIENT, kernel)
        _, binary_img = cv2.threshold(
            morph_grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        morph_open = cv2.morphologyEx(binary_img, cv2.MORPH_OPEN, kernel)
        return cv2.morphologyEx(morph_open, cv2.MORPH_CLOSE, kernel)

    @staticmethod
    def extract_features(
        patch: np.ndarray,
        valid_mask: np.ndarray,
        otsu_patch: np.ndarray
    ) -> np.ndarray:
        """Вилучення вектору з 7 ознак (щільність контурів та статистики LAB) для класифікатора"""
        pixel_count = cv2.countNonZero(valid_mask)
        if pixel_count == 0:
            return np.zeros(7, dtype=np.float32)

        # 1. Щільність білих контурів маски Отсу всередині сегмента
        edges_inside = cv2.bitwise_and(otsu_patch, otsu_patch, mask=valid_mask)
        edge_density = cv2.countNonZero(edges_inside) / pixel_count

        # 2. Колірні статистики у просторі LAB (середнє та стандартне відхилення)
        lab_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
        mean_lab, std_lab = cv2.meanStdDev(lab_patch, mask=valid_mask)
        mean_l, mean_a, mean_b = mean_lab.flatten()
        std_l, std_a, std_b = std_lab.flatten()

        return np.array([
            edge_density,
            mean_l, mean_a, mean_b,
            std_l, std_a, std_b
        ], dtype=np.float32)

    @staticmethod
    def refine_zone_mask(zoom_bgr: np.ndarray, zoom_mask: np.ndarray) -> np.ndarray:
        """М'яко очищає збільшену зону лише від дерев та глибоких тіней, зберігаючи сірі дахи"""
        active = zoom_mask == 255
        if not np.any(active):
            return np.zeros_like(zoom_mask)

        # 1. Видалення яскраво вираженої рослинності за індексом Excess Green
        b, g, r = cv2.split(zoom_bgr.astype(np.float32))
        exg = 2.0 * g - r - b
        is_vegetation = ((g > r + 5.0) & (g > b + 4.0) & (exg > 12.0)) | (exg > 24.0)

        # 2. Відсікання лише глибоких тіней і темних крон (канал L у просторі LAB)
        lab = cv2.cvtColor(zoom_bgr, cv2.COLOR_BGR2LAB)
        l_chan = lab[:, :, 0]

        keep = active & (~is_vegetation) & (l_chan >= 66)
        if int(np.sum(keep)) < 25:
            return np.zeros_like(zoom_mask)

        # 3. М'яка адаптивна корекція темного фону (обмежена зверху L=96, щоб не зрізати сірі дахи)
        l_vals = l_chan[keep]
        p15, p85 = np.percentile(l_vals, [15, 85])

        if (p85 - p15) > 35.0:
            otsu_thresh, _ = cv2.threshold(
                l_vals.reshape(-1, 1).astype(np.uint8),
                0,
                255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            soft_thresh = float(np.clip(otsu_thresh * 0.78, 70.0, 96.0))
            keep = keep & (l_chan >= soft_thresh)

        refined = np.zeros_like(zoom_mask)
        refined[keep] = 255

        # 4. Делікатна морфологія: прибирає шум, але не руйнує вузькі корпуси будівель
        k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        refined = cv2.morphologyEx(refined, cv2.MORPH_OPEN, k_small)
        refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, k_small)
        return refined

    @staticmethod
    def split_merged_mask(
        zoom_bgr: np.ndarray,
        zoom_mask: np.ndarray,
        scale: float
    ) -> tuple[list[np.ndarray], np.ndarray]:
        """Розділяє злиплі будівлі через прорізання темних зазорів (Black-Hat) та Watershed із h-максимумами"""
        if cv2.countNonZero(zoom_mask) == 0:
            return [], np.zeros_like(zoom_mask)

        # 1. Пошук і прорізання вузьких темних щілин (проїздів, тіней) між сусідніми дахами
        lab = cv2.cvtColor(zoom_bgr, cv2.COLOR_BGR2LAB)
        l_chan = lab[:, :, 0]
        bh_size = max(5, int(round(4.5 * scale)) | 1)
        bh_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bh_size, bh_size))
        blackhat = cv2.morphologyEx(l_chan, cv2.MORPH_BLACKHAT, bh_kernel)

        cut_mask = zoom_mask.copy()
        dark_seams = (blackhat >= 28) & (l_chan < 118)
        cut_mask[dark_seams] = 0

        # Прибираємо поодинокі мікрозалишки після прорізання темних щілин
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cut_mask = cv2.morphologyEx(cut_mask, cv2.MORPH_OPEN, k_open)

        # 2. Обробка кожної зв'язної області окремо: рівні будівлі не чіпаємо, злиплі — ріжемо Watershed
        num_comps, comp_labels, comp_stats, _ = cv2.connectedComponentsWithStats(cut_mask, connectivity=8)
        separated_contours = []
        separated_mask = np.zeros_like(zoom_mask)

        min_comp_pixels = max(25.0, 30.0 * scale * scale)
        blur_k = max(3, int(round(1.6 * scale)) | 1)
        peak_dil_k = np.ones((3, 3), np.uint8)

        for comp_id in range(1, num_comps):
            comp_area_zoom = float(comp_stats[comp_id, cv2.CC_STAT_AREA])
            if comp_area_zoom < min_comp_pixels:
                continue

            comp_mask = (comp_labels == comp_id).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue

            main_cnt = max(cnts, key=cv2.contourArea)
            geom = FeaturesLib.extract_geometric_features(main_cnt)
            orig_area = geom["area"] / (scale * scale)

            # Якщо форма вже компактна та прямокутна — це окрема будівля, розділення не потрібне
            is_already_clean = (
                orig_area <= 3200.0
                and geom["solidity"] >= 0.74
                and geom["rectangularity"] >= 0.56
            )

            if is_already_clean:
                separated_contours.append(main_cnt)
                cv2.drawContours(separated_mask, [main_cnt], -1, 255, thickness=cv2.FILLED)
                continue

            # 3. Карта відстаней + h-максимуми: не розриває довгі прямі дахи, але розділяє вузькі перешийки
            dist = cv2.distanceTransform(comp_mask, cv2.DIST_L2, 5)
            dist_smooth = cv2.GaussianBlur(dist, (blur_k, blur_k), 0)
            max_dist = float(dist_smooth.max())

            if max_dist <= 2.2 * scale:
                separated_contours.append(main_cnt)
                cv2.drawContours(separated_mask, [main_cnt], -1, 255, thickness=cv2.FILLED)
                continue

            # Адаптивна висота h для придушення незначних нерівностей країв
            h_val = float(np.clip(0.28 * max_dist, 2.3 * scale, 4.4 * scale))
            peaks = h_maxima(dist_smooth, h=h_val)
            peaks_u8 = cv2.dilate((peaks > 0).astype(np.uint8) * 255, peak_dil_k, iterations=1)

            num_markers, markers = cv2.connectedComponents(peaks_u8)

            # Якщо знайдено лише один домінуючий центр — об'єкт не ділимо
            if num_markers <= 2:
                separated_contours.append(main_cnt)
                cv2.drawContours(separated_mask, [main_cnt], -1, 255, thickness=cv2.FILLED)
                continue

            # Запускаємо алгоритм Watershed із лінією вододілу для чіткого розмежування басейнів
            ws_labels = watershed(
                -dist_smooth,
                markers=markers,
                mask=(comp_mask == 255),
                watershed_line=True
            )

            for ws_id in range(1, int(ws_labels.max()) + 1):
                part_mask = (ws_labels == ws_id).astype(np.uint8) * 255
                if cv2.countNonZero(part_mask) < min_comp_pixels:
                    continue

                part_cnts, _ = cv2.findContours(part_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not part_cnts:
                    continue

                best_part = max(part_cnts, key=cv2.contourArea)
                separated_contours.append(best_part)
                cv2.drawContours(separated_mask, [best_part], -1, 255, thickness=cv2.FILLED)

        return separated_contours, separated_mask

    @staticmethod
    def detect_harris_corners(
        zoom_bgr: np.ndarray,
        sub_mask: np.ndarray,
        threshold_ratio: float = 0.015,
        min_dist: int = 6
    ) -> list[tuple[int, int]]:
        """Виявляє особливі точки кутів Харріса на межах і ребрах об'єкта у збільшеній зоні"""
        gray = cv2.cvtColor(zoom_bgr, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (3, 3), 0)

        # Обчислення відгуку детектора кутів Харріса
        harris = cv2.cornerHarris(np.float32(gray_blur), blockSize=3, ksize=3, k=0.04)

        # Обмежуємо пошук кутів безпосередньо областю контуру з невеликим допуском по краю
        k_dil = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        search_area = cv2.dilate(sub_mask, k_dil, iterations=1) == 255

        masked_harris = np.zeros_like(harris)
        masked_harris[search_area] = harris[search_area]

        max_resp = float(np.max(masked_harris))
        if max_resp <= 1e-5:
            return []

        thresh = max(max_resp * threshold_ratio, 1e-4)

        # Придушення немаксимумів (NMS) для отримання чітких локальних піків кутів
        nms_kernel = np.ones((5, 5), np.uint8)
        local_max = (masked_harris == cv2.dilate(masked_harris, nms_kernel)) & (masked_harris > thresh)
        ys, xs = np.where(local_max)
        if len(xs) == 0:
            return []

        # Сортуємо кути за силою відгуку та прибираємо занадто близькі дублікати
        strengths = masked_harris[ys, xs]
        order = np.argsort(strengths)[::-1]

        corners = []
        min_dist_sq = min_dist * min_dist
        for idx in order:
            cx, cy = int(xs[idx]), int(ys[idx])
            if all((cx - px) ** 2 + (cy - py) ** 2 >= min_dist_sq for px, py in corners):
                corners.append((cx, cy))

        return corners

    @staticmethod
    def extract_geometric_features(contour: np.ndarray) -> dict:
        """Обчислення комплексу геометричних ознак для окремого контуру"""
        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))

        # Мінімальний повернутий прямокутник для коректного аналізу під довільним кутом
        rect = cv2.minAreaRect(contour)
        (center_x, center_y), (w, h), _ = rect
        rect_area = w * h

        aspect_ratio = (max(w, h) / min(w, h)) if (w > 0 and h > 0) else 0.0
        rectangularity = (area / rect_area) if rect_area > 0 else 0.0

        # Коефіцієнт опуклості за опуклою оболонкою
        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull))
        solidity = (area / hull_area) if hull_area > 0 else 0.0

        # Коефіцієнт округлості (компактності)
        circularity = (4.0 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0

        # Апроксимація багатокутником для оцінки кількості вершин
        approx = cv2.approxPolyDP(contour, 0.03 * perimeter, True)
        vertices = len(approx)

        moments = cv2.moments(contour)
        if moments["m00"] != 0:
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])
        else:
            cx, cy = int(center_x), int(center_y)

        return {
            "area": area,
            "perimeter": perimeter,
            "aspect_ratio": aspect_ratio,
            "rectangularity": rectangularity,
            "solidity": solidity,
            "circularity": circularity,
            "vertices": vertices,
            "centroid": (cx, cy),
            "min_area_rect": rect
        }