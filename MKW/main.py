import argparse
from pathlib import Path
import cv2
import joblib
import numpy as np
import customtkinter as ctk
from skimage.segmentation import slic
from features import FeaturesLib
from dataset_form import DatasetForm


class Identificator:
    def __init__(self, img_name: str, root: ctk.CTk, n_segments: int = 1200, compactness: float = 15.0):
        """Ініціалізація модуля сегментації, локального зуму та геометричного підрахунку ДЗЗ"""
        self.DATASET_DIR = Path('./dataset')
        self.SOURCES_DIR = Path('./sources')
        self.MODELS_DIR = Path('./models')
        self.DEBUG_DIR = Path('./debug_out')

        self.DATASET_DIR.mkdir(parents=True, exist_ok=True)
        self.SOURCES_DIR.mkdir(parents=True, exist_ok=True)
        self.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self.DEBUG_DIR.mkdir(parents=True, exist_ok=True)

        self.img_path = self.SOURCES_DIR / img_name
        self.image = cv2.imread(str(self.img_path))
        if self.image is None:
            raise FileNotFoundError(f"Файл {self.img_path} не знайдено!")

        self.root = root
        self.n_segments = n_segments
        self.compactness = compactness

        self.model_path = self.MODELS_DIR / 'rf_classifier.joblib'
        self.model = None
        self.classes = ['buildings', 'forest', 'grass', 'road']

        # Палітра кольорів (BGR) для візуалізації кожного класу
        self.class_colors = {
            'buildings': (0, 0, 255),    # Червоний
            'forest': (0, 128, 0),       # Темно-зелений
            'grass': (144, 238, 144),    # Світло-зелений
            'road': (203, 192, 255)      # Рожевий
        }

        # Геометричні пороги та мінімальна кількість кутів Харріса після розділення злиплих контурів
        self.geometry_rules = {
            'buildings': {
                'min_area': 120.0,
                'max_area': 18000.0,
                'min_solidity': 0.54,
                'min_rectangularity': 0.42,
                'max_aspect_ratio': 8.5,
                'min_harris_corners': 3,
                'min_vertices': 4
            },
            'forest': {
                'min_area': 500.0,
                'max_area': 500000.0,
                'min_solidity': 0.30,
                'min_rectangularity': 0.20,
                'max_aspect_ratio': 12.0,
                'min_harris_corners': 0,
                'min_vertices': 3
            },
            'grass': {
                'min_area': 300.0,
                'max_area': 500000.0,
                'min_solidity': 0.30,
                'min_rectangularity': 0.20,
                'max_aspect_ratio': 12.0,
                'min_harris_corners': 0,
                'min_vertices': 3
            },
            'road': {
                'min_area': 300.0,
                'max_area': 300000.0,
                'min_solidity': 0.15,
                'min_rectangularity': 0.10,
                'max_aspect_ratio': 45.0,
                'min_harris_corners': 0,
                'min_vertices': 3
            }
        }

    def _segmentation(self, preprocessed_img: np.ndarray) -> np.ndarray:
        """Суперпіксельна сегментація методом SLIC із прив'язкою до меж об'єктів"""
        rgb_img = cv2.cvtColor(preprocessed_img, cv2.COLOR_BGR2RGB)
        segments = slic(
            rgb_img,
            n_segments=self.n_segments,
            compactness=self.compactness,
            start_label=1,
            channel_axis=-1
        )
        return segments

    def _training(self, interactive: bool = False) -> None:
        """Навчання моделі через вікно розмітки або на наявному датасеті у ./dataset/"""
        dataset_form = DatasetForm(img_path=str(self.img_path), root=self.root)
        if interactive:
            print("[ІНФО] Запуск вікна ручної розмітки та навчання...")
            self.model = dataset_form.process()
        else:
            print("[ІНФО] Перенавчання моделі на наявних зрізах у ./dataset/...")
            self.model = dataset_form.train_model()

    def _load_model(self) -> None:
        """Завантаження збереженої моделі Random Forest із диску"""
        if not self.model_path.exists():
            raise FileNotFoundError(
                "Збережену модель не знайдено! Спочатку запустіть скрипт із прапорцем --train"
            )
        saved_data = joblib.load(self.model_path)
        self.model = saved_data['model']
        self.classes = saved_data['classes']
        print(f"[УСПІХ] Завантажено модель для класів: {self.classes}")

    def _predict_features(self, preprocessed_img: np.ndarray, global_mask: np.ndarray, segments: np.ndarray):
        """Вилучає ознаки та одноразово обчислює ймовірності класів для всіх суперпікселів"""
        if self.model is None:
            self._load_model()

        unique_labels = np.unique(segments)
        features_batch = []
        valid_labels = []
        otsu_ratios = []

        for label in unique_labels:
            seg_mask = (segments == label).astype(np.uint8) * 255
            x, y, w, h = cv2.boundingRect(seg_mask)

            patch = preprocessed_img[y:y + h, x:x + w]
            local_seg_mask = seg_mask[y:y + h, x:x + w]
            otsu_patch = global_mask[y:y + h, x:x + w]

            seg_area = cv2.countNonZero(local_seg_mask)
            otsu_inside = cv2.countNonZero(cv2.bitwise_and(otsu_patch, otsu_patch, mask=local_seg_mask))
            otsu_ratio = otsu_inside / max(seg_area, 1)

            feats = FeaturesLib.extract_features(patch, local_seg_mask, otsu_patch)
            features_batch.append(feats)
            valid_labels.append(label)
            otsu_ratios.append(otsu_ratio)

        probas = self.model.predict_proba(np.array(features_batch))
        return valid_labels, probas, otsu_ratios

    def _build_binary_mask(self, target_class: str, valid_labels, probas, otsu_ratios, segments) -> np.ndarray:
        """Формує бінарну маску класифікації: цільовий клас — білий (255), решта — чорне (0)"""
        binary_mask = np.zeros(segments.shape[:2], dtype=np.uint8)
        if target_class not in self.classes:
            return binary_mask

        class_idx = self.classes.index(target_class)

        for label, probs, otsu_ratio in zip(valid_labels, probas, otsu_ratios):
            pred_idx = int(np.argmax(probs))
            is_target = (pred_idx == class_idx)

            if target_class == 'buildings':
                is_target = is_target and (probs[class_idx] >= 0.72) and (otsu_ratio >= 0.15)
            else:
                is_target = is_target and (probs[class_idx] >= 0.50)

            if is_target:
                binary_mask[segments == label] = 255

        return binary_mask

    def _analyze_buildings_zoom_harris(
        self,
        binary_mask: np.ndarray,
        preprocessed_img: np.ndarray,
        use_contrast_refine: bool = True,
        use_watershed: bool = True
    ) -> tuple[list[dict], list[np.ndarray], np.ndarray, np.ndarray, dict, list[np.ndarray]]:
        """Зумить кожну зону бінарної маски, очищає фон, розділяє злиплі будівлі, шукає кути Харріса та геометрію"""
        rules = self.geometry_rules['buildings']
        h_img, w_img = self.image.shape[:2]

        zones, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        cleaned_global_mask = np.zeros_like(binary_mask)
        final_global_mask = np.zeros_like(binary_mask)
        detected_objects = []
        rejected_contours = []
        zoom_samples = []

        stats = {
            'raw_zones': len(zones),
            'sub_contours': 0,
            'passed': 0,
            'too_small': 0,
            'too_large': 0,
            'bad_shape': 0,
            'few_corners': 0
        }

        for zone_cnt in zones:
            if cv2.contourArea(zone_cnt) < 80.0:
                continue

            x, y, w, h = cv2.boundingRect(zone_cnt)
            pad = 8
            x1, y1 = max(0, x - pad), max(0, y - pad)
            x2, y2 = min(w_img, x + w + pad), min(h_img, y + h + pad)

            roi_bgr = preprocessed_img[y1:y2, x1:x2]
            roi_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
            shifted_zone = zone_cnt - np.array([[[x1, y1]]])
            cv2.drawContours(roi_mask, [shifted_zone], -1, 255, thickness=cv2.FILLED)

            # Адаптивний зум 2x..3x для детального розділення злиплих об'єктів та пошуку кутів Харріса
            scale = 2.0 if max(w, h) > 160 else 3.0
            zoom_w = max(16, int(round((x2 - x1) * scale)))
            zoom_h = max(16, int(round((y2 - y1) * scale)))

            zoom_bgr = cv2.resize(roi_bgr, (zoom_w, zoom_h), interpolation=cv2.INTER_CUBIC)
            zoom_mask = cv2.resize(roi_mask, (zoom_w, zoom_h), interpolation=cv2.INTER_NEAREST)

            # Крок 1: очистка від рослинності та глибоких тіней
            if use_contrast_refine:
                work_zoom_mask = FeaturesLib.refine_zone_mask(zoom_bgr, zoom_mask)
            else:
                k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                work_zoom_mask = cv2.morphologyEx(zoom_mask, cv2.MORPH_OPEN, k_open)

            if cv2.countNonZero(work_zoom_mask) == 0:
                continue

            # Крок 2: розділення злиплих будівель через Black-Hat та Watershed із h-максимумами
            if use_watershed:
                sub_contours, sep_zoom_mask = FeaturesLib.split_merged_mask(zoom_bgr, work_zoom_mask, scale)
            else:
                sep_zoom_mask = work_zoom_mask
                sub_contours, _ = cv2.findContours(work_zoom_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # Зберігаємо проміжну маску з видимими розрізами у масштабі оригінального знімка
            cleaned_roi = cv2.resize(sep_zoom_mask, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
            cleaned_global_mask[y1:y2, x1:x2] = cv2.bitwise_or(
                cleaned_global_mask[y1:y2, x1:x2], cleaned_roi
            )

            zone_vis = zoom_bgr.copy()
            zone_has_valid = False

            for sub_cnt in sub_contours:
                stats['sub_contours'] += 1

                # Повертаємо координати підконтуру до оригінального зображення
                global_cnt = np.round(sub_cnt.astype(np.float32) / scale).astype(np.int32)
                global_cnt = global_cnt + np.array([[[x1, y1]]], dtype=np.int32)

                geom = FeaturesLib.extract_geometric_features(global_cnt)

                if geom['area'] < rules['min_area']:
                    stats['too_small'] += 1
                    rejected_contours.append(global_cnt)
                    continue
                if geom['area'] > rules['max_area']:
                    stats['too_large'] += 1
                    rejected_contours.append(global_cnt)
                    continue

                is_valid_shape = (
                    geom['solidity'] >= rules['min_solidity']
                    and geom['rectangularity'] >= rules['min_rectangularity']
                    and geom['aspect_ratio'] <= rules['max_aspect_ratio']
                    and geom['vertices'] >= rules['min_vertices']
                )
                if not is_valid_shape:
                    stats['bad_shape'] += 1
                    rejected_contours.append(global_cnt)
                    continue

                # Виявлення особливих точок кутів Харріса в межах конкретного розділеного контуру
                sub_mask = np.zeros_like(sep_zoom_mask)
                cv2.drawContours(sub_mask, [sub_cnt], -1, 255, thickness=cv2.FILLED)
                zoom_corners = FeaturesLib.detect_harris_corners(
                    zoom_bgr,
                    sub_mask,
                    threshold_ratio=0.015,
                    min_dist=max(5, int(round(3.0 * scale)))
                )

                if len(zoom_corners) < rules['min_harris_corners']:
                    stats['few_corners'] += 1
                    rejected_contours.append(global_cnt)
                    continue

                global_corners = [
                    (int(round(cx / scale)) + x1, int(round(cy / scale)) + y1)
                    for cx, cy in zoom_corners
                ]

                stats['passed'] += 1
                zone_has_valid = True

                geom['contour'] = global_cnt
                geom['harris_corners'] = global_corners
                geom['harris_count'] = len(global_corners)
                detected_objects.append(geom)

                cv2.drawContours(final_global_mask, [global_cnt], -1, 255, thickness=cv2.FILLED)

                # Візуалізація розділеного контуру та кутів Харріса у збільшеному вікні
                cv2.drawContours(zone_vis, [sub_cnt], -1, (0, 255, 255), 2)
                for cx, cy in zoom_corners:
                    cv2.circle(zone_vis, (cx, cy), 3, (0, 255, 0), -1)

            if zone_has_valid and len(zoom_samples) < 24:
                zoom_samples.append(zone_vis)

        detected_objects.sort(key=lambda item: (item['centroid'][1] // 60, item['centroid'][0]))
        return detected_objects, rejected_contours, cleaned_global_mask, final_global_mask, stats, zoom_samples

    def _analyze_standard_class(self, target_class: str, binary_mask: np.ndarray):
        """Стандартна геометрична фільтрація та підрахунок для природних класів і доріг"""
        rules = self.geometry_rules[target_class]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detected, rejected = [], []
        final_mask = np.zeros_like(cleaned)

        stats = {
            'raw_zones': len(contours),
            'sub_contours': len(contours),
            'passed': 0,
            'too_small': 0,
            'too_large': 0,
            'bad_shape': 0,
            'few_corners': 0
        }

        for cnt in contours:
            geom = FeaturesLib.extract_geometric_features(cnt)
            if geom['area'] < rules['min_area']:
                stats['too_small'] += 1
                rejected.append(cnt)
                continue
            if geom['area'] > rules['max_area']:
                stats['too_large'] += 1
                rejected.append(cnt)
                continue
            if (
                geom['solidity'] < rules['min_solidity']
                or geom['rectangularity'] < rules['min_rectangularity']
                or geom['aspect_ratio'] > rules['max_aspect_ratio']
            ):
                stats['bad_shape'] += 1
                rejected.append(cnt)
                continue

            stats['passed'] += 1
            geom['contour'] = cnt
            geom['harris_corners'] = []
            geom['harris_count'] = 0
            detected.append(geom)
            cv2.drawContours(final_mask, [cnt], -1, 255, thickness=cv2.FILLED)

        return detected, rejected, cleaned, final_mask, stats, []

    @staticmethod
    def _build_zoom_gallery(samples: list[np.ndarray], thumb_size: int = 140, cols: int = 6) -> np.ndarray | None:
        """Формує галерею збільшених фрагментів із розділеними контурами та кутами Харріса"""
        if not samples:
            return None

        rows = (len(samples) + cols - 1) // cols
        canvas = np.zeros((rows * thumb_size, cols * thumb_size, 3), dtype=np.uint8)

        for idx, tile in enumerate(samples):
            r_idx, c_idx = divmod(idx, cols)
            thumb = cv2.resize(tile, (thumb_size, thumb_size), interpolation=cv2.INTER_AREA)
            canvas[
                r_idx * thumb_size:(r_idx + 1) * thumb_size,
                c_idx * thumb_size:(c_idx + 1) * thumb_size
            ] = thumb

        return canvas

    @staticmethod
    def _build_three_stage_mask_view(raw_mask: np.ndarray, cleaned_mask: np.ndarray, final_mask: np.ndarray) -> np.ndarray:
        """Складає три етапи бінарної маски вертикально для наочного контролю розділення"""
        panels = []
        titles = [
            "1) Raw RF Mask",
            "2) After Clean + Watershed Split",
            "3) Final Geometry + Harris"
        ]
        for mask, title in zip((raw_mask, cleaned_mask, final_mask), titles):
            small = cv2.resize(mask, (0, 0), fx=0.45, fy=0.45, interpolation=cv2.INTER_NEAREST)
            bgr = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
            cv2.rectangle(bgr, (6, 6), (340, 30), (40, 40, 40), -1)
            cv2.putText(bgr, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
            panels.append(bgr)
        return np.vstack(panels)

    def _render_result(
        self,
        target_class: str,
        final_mask: np.ndarray,
        detected_objects: list[dict],
        rejected_contours: list[np.ndarray],
        show_harris: bool = True,
        show_rejected: bool = False,
        use_contrast_refine: bool = True,
        use_watershed: bool = True
    ) -> np.ndarray:
        """Візуалізує знайдені об'єкти, повернуті рамки, кути Харріса та підсумковий лічильник"""
        color = self.class_colors.get(target_class, (255, 255, 255))

        result_img = self.image.copy()
        overlay = result_img.copy()
        overlay[final_mask == 255] = color
        result_img = cv2.addWeighted(result_img, 0.55, overlay, 0.45, 0)

        if show_rejected and rejected_contours:
            cv2.drawContours(result_img, rejected_contours, -1, (180, 180, 180), 1)

        for idx, obj in enumerate(detected_objects, start=1):
            cv2.drawContours(result_img, [obj['contour']], -1, (0, 255, 255), 2)

            if target_class == 'buildings':
                box = np.int32(cv2.boxPoints(obj['min_area_rect']))
                cv2.drawContours(result_img, [box], 0, (255, 255, 0), 1)

                if show_harris:
                    for hx, hy in obj['harris_corners']:
                        cv2.circle(result_img, (hx, hy), 2, (0, 255, 0), -1)

            cx, cy = obj['centroid']
            label_text = f"#{idx}"
            cv2.putText(result_img, label_text, (cx - 10, cy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(result_img, label_text, (cx - 10, cy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

        clean_tag = "ON" if use_contrast_refine else "OFF"
        split_tag = "ON" if use_watershed else "OFF"
        hud_text = f"Class: {target_class} | Count: {len(detected_objects)} | Clean: {clean_tag} | Split: {split_tag}"
        cv2.rectangle(result_img, (10, 10), (690, 48), (0, 0, 0), -1)
        cv2.putText(result_img, hud_text, (20, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)

        return result_img

    def _print_report(self, target_class: str, detected_objects: list[dict], stats: dict) -> None:
        """Виводить у консоль статистику відбору та геометричні параметри об'єктів"""
        print(f"\n=== ГЕОМЕТРИЧНИЙ ПІДРАХУНОК ({target_class}) ===")
        print(
            f"Зон із маски: {stats['raw_zones']} | Підконтурів після розділення: {stats['sub_contours']} | "
            f"Зараховано: {stats['passed']} | Відсіяно (малі: {stats['too_small']}, "
            f"великі: {stats['too_large']}, форма: {stats['bad_shape']}, мало кутів Харріса: {stats['few_corners']})"
        )
        for idx, obj in enumerate(detected_objects, start=1):
            print(
                f"  #{idx:02d} | Площа: {obj['area']:7.1f} | "
                f"Прямокутність: {obj['rectangularity']:.2f} | "
                f"Опуклість: {obj['solidity']:.2f} | "
                f"Співвідн.: {obj['aspect_ratio']:.2f} | "
                f"Вершин: {obj['vertices']:2d} | "
                f"Кутів Харріса: {obj['harris_count']}"
            )

    def process(self, mode: str = "identify") -> None:
        """Основний цикл виконання програми залежно від режиму запуску"""
        if mode == "annotate":
            self._training(interactive=True)
            return

        if mode == "train":
            self._training(interactive=False)
            return

        preprocessed = FeaturesLib.preprocess(self.image)
        global_mask = FeaturesLib.mask_creation(preprocessed)
        segments = self._segmentation(preprocessed)

        print("[ІНФО] Вилучення ознак та класифікація суперпікселів...")
        valid_labels, probas, otsu_ratios = self._predict_features(preprocessed, global_mask, segments)

        current_class = 'buildings'
        show_harris = True
        show_rejected = False
        use_contrast_refine = True
        use_watershed = True
        needs_recompute = True
        cache = {}

        print("\n=== ІНТЕРАКТИВНЕ КЕРУВАННЯ ===")
        print("b - Будівлі | f - Ліс | g - Трава | r - Дороги")
        print("w - Увімкнути / вимкнути розділення злиплих будівель (Black-Hat + Watershed)")
        print("c - Увімкнути / вимкнути контрастну очистку бінарної маски")
        print("h - Показати / приховати точки кутів Харріса")
        print("d - Показати / приховати відсіяні геометрією контури")
        print("ESC - Вихід")

        while True:
            if needs_recompute:
                binary_mask = self._build_binary_mask(
                    current_class, valid_labels, probas, otsu_ratios, segments
                )

                if current_class == 'buildings':
                    detected, rejected, cleaned_mask, final_mask, stats, samples = self._analyze_buildings_zoom_harris(
                        binary_mask,
                        preprocessed,
                        use_contrast_refine=use_contrast_refine,
                        use_watershed=use_watershed
                    )
                else:
                    detected, rejected, cleaned_mask, final_mask, stats, samples = self._analyze_standard_class(
                        current_class, binary_mask
                    )

                cache = {
                    'binary_mask': binary_mask,
                    'cleaned_mask': cleaned_mask,
                    'detected': detected,
                    'rejected': rejected,
                    'final_mask': final_mask,
                    'stats': stats,
                    'samples': samples
                }
                self._print_report(current_class, detected, stats)

                stages_view = self._build_three_stage_mask_view(binary_mask, cleaned_mask, final_mask)
                cv2.imwrite(str(self.DEBUG_DIR / f"stages_mask_{current_class}.png"), stages_view)
                cv2.imshow("1. Binary Mask Stages", stages_view)

                gallery = self._build_zoom_gallery(samples)
                if gallery is not None:
                    cv2.imwrite(str(self.DEBUG_DIR / "harris_zoom_gallery.png"), gallery)
                    cv2.imshow("3. Zoomed Harris Zones (Sample)", gallery)

                needs_recompute = False

            result_img = self._render_result(
                current_class,
                cache['final_mask'],
                cache['detected'],
                cache['rejected'],
                show_harris=show_harris,
                show_rejected=show_rejected,
                use_contrast_refine=use_contrast_refine,
                use_watershed=use_watershed
            )
            cv2.imwrite(str(self.DEBUG_DIR / f"final_counted_{current_class}.png"), result_img)
            cv2.imshow("2. Detected and Counted Objects", result_img)

            key = cv2.waitKey(0) & 0xFF
            if key == 27:
                break
            elif key == ord('b') and current_class != 'buildings':
                current_class = 'buildings'
                needs_recompute = True
            elif key == ord('f') and current_class != 'forest':
                current_class = 'forest'
                needs_recompute = True
            elif key == ord('g') and current_class != 'grass':
                current_class = 'grass'
                needs_recompute = True
            elif key == ord('r') and current_class != 'road':
                current_class = 'road'
                needs_recompute = True
            elif key == ord('w'):
                use_watershed = not use_watershed
                needs_recompute = True
            elif key == ord('c'):
                use_contrast_refine = not use_contrast_refine
                needs_recompute = True
            elif key == ord('h'):
                show_harris = not show_harris
            elif key == ord('d'):
                show_rejected = not show_rejected

        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Модуль підрахунку об'єктів ДЗЗ за геометричними ознаками")
    parser.add_argument("--img", type=str, default="google_maps.png")
    parser.add_argument("--annotate", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--segments", type=int, default=1600)
    parser.add_argument("--compactness", type=float, default=22.0)

    args = parser.parse_args()

    # Створюємо вікно CustomTkinter лише у режимі інтерактивної розмітки
    root = ctk.CTk() if args.annotate else None

    identificator = Identificator(
        img_name=args.img,
        root=root,
        n_segments=args.segments,
        compactness=args.compactness
    )

    if args.annotate:
        root.lift()
        root.attributes('-topmost', True)
        root.after_idle(root.attributes, '-topmost', False)
        identificator.process(mode="annotate")
    elif args.train:
        identificator.process(mode="train")
    else:
        identificator.process(mode="identify")