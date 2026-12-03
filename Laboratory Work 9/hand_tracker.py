import time
import urllib.request
from pathlib import Path
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
import numpy as np

from cube_render import CubeRenderer


class HandTracker:
    """Клас трекінгу кисті через MediaPipe Tasks API (HandLandmarker) та визначення щипка"""

    MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    )
    PINCH_ON = 0.36
    PINCH_OFF = 0.54

    def __init__(
        self,
        detection_conf: float = 0.65,
        presence_conf: float = 0.60,
        tracking_conf: float = 0.60,
        models_dir: Path = Path("./models")
    ) -> None:
        """Ініціалізація HandLandmarker у режимі потокового відео (RunningMode.VIDEO)"""
        self.is_pinched = False
        self._start_ts = time.monotonic()
        self._last_ts_ms = -1

        # Блок підготовки та завантаження пакету моделі hand_landmarker.task
        models_dir.mkdir(parents=True, exist_ok=True)
        model_path = models_dir / "hand_landmarker.task"
        if not model_path.exists():
            print(f"[HandTracker] Завантаження {model_path.name}...")
            urllib.request.urlretrieve(self.MODEL_URL, model_path)

        # Блок конфігурації MediaPipe Tasks через буфер у пам'яті
        base_options = mp_tasks.BaseOptions(
            model_asset_buffer=model_path.read_bytes()
        )
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=detection_conf,
            min_hand_presence_confidence=presence_conf,
            min_tracking_confidence=tracking_conf,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def process_frame(self, bgr_frame: np.ndarray) -> dict:
        """Метод обробки відеокадру та обчислення координат щипка й орієнтації долоні"""
        h, w = bgr_frame.shape[:2]

        # Блок конвертації BGR -> SRGB та формування строго зростаючої часової мітки
        rgb_frame = np.ascontiguousarray(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        now_ms = int((time.monotonic() - self._start_ts) * 1000)
        timestamp_ms = max(self._last_ts_ms + 1, now_ms)
        self._last_ts_ms = timestamp_ms

        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        if not result.hand_landmarks:
            return {
                "detected": False,
                "pinch_px": (w / 2.0, h / 2.0),
                "pinch_ratio": 1.0,
                "is_pinched": self.is_pinched,
                "rot_mat": None,
            }

        lm = result.hand_landmarks[0]

        # 1. Вилучення ключових 2D-координат (зап'ястя, основа середнього, великий та вказівний пальці)
        wrist = np.array([lm[0].x, lm[0].y], dtype=np.float32)
        mid_mcp = np.array([lm[9].x, lm[9].y], dtype=np.float32)
        thumb_tip = np.array([lm[4].x, lm[4].y], dtype=np.float32)
        index_tip = np.array([lm[8].x, lm[8].y], dtype=np.float32)

        # 2. Нормалізація відстані між пальцями на масштаб долоні
        palm_size = max(1e-4, float(np.linalg.norm(mid_mcp - wrist)))
        pinch_dist = float(np.linalg.norm(thumb_tip - index_tip))
        pinch_ratio = pinch_dist / palm_size

        pinch_mid = 0.5 * (thumb_tip + index_tip)
        pinch_px = (float(pinch_mid[0] * w), float(pinch_mid[1] * h))

        # 3. Тригер Шмітта (гістерезис) для усунення деренчання стану щипка
        if not self.is_pinched and pinch_ratio < self.PINCH_ON:
            self.is_pinched = True
        elif self.is_pinched and pinch_ratio > self.PINCH_OFF:
            self.is_pinched = False

        # 4. Обчислення 3D-матриці повороту за метричними світовими координатами кисті
        world_lm = result.hand_world_landmarks[0] if result.hand_world_landmarks else lm
        rot_mat = CubeRenderer.palm_rotation(world_lm)

        return {
            "detected": True,
            "pinch_px": pinch_px,
            "pinch_ratio": pinch_ratio,
            "is_pinched": self.is_pinched,
            "rot_mat": rot_mat,
        }

    def reset_pinch(self) -> None:
        """Скидання прапорця щипка при втраті кисті у кадрі"""
        self.is_pinched = False

    def close(self) -> None:
        """Звільнення ресурсів HandLandmarker"""
        self._landmarker.close()