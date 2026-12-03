import urllib.request
from pathlib import Path
import cv2
import numpy as np


class FaceAuth:
    """Клас біометричної автентифікації обличчя на базі OpenCV 5.1 (YuNet + SFace)"""

    YUNET_URL = (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx"
    )
    SFACE_URL = (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_recognition_sface/face_recognition_sface_2021dec.onnx"
    )
    THRESHOLD = 0.363

    def __init__(self, disabled: bool = False, models_dir: Path = Path("./models")) -> None:
        """Ініціалізація детектора FaceDetectorYN та розпізнавача FaceRecognizerSF"""
        self.disabled = disabled
        self.detector = None
        self.recognizer = None

        if disabled:
            return

        # Блок підготовки директорії та автоматичного завантаження ONNX-моделей
        models_dir.mkdir(parents=True, exist_ok=True)
        yunet_path = models_dir / "face_detection_yunet_2023mar.onnx"
        sface_path = models_dir / "face_recognition_sface_2021dec.onnx"

        try:
            for url, path in ((self.YUNET_URL, yunet_path), (self.SFACE_URL, sface_path)):
                if not path.exists():
                    print(f"[FaceAuth] Завантаження {path.name}...")
                    urllib.request.urlretrieve(url, path)

            # Блок створення об'єктів моделей через буфер у пам'яті (безпечно для будь-яких шляхів)
            self.detector = cv2.FaceDetectorYN.create(
                framework="onnx",
                bufferModel=yunet_path.read_bytes(),
                bufferConfig=b"",
                input_size=(640, 480),
                score_threshold=0.6,
                nms_threshold=0.3,
                top_k=5000,
            )
            self.recognizer = cv2.FaceRecognizerSF.create(
                framework="onnx",
                bufferModel=sface_path.read_bytes(),
                bufferConfig=b"",
            )
            print("[FaceAuth] Моделі YuNet + SFace готові до роботи.")
        except TypeError:
            # Резервне створення через шлях до файлу, якщо збірка OpenCV очікує позиційні шляхи
            try:
                self.detector = cv2.FaceDetectorYN.create(
                    str(yunet_path), "", (640, 480), 0.6, 0.3, 5000
                )
                self.recognizer = cv2.FaceRecognizerSF.create(str(sface_path), "")
                print("[FaceAuth] Моделі YuNet + SFace готові до роботи.")
            except Exception as exc:
                print(f"[FaceAuth] Не вдалося ініціалізувати моделі ({exc}). Біометрію вимкнено.")
                self.disabled = True
        except Exception as exc:
            print(f"[FaceAuth] Не вдалося завантажити моделі ({exc}). Біометрію вимкнено.")
            self.disabled = True

    def extract_embedding(self, bgr_frame: np.ndarray) -> list[float] | None:
        """Метод одноразового вилучення 128-вимірного вектору обличчя з кадру"""
        if self.disabled or self.detector is None or self.recognizer is None:
            return None

        # Блок детекції облич із динамічним оновленням розміру входу
        h, w = bgr_frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(bgr_frame)
        if faces is None or len(faces) == 0:
            return None

        # Блок вибору найбільшого обличчя, вирівнювання та вилучення дескриптора
        best_face = max(faces, key=lambda f: float(f[2] * f[3]))
        aligned_face = self.recognizer.alignCrop(bgr_frame, best_face)
        features = self.recognizer.feature(aligned_face).copy().reshape(-1).astype(np.float32)

        norm = float(np.linalg.norm(features))
        if norm < 1e-8:
            return None
        return (features / norm).tolist()  # Повертаємо одиничний вектор для передачі у JSON

    def compare_embeddings(self, vec_a: list[float], vec_b: list[float]) -> float:
        """Порівняння двох векторів облич за косинусною метрикою SFace"""
        arr_a = np.asarray(vec_a, dtype=np.float32).reshape(1, -1)
        arr_b = np.asarray(vec_b, dtype=np.float32).reshape(1, -1)

        if self.recognizer is not None:
            return float(
                self.recognizer.match(arr_a, arr_b, cv2.FaceRecognizerSF_FR_COSINE)
            )
        return self.cosine_similarity(vec_a, vec_b)

    @staticmethod
    def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
        """Пряме обчислення косинусної подібності засобами NumPy"""
        a = np.asarray(vec_a, dtype=np.float32).reshape(-1)
        b = np.asarray(vec_b, dtype=np.float32).reshape(-1)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom < 1e-8:
            return 0.0
        return float(np.dot(a, b) / denom)