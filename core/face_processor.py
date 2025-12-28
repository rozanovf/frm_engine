import cv2
import numpy as np
from .detector import FaceDetector
from .recognizer import FaceRecognizer
from .database import VectorDB

class FaceProcessor:
    def __init__(self, config):
        self.detector = FaceDetector(config['detector_model_path'])
        self.recognizer = FaceRecognizer(config['recognizer_model_path'])
        self.db = VectorDB(config['db_path'])

    def process_image(self, image_path):
        """Основной пайплайн для одного изображения."""
        img = cv2.imread(image_path)
        detections = self.detector.detect(img)
        results = []
        for det in detections:
            aligned_face = self._align_face(img, det['landmarks'])
            embedding = self.recognizer.get_embedding(aligned_face)
            identity, distance = self.db.search(embedding, threshold=0.5)
            results.append({
                'bbox': det['bbox'], 'identity': identity,
                'confidence': 1 - distance, 'embedding': embedding
            })
        return results

    def _align_face(self, image, landmarks):
        """Выравнивание лица по 5 ключевым точкам (аффинное преобразование)."""
        # ... (реализация выравнивания)
        return aligned_face