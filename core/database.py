import faiss
import pickle
import numpy as np

class VectorDB:
    def __init__(self, path):
        self.path = path
        self.index = faiss.IndexFlatL2(512)  # L2 расстояние для ArcFace эмбеддингов
        self.metadata = []  # Сопоставление индекса с (person_id, image_path)

    def add(self, embedding, person_id, metadata={}):
        """Добавление нового вектора в базу."""
        self.index.add(np.array([embedding]))
        self.metadata.append({'person_id': person_id, **metadata})
        self._save()

    def search(self, query_embedding, threshold=0.5, k=1):
        """Поиск k ближайших соседей. Возвращает 'Unknown' если расстояние > порога."""
        distances, indices = self.index.search(np.array([query_embedding]), k)
        if distances[0][0] > threshold:
            return "Unknown", distances[0][0]
        return self.metadata[indices[0][0]]['person_id'], distances[0][0]

    def _save(self):
        """Сохранение индекса и метаданных."""
        faiss.write_index(self.index, f"{self.path}/index.faiss")
        with open(f"{self.path}/metadata.pkl", 'wb') as f:
            pickle.dump(self.metadata, f)