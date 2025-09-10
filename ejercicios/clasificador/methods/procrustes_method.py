#!/usr/bin/env python

from .base_method import ComparisonMethod as BaseMethod
import cv2 as cv
import numpy as np
import mediapipe as mp
from scipy.spatial import procrustes
import os

class ComparisonMethod(BaseMethod):
    def __init__(self, model_paths):
        self.models = []
        self.names = []

        self.hands = mp.solutions.hands.Hands(
            model_complexity=0,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        for path in model_paths:
            label = os.path.splitext(os.path.basename(path))[0]
            descriptor = None

            if path.endswith('.npy'):
                try:
                    arr = np.load(path, allow_pickle=True)
                    if isinstance(arr, np.ndarray) and arr.shape == (21, 2):
                        descriptor = arr
                except Exception as e:
                    print(f"Error al cargar {path}: {e}")

            elif path.lower().endswith(('.png', '.jpg', '.jpeg')):
                img = cv.imread(path)
                if img is None:
                    print(f"No se pudo leer imagen: {path}")
                    continue
                descriptor = self.get_landmarks(img)
                if descriptor is None:
                    print(f"No se pudo extraer landmarks de: {path}")
                    continue

            if descriptor is not None and descriptor.shape == (21, 2):
                self.models.append(descriptor)
                self.names.append(label)

    def get_landmarks(self, frame):
        image = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        results = self.hands.process(image)

        if results.multi_hand_landmarks:
            landmarks = results.multi_hand_landmarks[0].landmark
            points = np.array([[lm.x, lm.y] for lm in landmarks])
            return self.normalize(points)
        return None

    def normalize(self, points):
        centered = points - np.mean(points, axis=0)
        norm = np.linalg.norm(centered)
        return centered / norm if norm > 0 else centered

    def extract_descriptor(self, frame):
        return self.get_landmarks(frame)

    def compare(self, frame):
        query = self.get_landmarks(frame)

        if query is None or not self.models:
            return "No hand", [], 0.0

        if query.ndim != 2 or query.shape[1] != 2:
            return "Invalid input", [], 0.0

        distances = []
        for model in self.models:
            if model.ndim != 2 or model.shape[1] != 2:
                distances.append(np.inf)
                continue
            try:
                _, _, d = procrustes(model, query)
                distances.append(d)
            except Exception as e:
                print(f"Error en Procrustes con modelo '{model}': {e}")
                distances.append(np.inf)

        best_idx = int(np.argmin(distances))
        best_distance = distances[best_idx]

        # Escala de confianza más acotada: 0 (peor) a 1 (perfect match)
        confidence = 1.0 / (1.0 + best_distance) if np.isfinite(best_distance) else 0.0

        return self.names[best_idx], distances, confidence



