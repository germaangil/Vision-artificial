#!/usr/bin/env python

from .base_method import ComparisonMethod as BaseMethod
import cv2 as cv
import numpy as np
import os

class ComparisonMethod(BaseMethod):
    def __init__(self, model_paths):
        self.models = []  # Lista de descriptores
        self.names = []
        self.sift = cv.SIFT_create()
        self.matcher = cv.BFMatcher()

        for path in model_paths:
            label = os.path.splitext(os.path.basename(path))[0]

            descriptor = None

            if path.lower().endswith('.npy'):
                try:
                    descriptor = np.load(path)
                except Exception as e:
                    print(f"Error al cargar {path}: {e}")
                    continue
            elif path.lower().endswith(('.png', '.jpg', '.jpeg')):
                img = cv.imread(path, cv.IMREAD_GRAYSCALE)
                if img is None:
                    print(f"No se pudo leer imagen: {path}")
                    continue
                _, descriptor = self.sift.detectAndCompute(img, None)

            # Verifica y guarda si el descriptor es válido
            if isinstance(descriptor, np.ndarray) and descriptor.ndim == 2 and descriptor.shape[1] == 128:
                self.models.append(descriptor.astype(np.float32))
                self.names.append(label)
            else:
                print(f"Archivo inválido o sin descriptores útiles: {path}")

    def extract_descriptor(self, frame):
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        _, descriptors = self.sift.detectAndCompute(gray, None)
        if descriptors is not None:
            return descriptors.astype(np.float32)
        return None

    def compare(self, frame):
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        kp2, des2 = self.sift.detectAndCompute(gray, None)

        if des2 is None or not self.models:
            return "No model", [], 0.0

        des2 = des2.astype(np.float32)  # Asegura tipo compatible
        match_counts = []

        for des1 in self.models:
            if des1 is None or des2 is None:
                match_counts.append(0)
                continue

            if des1.ndim != 2 or des2.ndim != 2 or des1.shape[1] != des2.shape[1]:
                print(f"Dimensiones incompatibles: {des1.shape} vs {des2.shape}")
                match_counts.append(0)
                continue

            matches = self.matcher.knnMatch(des1, des2, k=2)

            # Lowe's ratio test
            good = []
            for pair in matches:
                if len(pair) == 2:
                    m, n = pair
                    if m.distance < 0.75 * n.distance:
                        good.append(m)
            match_counts.append(len(good))

        best_idx = int(np.argmax(match_counts))
        best_label = self.names[best_idx]
        best_matches = match_counts[best_idx]

        if best_matches < 5:
            return "No match", match_counts, 0.0

        # Confianza basada en diferencia entre mejor y segundo mejor
        sorted_counts = sorted(match_counts, reverse=True)
        second_best = sorted_counts[1] if len(sorted_counts) > 1 else 0
        confidence = (best_matches - second_best) / max(best_matches, 1)

        return best_label, match_counts, confidence










