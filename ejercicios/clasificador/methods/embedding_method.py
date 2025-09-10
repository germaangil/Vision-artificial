#!/usr/bin/env python

from .base_method import ComparisonMethod as BaseMethod
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2 as cv
import numpy as np
import os

class ComparisonMethod(BaseMethod):
    def __init__(self, model_paths):
        # Configura el embedder
        options = vision.ImageEmbedderOptions(
            base_options=python.BaseOptions(model_asset_path='methods/embedder.tflite'),
            l2_normalize=True,
            quantize=False
        )
        self.embedder = vision.ImageEmbedder.create_from_options(options)

        self.models = []
        self.names = []

        for path in model_paths:
            label = os.path.splitext(os.path.basename(path))[0]

            if path.endswith('.npy'):
                descriptor = np.load(path)
            elif path.lower().endswith(('.png', '.jpg', '.jpeg')):
                img = cv.imread(path)
                if img is None:
                    print(f"No se pudo leer imagen: {path}")
                    continue
                descriptor = self.extract_descriptor(img)
            else:
                print(f"Formato no compatible: {path}")
                continue

            if isinstance(descriptor, np.ndarray) and descriptor.ndim == 1:
                self.models.append(descriptor)
                self.names.append(label)

    def extract_descriptor(self, frame):
        image_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        mpimage = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        return self.embedder.embed(mpimage).embeddings[0].embedding

    def compare(self, frame):
        descriptor = self.extract_descriptor(frame)
        if descriptor is None or not self.models:
            return "No model", [], 0.0

        similarities = [float(descriptor @ model) for model in self.models]
        best_idx = int(np.argmax(similarities))
        best_label = self.names[best_idx]
        confidence = similarities[best_idx]

        return best_label, similarities, confidence

