#!/usr/bin/env python

from abc import ABC, abstractmethod

class ComparisonMethod(ABC):
    @abstractmethod
    def __init__(self, model_paths):
        """
        Inicializa el método con las rutas de los modelos.
        """
        pass

    @abstractmethod
    def compare(self, image):
        """
        Compara la imagen de entrada con los modelos.
        Debe devolver:
            - El nombre del modelo más similar.
            - Una lista de distancias/similitudes.
            - Una medida de confianza (opcional).
        """
        pass
