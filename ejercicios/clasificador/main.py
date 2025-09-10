#!/usr/bin/env python

import os
import cv2 as cv
import argparse
import numpy as np
from importlib import import_module
from umucv.stream import autoStream
from umucv.util import putText
from datetime import datetime

def save_npy(model_dir, label, descriptor):
    """
    Guarda el descriptor como un archivo .npy con el nombre de la etiqueta.
    """
    filename = os.path.join(model_dir, f"{label}.npy")
    np.save(filename, descriptor)
    print(f"Descriptor '{label}' guardado en {filename}")

def save_image(model_dir, label, frame):
    """
    Guarda la imagen del frame con el nombre de la etiqueta y un timestamp para evitar colisiones.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(model_dir, f"{label}_{timestamp}.png")
    cv.imwrite(filename, frame)
    print(f"Imagen guardada en {filename}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', required=True, help="Carpeta con los modelos (imágenes o .npy)")
    parser.add_argument('--method', required=True, help="Ruta al módulo del método (ej: methods.procrustes_method)")
    args = parser.parse_args()

    os.makedirs(args.models, exist_ok=True)

    # Importamos el módulo del método dinámicamente
    method_module = import_module(args.method)

    # Cargamos los modelos existentes
    comparator = method_module.ComparisonMethod([
        os.path.join(args.models, f) 
        for f in os.listdir(args.models) 
        if f.endswith(('.npy', '.jpg', '.png'))
    ])

    print("Pulsa 'c' para capturar un nuevo modelo")
    print("Pulsa 'q' para salir")

    for key, frame in autoStream():
        label, distances, confidence = comparator.compare(frame)

        if label == "No hand":
            putText(frame, "No hand detected")
        elif not getattr(comparator, 'models', []):
            putText(frame, "No models loaded")
        else:
            putText(frame, f"Etiqueta: {label}", (10, 30))
            putText(frame, f"Confianza: {confidence*100:.1f}%", (10, 60))

        cv.imshow("Reconocimiento de gestos", frame)

        if key == ord('q'):
            break

        elif key == ord('c'):
            print("Introduce la etiqueta del nuevo modelo:")
            etiqueta = input("> ").strip()

            if hasattr(comparator, 'extract_descriptor'):
                descriptor = comparator.extract_descriptor(frame)

                if descriptor is None or not isinstance(descriptor, np.ndarray):
                    print("No se pudo extraer un descriptor válido. ¿Está el objeto bien visible?")
                    continue

                if descriptor.ndim not in [1, 2]:
                    print(f"Descriptor con forma inesperada: {descriptor.shape}")
                    continue

                # Guardar como .npy
                path = os.path.join(args.models, f"{etiqueta}.npy")
                np.save(path, descriptor)
                print(f"Descriptor '{etiqueta}' guardado en {path}")

                # Añadir a la memoria en tiempo real (sin reiniciar)
                if hasattr(comparator, 'models'):
                    comparator.models.append(descriptor)
                if hasattr(comparator, 'names'):
                    comparator.names.append(etiqueta)

            else:
                # Método basado en imágenes (si no hay extract_descriptor)
                save_image(args.models, etiqueta, frame)

if __name__ == "__main__":
    main()




