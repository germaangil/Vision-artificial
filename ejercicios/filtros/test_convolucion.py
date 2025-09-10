#!/usr/bin/env python

import cv2 as cv
import numpy as np
import time

def convolucion_manual(imagen, kernel):
    h, w = imagen.shape
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2

    # Padding con bordes replicados
    padded = cv.copyMakeBorder(imagen, pad_h, pad_h, pad_w, pad_w, cv.BORDER_REPLICATE)

    resultado = np.zeros_like(imagen, dtype=np.float32)

    # Convolución usando bucles anidados
    for y in range(h):
        for x in range(w):
            suma = 0.0
            for ky in range(kh):
                for kx in range(kw):
                    valor = padded[y + ky, x + kx]
                    peso = kernel[ky, kx]
                    suma += valor * peso
            resultado[y, x] = suma

    return np.clip(resultado, 0, 255).astype(np.uint8)


# Carga imagen en escala de grises
imagen = cv.imread('monty-python2.jpg', cv.IMREAD_GRAYSCALE)

# Kernel ejemplo: suavizado
kernel = np.array([
    [1, 2, 1],
    [2, 4, 2],
    [1, 2, 1]
], dtype=np.float32)
kernel /= kernel.sum()

# Tiempo de convolución manual
start = time.time()
resultado_manual = convolucion_manual(imagen, kernel)
print("Tiempo (manual):", time.time() - start)

# Tiempo con OpenCV
start = time.time()
resultado_cv = cv.filter2D(imagen, -1, kernel)
print("Tiempo (OpenCV):", time.time() - start)

# Comparar visualmente (opcional)
cv.imshow("Manual", resultado_manual)
cv.imshow("OpenCV", resultado_cv)
cv.waitKey(0)
cv.destroyAllWindows()
