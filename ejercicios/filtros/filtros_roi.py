#!/usr/bin/env python

import cv2 as cv
import numpy as np
from umucv.stream import autoStream
from umucv.util import ROI, putText

cv.namedWindow("input")
region = ROI("input")

modo = 0  # tipo de filtro
color_mode = True  # True = color, False = monocromo

# Trackbars
cv.createTrackbar("nivel", "input", 5, 20, lambda v: None)
cv.createTrackbar("sigma", "input", 10, 50, lambda v: None)  # sigma*10
cv.createTrackbar("low",   "input", 50, 255, lambda v: None)
cv.createTrackbar("high",  "input", 150, 255, lambda v: None)

# Propiedad de cascada de la gaussiana

def comprobar_cascada(roi):
    sigma1 = 3
    sigma2 = 4
    sigma_total = (sigma1**2 + sigma2**2)**0.5

    directa = cv.GaussianBlur(roi, (0, 0), sigma_total)
    paso1 = cv.GaussianBlur(roi, (0, 0), sigma1)
    cascada = cv.GaussianBlur(paso1, (0, 0), sigma2)
    diff = cv.absdiff(directa, cascada)

    cv.imshow("Gauss directa", directa)
    cv.imshow("Gauss cascada", cascada)
    cv.imshow("Diferencia", diff)

# Aplicación para manejar los filtros

def aplicar_filtro(imagen, modo):
    ksize = max(1, 2 * cv.getTrackbarPos("nivel", "input") + 1)
    sigma = cv.getTrackbarPos("sigma", "input") / 10
    low = cv.getTrackbarPos("low", "input")
    high = cv.getTrackbarPos("high", "input")

    if not color_mode:
        imagen = cv.cvtColor(imagen, cv.COLOR_BGR2GRAY)
        imagen = cv.cvtColor(imagen, cv.COLOR_GRAY2BGR)

    if modo == 0:
        return imagen
    elif modo == 1:
        return cv.blur(imagen, (ksize, ksize))
    elif modo == 2:
        return cv.GaussianBlur(imagen, (ksize, ksize), sigma)
    elif modo == 3:
        gray = cv.cvtColor(imagen, cv.COLOR_BGR2GRAY)
        blur = cv.GaussianBlur(gray, (ksize, ksize), sigma)
        edges = cv.Canny(blur, low, high)
        return cv.cvtColor(edges, cv.COLOR_GRAY2BGR)
    elif modo == 4:
        return cv.erode(imagen, np.ones((ksize, ksize), np.uint8))
    elif modo == 5:
        return cv.dilate(imagen, np.ones((ksize, ksize), np.uint8))
    elif modo == 6:
        return cv.bilateralFilter(imagen, d=ksize, sigmaColor=75, sigmaSpace=75)
    elif modo == 7:
        # Box filter usando imagen integral
        h, w = imagen.shape[:2]
        k = ksize // 2
        # Convertir a float para evitar saturación
        imagen_float = imagen.astype(np.float32)
            
        # Imagen integral (OpenCV agrega una fila/columna extra)
        integral = cv.integral(imagen_float)

        # Crear salida vacía
        resultado = np.zeros_like(imagen_float)

        # Aplicar filtro por canales (por si la imagen es color)
        for c in range(imagen.shape[2]):
            for y in range(h):
                for x in range(w):
                    x1 = max(0, x - k)
                    y1 = max(0, y - k)
                    x2 = min(w, x + k + 1)
                    y2 = min(h, y + k + 1)

                    area = (y2 - y1) * (x2 - x1)
                    sum_ = (integral[y2, x2, c] - integral[y1, x2, c]
                            - integral[y2, x1, c] + integral[y1, x1, c])
                    resultado[y, x, c] = sum_ / area

        return np.clip(resultado, 0, 255).astype(np.uint8)

    elif modo == 8:
        # Modo especial: comprobación de propiedad de cascada
        sigma1 = 3
        sigma2 = 4
        sigma_total = (sigma1**2 + sigma2**2)**0.5
        directa = cv.GaussianBlur(imagen, (0, 0), sigma_total)
        paso1 = cv.GaussianBlur(imagen, (0, 0), sigma1)
        cascada = cv.GaussianBlur(paso1, (0, 0), sigma2)
        diff = cv.absdiff(directa, cascada)
        cv.imshow("Gauss directa", directa)
        cv.imshow("Gauss cascada", cascada)
        cv.imshow("Diferencia", diff)
        return cascada
    elif modo == 9:
        # Comprobación de separabilidad del filtro gaussiano
        sigma = 2
        ksize = 2 * int(3*sigma) + 1

        # Filtro gaussiano completo (2D)
        directa = cv.GaussianBlur(imagen, (ksize, ksize), sigma)

        # Filtro separable: primero horizontal, luego vertical
        kernel1D = cv.getGaussianKernel(ksize, sigma)
        separable = cv.sepFilter2D(imagen, -1, kernel1D, kernel1D)

        # Diferencia absoluta
        diff = cv.absdiff(directa, separable)

        cv.imshow("Gauss directa 2D", directa)
        cv.imshow("Gauss separable", separable)
        cv.imshow("Diferencia", diff)

        return separable
    else:
        return imagen

help_lines = [
    "0 : Imagen original (sin filtro)",
    "1 : Media (blur)",
    "2 : Gaussiano",
    "3 : Canny (bordes)",
    "4 : Minimo (erode)",
    "5 : Maximo (dilate)",
    "6 : Bilateral",
    "7 : Box filter con la imagen integral",
    "8 : Efecto de cascada del Gaussiano",
    "9 : Efecto de separabilidad del Gaussiano",
    "c : Cambiar color/monocromo"
]

def mostrar_ayuda():
    help_img = np.ones((300, 500, 3), dtype=np.uint8) * 255
    for i, line in enumerate(help_lines):
        cv.putText(help_img, line, (10, 30 + 25 * i), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv.LINE_AA)
    cv.imshow("Help", help_img)

for key, frame in autoStream():
    if region.roi:
        x1, y1, x2, y2 = region.roi
        roi = frame[y1:y2+1, x1:x2+1].copy()
        roi_filtrado = aplicar_filtro(roi, modo)
        frame[y1:y2+1, x1:x2+1] = roi_filtrado
        cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
        putText(frame, f"{x2-x1+1}x{y2-y1+1}", orig=(x1, y1-8))

    putText(frame, f"Filtro: {modo} {'Color' if color_mode else 'Mono'} - Pulsa 'h' para ayuda")
    cv.imshow("input", frame)

	
    if key == ord('h'):
        mostrar_ayuda()
    elif key == ord('c'):
        color_mode = not color_mode
    elif key in map(ord, '0123456789'):
        modo = int(chr(key))

        
