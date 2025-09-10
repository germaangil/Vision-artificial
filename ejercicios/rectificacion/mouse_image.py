#!/usr/bin/env python

import cv2 as cv
import sys
import os

# Verificar argumento
if len(sys.argv) != 2:
    print("Uso: ./mouse_image.py ruta/a/imagen")
    sys.exit(1)

ruta_imagen = sys.argv[1]

# Verificar que la imagen existe
if not os.path.exists(ruta_imagen):
    print(f"No se encontró la imagen: {ruta_imagen}")
    sys.exit(1)

# Cargar la imagen
img = cv.imread(ruta_imagen)
if img is None:
    raise FileNotFoundError(f"No se pudo cargar la imagen: {ruta_imagen}")

# Manejador de eventos del ratón
def manejador(event, x, y, flags, param):
    if event == cv.EVENT_LBUTTONDOWN:
        print(f"({x}, {y})")

cv.namedWindow("imagen")
cv.setMouseCallback("imagen", manejador)

# Bucle principal
while True:
    cv.imshow("imagen", img)
    if cv.waitKey(10) == 27:  # ESC
        break

cv.destroyAllWindows()

