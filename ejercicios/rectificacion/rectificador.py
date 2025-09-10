#!/usr/bin/env python

import cv2 as cv
import numpy as np
import sys
import os
from collections import deque
from umucv.util import putText

# === Cargar puntos de referencia desde archivo ===
def load_points(file):
    img_pts = []
    real_pts = []
    with open(file, 'r') as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            xi, yi, xr, yr = map(float, line.strip().split())
            img_pts.append([xi, yi])
            real_pts.append([xr, yr])
    return np.array(img_pts, dtype=np.float32), np.array(real_pts, dtype=np.float32)

# === Comprobar argumento ===
if len(sys.argv) != 2:
    print("Uso: ./rectificador.py images/nombre.png")
    sys.exit(1)

ruta_imagen = sys.argv[1]

if not os.path.exists(ruta_imagen):
    print(f"Imagen no encontrada: {ruta_imagen}")
    sys.exit(1)

# === Generar ruta del archivo de etiquetas automáticamente ===
nombre_base = os.path.splitext(os.path.basename(ruta_imagen))[0]
ruta_etiqueta = f"labels/{nombre_base}.txt"

if not os.path.exists(ruta_etiqueta):
    print(f"Archivo de etiquetas no encontrado: {ruta_etiqueta}")
    sys.exit(1)

# === Cargar imagen ===
img = cv.imread(ruta_imagen)
if img is None:
    raise FileNotFoundError(f"No se pudo cargar la imagen: {ruta_imagen}")

points = deque(maxlen=2)

# === Cargar puntos y calcular homografía ===
img_pts, real_pts = load_points(ruta_etiqueta)
H, _ = cv.findHomography(img_pts, real_pts)

# === Dibujar marco de referencia sobre la imagen ===
ref_image = img.copy()
for i in range(4):
    p1 = tuple(map(int, img_pts[i]))
    p2 = tuple(map(int, img_pts[(i + 1) % 4]))
    cv.line(ref_image, p1, p2, (0, 255, 0), 1)

# === Callback de clic de ratón ===
def click(event, x, y, flags, param):
    if event == cv.EVENT_LBUTTONDOWN:
        points.append((x, y))

cv.namedWindow("Original")
cv.setMouseCallback("Original", click)

# === Bucle principal ===
while True:
    frame = ref_image.copy()

    for p in points:
        cv.circle(frame, p, 4, (0, 0, 255), -1)

    if len(points) == 2:
        cv.line(frame, points[0], points[1], (0, 0, 255), 2)
        c = np.mean(points, axis=0).astype(int)

        # Transformar a coordenadas reales
        pts = np.array([[points[0], points[1]]], dtype=np.float32)
        pts_real = cv.perspectiveTransform(pts, H)[0]
        dist = np.linalg.norm(pts_real[0] - pts_real[1])

        putText(frame, f"{dist:.2f} m", c)

    cv.imshow("Original", frame)
    if cv.waitKey(10) == 27:
        break

cv.destroyAllWindows()

