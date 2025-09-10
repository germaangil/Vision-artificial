#!/usr/bin/env python

import cv2 as cv
import numpy as np
from collections import deque
from umucv.stream import autoStream
from umucv.util import putText
import math

# Matriz intrínseca conocida
K = np.array([
    [640,   0, 335],
    [  0, 642, 270],
    [  0,   0,   1]
])
Kinv = np.linalg.inv(K)

# Almacena los dos puntos marcados
points = deque(maxlen=2)

# Convierte un punto de imagen (p, q) en un vector 3D desde la cámara
def pixel_a_vector(p, q):
    pix = np.array([p, q, 1])
    vec = Kinv @ pix
    return vec / np.linalg.norm(vec)  # normalizamos para comparar ángulos

# Calcula el ángulo entre dos vectores 3D
def calcular_angulo(v1, v2):
    cos_alpha = np.clip(np.dot(v1, v2), -1.0, 1.0)
    return np.degrees(np.arccos(cos_alpha))

# Captura de clics
def fun(event, x, y, flags, param):
    if event == cv.EVENT_LBUTTONDOWN:
        points.append((x, y))

cv.namedWindow("webcam")
cv.setMouseCallback("webcam", fun)

for key, frame in autoStream():
    for p in points:
        cv.circle(frame, p, 4, (0, 0, 255), -1)

    if len(points) == 2:
        cv.line(frame, points[0], points[1], (0, 255, 0), 2)
        c = np.mean(points, axis=0).astype(int)

        v1 = pixel_a_vector(*points[0])
        v2 = pixel_a_vector(*points[1])
        ang = calcular_angulo(v1, v2)

        putText(frame, f'{ang:.2f} deg', (c[0] + 10, c[1]))

    cv.imshow("webcam", frame)


