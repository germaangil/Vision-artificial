#!/usr/bin/env python3

import math
import sys

def altura_pelota(diametro_px, diametro_real_m=0.24, focal_px=641):
    """
    Calcula la altura de una pelota sobre el suelo a partir de su diámetro aparente en píxeles.
    """
    if diametro_px <= 0:
        raise ValueError("El diámetro en píxeles no puede ser cero.")
    
    altura_m = (diametro_real_m * focal_px) / diametro_px
    return altura_m

# Código para usar desde la terminal
if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Uso: ./altura_pelota.py <diametro_en_pixeles>")
        sys.exit(1)
    
    try:
        d_px = float(sys.argv[1])
        h = altura_pelota(d_px)
        print(f"Altura estimada: {h:.3f} m")
    except ValueError as e:
        print("Error:", e)
        sys.exit(1)

