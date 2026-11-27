from pathlib import Path

import cv2
import numpy as np

from .config import (
    DURACION_MAX,
    DURACION_MIN,
    FORMATOS_VIDEO,
    IMG_SIZE,
)
from .errores import VideoInvalido


def validar_video(ruta, duracion_min=DURACION_MIN, duracion_max=DURACION_MAX):
    """Valida extensión, lectura y duración; devuelve los metadatos del video."""
    ruta = Path(ruta)
    if ruta.suffix.lower() not in FORMATOS_VIDEO:
        raise VideoInvalido("Formato no admitido. Carga un archivo MP4 o MOV.")
    if not ruta.is_file():
        raise VideoInvalido("No se encontró el archivo de video.")

    cap = cv2.VideoCapture(str(ruta))
    if not cap.isOpened():
        raise VideoInvalido("No se pudo abrir el video. Intenta exportarlo nuevamente.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if fps <= 0 or total <= 0 or ancho <= 0 or alto <= 0:
        raise VideoInvalido("El video no contiene metadatos o fotogramas válidos.")
    duracion = total / fps
    if not duracion_min <= duracion <= duracion_max:
        raise VideoInvalido(
            f"El video dura {duracion:.1f} s. Debe durar entre "
            f"{duracion_min:.0f} y {duracion_max:.0f} segundos."
        )
    return {
        "fps": float(fps),
        "fotogramas": total,
        "duracion": float(duracion),
        "ancho": ancho,
        "alto": alto,
    }


def recorte_central(frame):
    """Recorte cuadrado equivalente al definido para la CNN del proyecto."""
    alto, ancho = frame.shape[:2]
    lado = min(int(alto * 0.8), ancho)
    y0 = int(alto * 0.15)
    x0 = max(0, (ancho - lado) // 2)
    return frame[y0 : y0 + lado, x0 : x0 + lado]


def muestrear_video(ruta, fps_objetivo, para_cnn=False):
    """Lee frames RGB a una frecuencia aproximada constante y sus tiempos."""
    cap = cv2.VideoCapture(str(ruta))
    if not cap.isOpened():
        raise VideoInvalido("No se pudo abrir el video para extraer fotogramas.")

    fps_original = cap.get(cv2.CAP_PROP_FPS) or 30.0
    intervalo = 1.0 / fps_objetivo
    siguiente = 0.0
    indice = 0
    frames, tiempos = [], []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            tiempo = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if tiempo <= 0 and indice > 0:
                tiempo = indice / fps_original
            if tiempo + 1e-3 >= siguiente:
                if para_cnn:
                    frame = recorte_central(frame)
                    frame = cv2.resize(
                        frame, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA
                    )
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                tiempos.append(float(tiempo))
                siguiente += intervalo
            indice += 1
    finally:
        cap.release()

    if not frames:
        raise VideoInvalido("No fue posible extraer fotogramas del video.")
    return frames, np.asarray(tiempos, dtype=np.float32)
