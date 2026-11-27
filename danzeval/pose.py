import cv2
import numpy as np

from .config import (
    PROPORCION_CUERPO_VISIBLE,
    UMBRAL_VISIBILIDAD,
)
from .errores import CuerpoIncompleto, DanzaEvalError

CONEXIONES = (
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (15, 17), (15, 19), (15, 21), (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 29),
    (29, 31), (24, 26), (26, 28), (28, 30), (30, 32),
)
PUNTOS_ESENCIALES = (0, 27, 28, 31, 32)


class EstimadorPose:
    def __init__(self):
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise DanzaEvalError(
                "Falta MediaPipe. Instala las dependencias con pip install -r requirements.txt."
            ) from exc
        if not hasattr(mp, "solutions"):
            raise DanzaEvalError("La versión de MediaPipe instalada no incluye mp.solutions.")
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def estimar(self, frames):
        """Produce la matriz [T, 33, 4] con coordenadas normalizadas."""
        resultado = np.zeros((len(frames), 33, 4), dtype=np.float32)
        for i, frame in enumerate(frames):
            deteccion = self._pose.process(frame)
            if deteccion.pose_landmarks:
                for j, punto in enumerate(deteccion.pose_landmarks.landmark):
                    resultado[i, j] = (punto.x, punto.y, punto.z, punto.visibility)
        return resultado

    def close(self):
        self._pose.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def validar_cuerpo_completo(puntos):
    """Exige nariz, tobillos y pies visibles en la mayoría de los frames."""
    esenciales = puntos[:, PUNTOS_ESENCIALES, :]
    visibilidad = np.min(esenciales[..., 3], axis=1) >= UMBRAL_VISIBILIDAD
    coordenadas = esenciales[..., :2]
    dentro = np.all((coordenadas >= 0.0) & (coordenadas <= 1.0), axis=(1, 2))
    completos = visibilidad & dentro
    proporcion = float(np.mean(completos)) if len(completos) else 0.0
    if proporcion < PROPORCION_CUERPO_VISIBLE:
        raise CuerpoIncompleto(
            "Solo se detecta el cuerpo completo en "
            f"{proporcion:.0%} de los fotogramas. Aléjate de la cámara, verifica que "
            "se vean la cabeza y los pies, y vuelve a grabar con una sola persona."
        )
    return proporcion


def dibujar_esqueleto(frame_rgb, puntos, color=(36, 160, 85)):
    """Dibuja una pose sobre una copia del fotograma RGB."""
    salida = frame_rgb.copy()
    alto, ancho = salida.shape[:2]
    xy = puntos[:, :2] * np.array([ancho, alto])
    for a, b in CONEXIONES:
        if min(puntos[[a, b], 3]) < UMBRAL_VISIBILIDAD:
            continue
        pa = tuple(np.round(xy[a]).astype(int))
        pb = tuple(np.round(xy[b]).astype(int))
        cv2.line(salida, pa, pb, color, 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(xy):
        if puntos[i, 3] >= UMBRAL_VISIBILIDAD:
            cv2.circle(salida, (int(round(x)), int(round(y))), 3, (230, 70, 70), -1)
    return salida
