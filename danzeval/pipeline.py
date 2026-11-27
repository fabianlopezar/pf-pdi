from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from .comparacion import comparar_poses
from .config import (
    ETIQUETAS,
    FPS_CNN,
    FPS_POSE,
    MODELO_PATH,
    MOVIMIENTOS,
    RAIZ,
    SALIDAS_DIR,
    UMBRAL_CONFIANZA,
)
from .modelo import cargar_modelo, clasificar_fotogramas
from .pose import EstimadorPose, dibujar_esqueleto, validar_cuerpo_completo
from .referencias import cargar_referencia
from .video import muestrear_video, validar_video


def _notificar(callback, porcentaje, mensaje):
    if callback:
        callback(porcentaje, mensaje)


def _redimensionar_altura(frame, altura=480):
    escala = altura / frame.shape[0]
    return cv2.resize(frame, (round(frame.shape[1] * escala), altura))


def crear_video_comparacion(frames_estudiante, puntos_estudiante, video_referencia, puntos_referencia, destino):
    frames_referencia, _ = muestrear_video(video_referencia, FPS_POSE)
    cantidad = max(len(frames_estudiante), len(frames_referencia), 2)
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    try:
        for i in range(cantidad):
            ie = round(i * (len(frames_estudiante) - 1) / (cantidad - 1))
            ir = round(i * (len(frames_referencia) - 1) / (cantidad - 1))
            estudiante = dibujar_esqueleto(frames_estudiante[ie], puntos_estudiante[ie])
            referencia = dibujar_esqueleto(frames_referencia[ir], puntos_referencia[ir])
            estudiante = _redimensionar_altura(estudiante)
            referencia = _redimensionar_altura(referencia)
            cv2.putText(estudiante, "Estudiante", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(referencia, "Profesor", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            lado_a_lado = np.concatenate([estudiante, referencia], axis=1)
            if writer is None:
                alto, ancho = lado_a_lado.shape[:2]
                writer = cv2.VideoWriter(
                    str(destino), cv2.VideoWriter_fourcc(*"mp4v"), FPS_POSE, (ancho, alto)
                )
                if not writer.isOpened():
                    raise RuntimeError("No se pudo crear el video de comparación.")
            writer.write(cv2.cvtColor(lado_a_lado, cv2.COLOR_RGB2BGR))
    finally:
        if writer is not None:
            writer.release()
    return destino


def analizar_video(video, estudiante, modelo_path=MODELO_PATH, movimiento_manual=None, progreso=None):
    """Ejecuta el pipeline local y devuelve el contrato JSON usado por la interfaz."""
    if not str(estudiante).strip():
        raise ValueError("Debes indicar el nombre del estudiante.")
    if movimiento_manual is not None and movimiento_manual not in MOVIMIENTOS:
        raise ValueError("El movimiento manual no es válido.")

    _notificar(progreso, 5, "Validando formato y duración")
    metadatos = validar_video(video)
    _notificar(progreso, 15, "Extrayendo fotogramas para pose y CNN")
    frames_cnn, _ = muestrear_video(video, FPS_CNN, para_cnn=True)
    frames_pose, _ = muestrear_video(video, FPS_POSE)

    _notificar(progreso, 30, "Estimando los 33 puntos corporales con MediaPipe")
    with EstimadorPose() as estimador:
        puntos = estimador.estimar(frames_pose)
    validar_cuerpo_completo(puntos)

    _notificar(progreso, 55, "Reconociendo el movimiento con la CNN")
    modelo, media, desviacion, dispositivo = cargar_modelo(modelo_path)
    _, promedio = clasificar_fotogramas(modelo, media, desviacion, dispositivo, frames_cnn)
    indice = int(np.argmax(promedio))
    reconocido = MOVIMIENTOS[indice]
    movimiento = movimiento_manual or reconocido
    confianza = float(promedio[indice])

    _notificar(progreso, 70, "Cargando la referencia y comparando ángulos")
    referencia = cargar_referencia(movimiento)
    comparacion = comparar_poses(puntos, referencia["puntos"])

    _notificar(progreso, 88, "Generando el video lado a lado con esqueletos")
    SALIDAS_DIR.mkdir(parents=True, exist_ok=True)
    destino = SALIDAS_DIR / f"evaluacion_{uuid4().hex[:12]}.mp4"
    crear_video_comparacion(frames_pose, puntos, referencia["video"], referencia["puntos"], destino)
    try:
        ruta_video = destino.relative_to(RAIZ).as_posix()
    except ValueError:
        ruta_video = str(destino)

    alertas = []
    if confianza < UMBRAL_CONFIANZA:
        alertas.append(
            f"Confianza baja ({confianza:.1%}). Se recomienda revisión manual del profesor."
        )
    if movimiento_manual and movimiento_manual != reconocido:
        alertas.append(
            f"Movimiento seleccionado manualmente; la CNN sugirió {ETIQUETAS[reconocido]}."
        )

    _notificar(progreso, 100, "Análisis completado")
    return {
        "estudiante": str(estudiante).strip(),
        "movimiento": movimiento,
        "confianza": round(confianza, 4),
        **comparacion,
        "alertas": alertas,
        "video_comparacion": ruta_video,
        "probabilidades": {
            nombre: round(float(valor), 4) for nombre, valor in zip(MOVIMIENTOS, promedio)
        },
        "duracion_video": round(metadatos["duracion"], 2),
        "revision_manual": movimiento_manual is not None,
        "fecha_analisis": datetime.now(timezone.utc).isoformat(),
    }
