import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import DURACION_MIN, FPS_POSE, MOVIMIENTOS, REFERENCIAS_DIR
from .errores import ReferenciaFaltante
from .pose import EstimadorPose, validar_cuerpo_completo
from .video import muestrear_video, validar_video


def ruta_referencia(movimiento):
    return REFERENCIAS_DIR / f"{movimiento}.npz"


def estado_referencias():
    return {movimiento: ruta_referencia(movimiento).is_file() for movimiento in MOVIMIENTOS}


def guardar_referencia(video, movimiento, duracion_min=DURACION_MIN):
    if movimiento not in MOVIMIENTOS:
        raise ValueError(f"Movimiento desconocido: {movimiento}")
    video = Path(video)
    validar_video(video, duracion_min=duracion_min)
    frames, _ = muestrear_video(video, FPS_POSE)
    with EstimadorPose() as estimador:
        puntos = estimador.estimar(frames)
    validar_cuerpo_completo(puntos)

    REFERENCIAS_DIR.mkdir(parents=True, exist_ok=True)
    destino_video = REFERENCIAS_DIR / f"{movimiento}{video.suffix.lower()}"
    if video.resolve() != destino_video.resolve():
        shutil.copy2(video, destino_video)
    np.savez_compressed(
        ruta_referencia(movimiento),
        puntos=puntos,
        video=np.asarray(destino_video.name),
        creado=np.asarray(datetime.now(timezone.utc).isoformat()),
        fps=np.asarray(FPS_POSE),
    )
    return {"movimiento": movimiento, "fotogramas": len(puntos), "video": str(destino_video)}


def cargar_referencia(movimiento):
    ruta = ruta_referencia(movimiento)
    if not ruta.is_file():
        raise ReferenciaFaltante(
            f"No existe una referencia para {movimiento.replace('_', ' ')}. "
            "Graba o carga primero el video del profesor en la sección Referencias."
        )
    with np.load(ruta, allow_pickle=False) as datos:
        puntos = datos["puntos"]
        nombre_video = str(datos["video"].item())
    video = REFERENCIAS_DIR / nombre_video
    if not video.is_file():
        raise ReferenciaFaltante(
            f"Falta el video de referencia {nombre_video}. Vuelve a registrar la referencia."
        )
    return {"puntos": puntos, "video": video}
