import numpy as np

from .config import TOLERANCIA_ANGULO, UMBRAL_PARTE, UMBRAL_VISIBILIDAD
from .errores import ComparacionInvalida

ARTICULACIONES = {
    "codo_izquierdo": (11, 13, 15),
    "codo_derecho": (12, 14, 16),
    "hombro_izquierdo": (23, 11, 13),
    "hombro_derecho": (24, 12, 14),
    "cadera_izquierda": (11, 23, 25),
    "cadera_derecha": (12, 24, 26),
    "rodilla_izquierda": (23, 25, 27),
    "rodilla_derecha": (24, 26, 28),
}
PARTES = {
    "brazos": ("codo_izquierdo", "codo_derecho", "hombro_izquierdo", "hombro_derecho"),
    "piernas": (
        "cadera_izquierda",
        "cadera_derecha",
        "rodilla_izquierda",
        "rodilla_derecha",
    ),
    "tronco": ("inclinacion_tronco",),
}


def _angulo_xyz(a, b, c):
    ab = a[..., :2] - b[..., :2]
    cb = c[..., :2] - b[..., :2]
    numerador = np.sum(ab * cb, axis=-1)
    denominador = np.linalg.norm(ab, axis=-1) * np.linalg.norm(cb, axis=-1)
    coseno = np.divide(
        numerador,
        denominador,
        out=np.full_like(numerador, np.nan, dtype=np.float64),
        where=denominador > 1e-8,
    )
    return np.degrees(np.arccos(np.clip(coseno, -1.0, 1.0)))


def calcular_angulos(puntos):
    """Calcula ángulos 2D por frame; marca como NaN los puntos poco visibles."""
    puntos = np.asarray(puntos, dtype=np.float64)
    if puntos.ndim != 3 or puntos.shape[1:] != (33, 4):
        raise ComparacionInvalida("La pose debe tener forma [T, 33, 4].")
    angulos = {}
    for nombre, (ia, ib, ic) in ARTICULACIONES.items():
        valores = _angulo_xyz(puntos[:, ia], puntos[:, ib], puntos[:, ic])
        visibles = np.min(puntos[:, [ia, ib, ic], 3], axis=1) >= UMBRAL_VISIBILIDAD
        angulos[nombre] = np.where(visibles, valores, np.nan)

    hombros = puntos[:, [11, 12], :2].mean(axis=1)
    caderas = puntos[:, [23, 24], :2].mean(axis=1)
    vertical = caderas + np.array([0.0, -1.0])
    inclinacion = _angulo_xyz(hombros, caderas, vertical)
    visibles = np.min(puntos[:, [11, 12, 23, 24], 3], axis=1) >= UMBRAL_VISIBILIDAD
    angulos["inclinacion_tronco"] = np.where(visibles, inclinacion, np.nan)
    return angulos


def _serie_normalizada(valores, longitud):
    valores = np.asarray(valores, dtype=np.float64)
    validos = np.flatnonzero(np.isfinite(valores))
    if len(validos) < 2:
        return None
    origen = validos / max(len(valores) - 1, 1)
    destino = np.linspace(0.0, 1.0, longitud)
    return np.interp(destino, origen, valores[validos])


def comparar_poses(puntos_estudiante, puntos_referencia):
    """Alinea ambas ejecuciones por tiempo normalizado y compara sus ángulos."""
    estudiante = calcular_angulos(puntos_estudiante)
    referencia = calcular_angulos(puntos_referencia)
    longitud = max(len(puntos_estudiante), len(puntos_referencia), 2)
    similitud_articulaciones = {}

    for nombre in estudiante:
        serie_estudiante = _serie_normalizada(estudiante[nombre], longitud)
        serie_referencia = _serie_normalizada(referencia[nombre], longitud)
        if serie_estudiante is None or serie_referencia is None:
            continue
        diferencia = np.abs(serie_estudiante - serie_referencia)
        similitud = 100.0 * np.clip(1.0 - diferencia / TOLERANCIA_ANGULO, 0.0, 1.0)
        similitud_articulaciones[nombre] = float(np.mean(similitud))

    similitud_partes = {}
    for parte, articulaciones in PARTES.items():
        valores = [similitud_articulaciones[a] for a in articulaciones if a in similitud_articulaciones]
        if not valores:
            raise ComparacionInvalida(
                f"No hay suficientes puntos visibles para comparar {parte}."
            )
        similitud_partes[parte] = float(np.mean(valores))

    global_ = float(np.mean(list(similitud_partes.values())))
    return {
        "similitud_global": round(global_, 1),
        "similitud_partes": {k: round(v, 1) for k, v in similitud_partes.items()},
        "partes_a_corregir": [
            parte for parte, valor in similitud_partes.items() if valor < UMBRAL_PARTE
        ],
        "detalle_articulaciones": {
            k: round(v, 1) for k, v in similitud_articulaciones.items()
        },
    }
