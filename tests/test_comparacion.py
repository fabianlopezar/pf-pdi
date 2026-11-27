import numpy as np
import pytest

from danzeval.comparacion import calcular_angulos, comparar_poses
from danzeval.errores import ComparacionInvalida


def pose_sintetica(frames=20):
    puntos = np.zeros((frames, 33, 4), dtype=np.float32)
    puntos[..., 3] = 1.0
    coordenadas = {
        0: (.5, .1), 11: (.4, .3), 12: (.6, .3),
        13: (.35, .45), 14: (.65, .45), 15: (.35, .6), 16: (.65, .6),
        23: (.45, .55), 24: (.55, .55), 25: (.45, .75), 26: (.55, .75),
        27: (.45, .9), 28: (.55, .9), 29: (.43, .9), 30: (.57, .9),
        31: (.43, .95), 32: (.57, .95),
    }
    for indice, (x, y) in coordenadas.items():
        puntos[:, indice, :2] = (x, y)
    return puntos


def test_poses_identicas_tienen_similitud_100():
    resultado = comparar_poses(pose_sintetica(), pose_sintetica(35))
    assert resultado["similitud_global"] == 100.0
    assert set(resultado["similitud_partes"]) == {"brazos", "piernas", "tronco"}
    assert all(v == 100.0 for v in resultado["similitud_partes"].values())
    assert resultado["partes_a_corregir"] == []


def test_diferencia_de_brazos_genera_correccion():
    estudiante = pose_sintetica()
    estudiante[:, 15, :2] = (.15, .45)
    estudiante[:, 16, :2] = (.85, .45)
    resultado = comparar_poses(estudiante, pose_sintetica())
    assert resultado["similitud_partes"]["brazos"] < 75.0
    assert "brazos" in resultado["partes_a_corregir"]
    assert resultado["similitud_global"] < 100.0


def test_angulos_marcan_puntos_poco_visibles():
    puntos = pose_sintetica()
    puntos[0, 15, 3] = 0.1
    angulos = calcular_angulos(puntos)
    assert np.isnan(angulos["codo_izquierdo"][0])
    assert np.isfinite(angulos["codo_izquierdo"][1])


def test_forma_de_pose_invalida():
    with pytest.raises(ComparacionInvalida):
        calcular_angulos(np.zeros((10, 32, 4)))
