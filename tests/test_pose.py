import numpy as np
import pytest

from danzeval.errores import CuerpoIncompleto
from danzeval.pose import validar_cuerpo_completo


def puntos_visibles(frames=10):
    puntos = np.zeros((frames, 33, 4), dtype=np.float32)
    puntos[..., 3] = 1.0
    puntos[..., :2] = .5
    return puntos


def test_cuerpo_completo():
    assert validar_cuerpo_completo(puntos_visibles()) == 1.0


def test_cuerpo_incompleto():
    puntos = puntos_visibles()
    puntos[:, [31, 32], 3] = 0.0
    with pytest.raises(CuerpoIncompleto, match="cuerpo completo"):
        validar_cuerpo_completo(puntos)
