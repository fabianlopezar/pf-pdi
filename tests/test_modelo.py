import numpy as np
import torch

from danzeval.config import MOVIMIENTOS
from danzeval.modelo import CNNMovimiento, cargar_modelo, clasificar_fotogramas, guardar_checkpoint


def test_checkpoint_e_inferencia(tmp_path):
    torch.set_num_threads(1)
    ruta = tmp_path / "modelo.pth"
    guardar_checkpoint(CNNMovimiento(), ruta, [.4, .4, .4], [.2, .2, .2])
    modelo, media, desviacion, dispositivo = cargar_modelo(ruta)
    frames = np.random.default_rng(42).integers(
        0, 255, size=(2, 160, 160, 3), dtype=np.uint8
    )
    por_frame, promedio = clasificar_fotogramas(
        modelo, media, desviacion, dispositivo, frames, batch_size=1
    )
    assert por_frame.shape == (2, len(MOVIMIENTOS))
    assert promedio.shape == (len(MOVIMIENTOS),)
    assert np.allclose(por_frame.sum(axis=1), 1.0, atol=1e-5)
    assert np.isclose(promedio.sum(), 1.0, atol=1e-5)
