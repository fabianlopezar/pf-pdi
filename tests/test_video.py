import cv2
import numpy as np
import pytest

from danzeval.errores import VideoInvalido
from danzeval.video import muestrear_video, recorte_central, validar_video


def crear_video(ruta, segundos=5, fps=10):
    writer = cv2.VideoWriter(str(ruta), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    if not writer.isOpened():
        pytest.skip("El entorno no tiene codificador MP4")
    for i in range(segundos * fps):
        writer.write(np.full((48, 64, 3), i % 255, dtype=np.uint8))
    writer.release()


def test_validar_y_muestrear_video(tmp_path):
    ruta = tmp_path / "prueba.mp4"
    crear_video(ruta)
    metadatos = validar_video(ruta)
    assert metadatos["duracion"] == pytest.approx(5.0)
    frames, tiempos = muestrear_video(ruta, fps_objetivo=2, para_cnn=True)
    assert 8 <= len(frames) <= 11
    assert frames[0].shape == (160, 160, 3)
    assert frames[0].dtype == np.uint8
    assert np.all(np.diff(tiempos) > 0)


def test_recorte_central_admite_video_vertical():
    frame = np.zeros((160, 90, 3), dtype=np.uint8)
    recorte = recorte_central(frame)
    assert recorte.shape == (90, 90, 3)


def test_rechaza_duracion_y_formato(tmp_path):
    corto = tmp_path / "corto.mp4"
    crear_video(corto, segundos=1)
    with pytest.raises(VideoInvalido, match="entre 5 y 10"):
        validar_video(corto)
    assert validar_video(corto, duracion_min=1.0)["duracion"] == pytest.approx(1.0)
    with pytest.raises(VideoInvalido, match="MP4 o MOV"):
        validar_video(tmp_path / "video.avi")
