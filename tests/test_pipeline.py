from pathlib import Path

import numpy as np

import danzeval.pipeline as pipeline


def test_contrato_json_y_alerta_de_confianza(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "SALIDAS_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "RAIZ", tmp_path)
    monkeypatch.setattr(pipeline, "validar_video", lambda _: {"duracion": 5.0})

    def muestreo(_, __, para_cnn=False):
        forma = (160, 160, 3) if para_cnn else (32, 32, 3)
        return [np.zeros(forma, dtype=np.uint8) for _ in range(10)], np.arange(10) / 10

    monkeypatch.setattr(pipeline, "muestrear_video", muestreo)

    class PoseFalsa:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def estimar(self, frames):
            return np.ones((len(frames), 33, 4), dtype=np.float32)

    monkeypatch.setattr(pipeline, "EstimadorPose", PoseFalsa)
    monkeypatch.setattr(pipeline, "validar_cuerpo_completo", lambda _: 1.0)
    monkeypatch.setattr(pipeline, "cargar_modelo", lambda _: (None, None, None, None))
    monkeypatch.setattr(
        pipeline,
        "clasificar_fotogramas",
        lambda *args, **kwargs: (None, np.array([.5, .3, .2])),
    )
    monkeypatch.setattr(
        pipeline,
        "cargar_referencia",
        lambda _: {"puntos": np.ones((10, 33, 4)), "video": Path("referencia.mp4")},
    )
    monkeypatch.setattr(
        pipeline,
        "comparar_poses",
        lambda *_: {
            "similitud_global": 80.0,
            "similitud_partes": {"brazos": 70.0, "piernas": 85.0, "tronco": 85.0},
            "partes_a_corregir": ["brazos"],
            "detalle_articulaciones": {},
        },
    )

    def video_falso(*args):
        destino = Path(args[-1])
        destino.write_bytes(b"video")
        return destino

    monkeypatch.setattr(pipeline, "crear_video_comparacion", video_falso)
    etapas = []
    resultado = pipeline.analizar_video(
        "estudiante.mp4", "Estudiante 01", progreso=lambda valor, texto: etapas.append(valor)
    )
    assert resultado["movimiento"] == "giro"
    assert resultado["confianza"] == .5
    assert resultado["similitud_global"] == 80.0
    assert resultado["partes_a_corregir"] == ["brazos"]
    assert "Confianza baja" in resultado["alertas"][0]
    assert Path(resultado["video_comparacion"]).name.startswith("evaluacion_")
    assert etapas == [5, 15, 30, 55, 70, 88, 100]
