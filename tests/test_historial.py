import danzeval.historial as historial


def resultado_ejemplo():
    return {
        "estudiante": "Estudiante 01",
        "movimiento": "giro",
        "confianza": .82,
        "similitud_global": 76.5,
        "similitud_partes": {"brazos": 68.0, "piernas": 81.2, "tronco": 85.4},
        "partes_a_corregir": ["brazos"],
        "alertas": [],
        "video_comparacion": "salidas/evaluacion_0012.mp4",
    }


def test_guardar_leer_y_exportar(tmp_path, monkeypatch):
    monkeypatch.setattr(historial, "HISTORIAL_PATH", tmp_path / "evaluaciones.csv")
    registro = historial.guardar_evaluacion(
        resultado_ejemplo(), "repetir", "Extiende los brazos", ["brazos"]
    )
    registros = historial.leer_historial()
    assert len(registros) == 1
    assert registros[0]["id"] == registro["id"]
    assert registros[0]["estudiante"] == "Estudiante 01"
    assert registros[0]["decision"] == "repetir"
    reporte = historial.exportar_reporte_csv(registros)
    assert reporte.startswith(b"\xef\xbb\xbf")
    assert "Estudiante 01".encode() in reporte
