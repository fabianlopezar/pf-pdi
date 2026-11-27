import pytest

from danzeval.config import MOVIMIENTOS
from scripts.preparar_manifest import construir_manifest


def crear_estructura(origen, personas):
    for persona in personas:
        for movimiento in MOVIMIENTOS:
            carpeta = origen / movimiento / persona
            carpeta.mkdir(parents=True)
            (carpeta / "video.mp4").touch()


def test_manifest_separa_personas_globalmente(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.preparar_manifest.RAIZ", tmp_path)
    origen = tmp_path / "datos" / "videos"
    crear_estructura(origen, [f"persona_{i:02d}" for i in range(5)])
    videos = construir_manifest(origen, semilla=42)
    assert len(videos) == 15
    conjuntos = {}
    for nombre in ("train", "val", "test"):
        filas = [v for v in videos if v["conjunto"] == nombre]
        conjuntos[nombre] = {v["persona"] for v in filas}
        assert {v["movimiento"] for v in filas} == set(MOVIMIENTOS)
    assert conjuntos["train"].isdisjoint(conjuntos["val"])
    assert conjuntos["train"].isdisjoint(conjuntos["test"])
    assert conjuntos["val"].isdisjoint(conjuntos["test"])


def test_manifest_exige_tres_personas(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.preparar_manifest.RAIZ", tmp_path)
    origen = tmp_path / "datos" / "videos"
    crear_estructura(origen, ["persona_01", "persona_02"])
    with pytest.raises(ValueError, match="al menos 3 personas"):
        construir_manifest(origen)
