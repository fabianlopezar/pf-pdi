import csv
import json
from datetime import datetime
from pathlib import Path

from .config import HISTORIAL_PATH

CAMPOS = [
    "id",
    "fecha",
    "estudiante",
    "movimiento",
    "confianza",
    "similitud_global",
    "similitud_brazos",
    "similitud_piernas",
    "similitud_tronco",
    "partes_a_corregir",
    "decision",
    "comentario",
    "alertas",
    "video_comparacion",
    "resultado_json",
]


def guardar_evaluacion(resultado, decision, comentario="", partes_seleccionadas=None):
    HISTORIAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    fecha = datetime.now().astimezone()
    identificador = f"EV-{fecha:%Y%m%d-%H%M%S-%f}"
    partes = partes_seleccionadas or resultado.get("partes_a_corregir", [])
    registro = {
        "id": identificador,
        "fecha": fecha.isoformat(timespec="seconds"),
        "estudiante": resultado["estudiante"],
        "movimiento": resultado["movimiento"],
        "confianza": resultado["confianza"],
        "similitud_global": resultado["similitud_global"],
        "similitud_brazos": resultado["similitud_partes"]["brazos"],
        "similitud_piernas": resultado["similitud_partes"]["piernas"],
        "similitud_tronco": resultado["similitud_partes"]["tronco"],
        "partes_a_corregir": ", ".join(partes),
        "decision": decision,
        "comentario": comentario.strip(),
        "alertas": " | ".join(resultado.get("alertas", [])),
        "video_comparacion": resultado["video_comparacion"],
        "resultado_json": json.dumps(resultado, ensure_ascii=False),
    }
    existe = HISTORIAL_PATH.is_file()
    with HISTORIAL_PATH.open("a", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=CAMPOS)
        if not existe:
            escritor.writeheader()
        escritor.writerow(registro)
    return registro


def leer_historial(ruta=None):
    ruta = Path(ruta) if ruta is not None else HISTORIAL_PATH
    if not ruta.is_file():
        return []
    with ruta.open(newline="", encoding="utf-8-sig") as archivo:
        return list(csv.DictReader(archivo))


def exportar_reporte_csv(registros):
    """Reporte en CSV compatible con Excel, listo para descargar desde la GUI."""
    import io

    salida = io.StringIO()
    escritor = csv.DictWriter(salida, fieldnames=CAMPOS, extrasaction="ignore")
    escritor.writeheader()
    escritor.writerows(registros)
    return salida.getvalue().encode("utf-8-sig")
