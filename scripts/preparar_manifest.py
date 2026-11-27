"""Crea datos/manifest.csv sin compartir personas entre train, val y test."""

import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from danzeval.config import MOVIMIENTOS, RAIZ  # noqa: E402


def construir_manifest(origen=RAIZ / "datos" / "videos", semilla=42):
    origen = Path(origen)
    videos = []
    for movimiento in MOVIMIENTOS:
        for ruta in (origen / movimiento).glob("*/*"):
            if ruta.suffix.lower() in {".mp4", ".mov"} and ruta.is_file():
                videos.append(
                    {
                        "ruta": ruta.relative_to(RAIZ).as_posix(),
                        "movimiento": movimiento,
                        "persona": ruta.parent.name,
                    }
                )
    if not videos:
        raise ValueError(
            "No se encontraron videos. Usa datos/videos/<movimiento>/<persona>/video.mp4."
        )

    personas = sorted({v["persona"] for v in videos})
    if len(personas) < 3:
        raise ValueError("Se necesitan al menos 3 personas para separar train, val y test.")
    random.Random(semilla).shuffle(personas)
    n_test = max(1, round(len(personas) * 0.2))
    n_val = max(1, round(len(personas) * 0.2))
    if n_test + n_val >= len(personas):
        n_val = 1
        n_test = 1
    asignacion = {}
    for i, persona in enumerate(personas):
        if i < n_test:
            asignacion[persona] = "test"
        elif i < n_test + n_val:
            asignacion[persona] = "val"
        else:
            asignacion[persona] = "train"
    for video in videos:
        video["conjunto"] = asignacion[video["persona"]]

    for conjunto in ("train", "val", "test"):
        presentes = {v["movimiento"] for v in videos if v["conjunto"] == conjunto}
        if presentes != set(MOVIMIENTOS):
            raise ValueError(
                f"El conjunto {conjunto} no contiene los tres movimientos. "
                "Cada persona debe grabar giro, salto y paso_lateral; agrega los videos faltantes."
            )
    return videos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origen", type=Path, default=RAIZ / "datos" / "videos")
    parser.add_argument("--salida", type=Path, default=RAIZ / "datos" / "manifest.csv")
    parser.add_argument("--semilla", type=int, default=42)
    args = parser.parse_args()
    videos = construir_manifest(args.origen, args.semilla)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    with args.salida.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=["ruta", "movimiento", "persona", "conjunto"])
        escritor.writeheader()
        escritor.writerows(videos)
    print(f"Manifest guardado en {args.salida}")
    print("Videos por conjunto:", dict(Counter(v["conjunto"] for v in videos)))
    print("Personas por conjunto:")
    for conjunto in ("train", "val", "test"):
        grupo = sorted({v["persona"] for v in videos if v["conjunto"] == conjunto})
        print(f"  {conjunto}: {', '.join(grupo)}")


if __name__ == "__main__":
    main()
