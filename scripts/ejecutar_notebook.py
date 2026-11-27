"""Ejecuta un notebook y conserva salidas parciales después de cada celda."""

import argparse
import os
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def seguro(texto):
    return texto.encode("cp1252", "replace").decode("cp1252")


def ejecutar(entrada, salida, timeout=1200):
    entrada = Path(entrada).resolve()
    salida = Path(salida).resolve()
    raiz = entrada.parent
    notebook = nbformat.read(entrada, as_version=4)
    cliente = NotebookClient(
        notebook,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(raiz)}},
    )

    def al_iniciar(cell, cell_index, **_):
        print(seguro(f"INICIO CELDA {cell_index}: {cell.get('id', 'sin_id')}"), flush=True)

    def al_terminar(cell, cell_index, **_):
        nbformat.write(notebook, salida)
        for salida_celda in cell.get("outputs", []):
            if salida_celda.get("output_type") == "stream":
                print(seguro(salida_celda.get("text", "")), end="", flush=True)
            elif salida_celda.get("output_type") == "error":
                error = "\n".join(salida_celda.get("traceback", []))
                print(seguro(f"ERROR: {error}"), flush=True)
        print(seguro(f"FIN CELDA {cell_index}"), flush=True)

    cliente.on_cell_start = al_iniciar
    cliente.on_cell_executed = al_terminar
    inicio = time.time()
    try:
        cliente.execute()
        print(f"ENTRENAMIENTO COMPLETO en {(time.time() - inicio) / 60:.1f} min", flush=True)
    finally:
        nbformat.write(notebook, salida)
        print(f"Notebook guardado: {salida}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entrada", type=Path)
    parser.add_argument("salida", type=Path)
    parser.add_argument("--timeout", type=int, default=1200)
    args = parser.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    ejecutar(args.entrada, args.salida, args.timeout)


if __name__ == "__main__":
    sys.exit(main())
