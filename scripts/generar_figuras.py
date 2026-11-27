"""Genera evidencias visuales a partir de métricas y videos reales."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from danzeval.config import MOVIMIENTOS, SALIDAS_DIR  # noqa: E402
from danzeval.video import muestrear_video  # noqa: E402


def guardar_matriz():
    with (SALIDAS_DIR / "metricas_entrenamiento.json").open(encoding="utf-8") as archivo:
        metricas = json.load(archivo)
    matriz = np.asarray(metricas["matriz_confusion"])
    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=150)
    sns.heatmap(
        matriz,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=MOVIMIENTOS,
        yticklabels=MOVIMIENTOS,
        cbar=False,
        ax=ax,
    )
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Movimiento real")
    ax.set_title("Matriz de confusión por video · persona_02 (test)")
    fig.tight_layout()
    fig.savefig(SALIDAS_DIR / "matriz_confusion.png", bbox_inches="tight")
    plt.close(fig)


def guardar_experimentos():
    tabla = pd.read_csv(SALIDAS_DIR / "resultados_experimentos.csv")
    tabla = tabla.iloc[::-1].reset_index(drop=True)
    x = np.arange(len(tabla))
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    ax.barh(x - 0.19, tabla["Val Accuracy"] * 100, 0.38, label="Accuracy")
    ax.barh(x + 0.19, tabla["Val F1 macro"] * 100, 0.38, label="F1 macro")
    ax.set_yticks(x, tabla["Experimento"])
    ax.set_xlabel("Resultado en validación por video (%)")
    ax.set_xlim(0, 100)
    ax.set_title("Comparación de experimentos en validación")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(SALIDAS_DIR / "resultados_experimentos.png", bbox_inches="tight")
    plt.close(fig)


def guardar_ejemplos():
    rutas = [
        RAIZ / "datos/videos/giro/persona_02/giro_01.mp4",
        RAIZ / "datos/videos/salto/persona_02/salto_01.mp4",
        RAIZ / "datos/videos/paso_lateral/persona_02/lateral_01.mp4",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 6), dpi=150)
    for ax, movimiento, ruta in zip(axes, MOVIMIENTOS, rutas):
        frames, _ = muestrear_video(ruta, fps_objetivo=2, para_cnn=False)
        ax.imshow(frames[len(frames) // 2])
        ax.set_title(f"{movimiento.replace('_', ' ')}\nEjemplo real de test")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(SALIDAS_DIR / "ejemplos_movimientos.png", bbox_inches="tight")
    plt.close(fig)


def main():
    SALIDAS_DIR.mkdir(parents=True, exist_ok=True)
    guardar_matriz()
    guardar_experimentos()
    guardar_ejemplos()
    print("Figuras guardadas en", SALIDAS_DIR)


if __name__ == "__main__":
    main()
