from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import IMG_SIZE, MOVIMIENTOS
from .errores import ModeloNoEntrenado


class CNNMovimiento(nn.Module):
    """CNN propia con BatchNorm, global average pooling y dropout opcional."""

    def __init__(self, num_clases=len(MOVIMIENTOS), dropout=0.4, canales=(32, 64, 128, 256, 256)):
        super().__init__()
        capas = []
        entrada = 3
        for salida in canales:
            capas.extend(
                [
                    nn.Conv2d(entrada, salida, 3, padding=1, bias=False),
                    nn.BatchNorm2d(salida),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(salida, salida, 3, padding=1, bias=False),
                    nn.BatchNorm2d(salida),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                ]
            )
            entrada = salida
        self.features = nn.Sequential(*capas)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(entrada, num_clases),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def guardar_checkpoint(modelo, ruta, media, desviacion, movimientos=MOVIMIENTOS):
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": modelo.state_dict(),
            "media": np.asarray(media, dtype=np.float32).tolist(),
            "desviacion": np.asarray(desviacion, dtype=np.float32).tolist(),
            "movimientos": list(movimientos),
            "img_size": IMG_SIZE,
        },
        ruta,
    )


def cargar_modelo(ruta, dispositivo=None):
    ruta = Path(ruta)
    if not ruta.is_file():
        raise ModeloNoEntrenado(
            "No existe modelos/modelo_movimientos.pth. Entrena la CNN con los videos propios."
        )
    dispositivo = dispositivo or torch.device("cpu")
    try:
        checkpoint = torch.load(ruta, map_location=dispositivo, weights_only=True)
        if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
            raise ValueError("Faltan los metadatos del checkpoint")
        if tuple(checkpoint.get("movimientos", ())) != MOVIMIENTOS:
            raise ValueError("Las clases del modelo no corresponden a DanzaEval")
        if int(checkpoint.get("img_size", IMG_SIZE)) != IMG_SIZE:
            raise ValueError("El tamaño de entrada del modelo no es 160 × 160")
        modelo = CNNMovimiento(num_clases=len(MOVIMIENTOS))
        modelo.load_state_dict(checkpoint["state_dict"])
        media = torch.tensor(checkpoint["media"], dtype=torch.float32).view(1, 3, 1, 1)
        desviacion = torch.tensor(checkpoint["desviacion"], dtype=torch.float32).view(1, 3, 1, 1)
    except ModeloNoEntrenado:
        raise
    except Exception as exc:
        raise ModeloNoEntrenado(f"No se pudo cargar el modelo entrenado: {exc}") from exc

    if media.shape != (1, 3, 1, 1) or desviacion.shape != (1, 3, 1, 1):
        raise ModeloNoEntrenado("La normalización guardada en el modelo no es válida.")
    if torch.any(desviacion <= 0):
        raise ModeloNoEntrenado("La desviación de normalización debe ser positiva.")
    modelo.to(dispositivo).eval()
    return modelo, media.to(dispositivo), desviacion.to(dispositivo), dispositivo


@torch.no_grad()
def clasificar_fotogramas(modelo, media, desviacion, dispositivo, frames, batch_size=32):
    """Devuelve probabilidades por fotograma y el promedio para todo el video."""
    probabilidades = []
    for inicio in range(0, len(frames), batch_size):
        lote = np.stack(frames[inicio : inicio + batch_size])
        tensor = torch.from_numpy(lote).permute(0, 3, 1, 2).float() / 255.0
        tensor = ((tensor - media) / desviacion).to(dispositivo)
        probabilidades.append(torch.softmax(modelo(tensor), dim=1).cpu().numpy())
    por_frame = np.concatenate(probabilidades, axis=0)
    return por_frame, por_frame.mean(axis=0)
