from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DATOS_DIR = RAIZ / "datos"
REFERENCIAS_DIR = DATOS_DIR / "referencias"
HISTORIAL_DIR = DATOS_DIR / "historial"
UPLOADS_DIR = DATOS_DIR / "uploads"
SALIDAS_DIR = RAIZ / "salidas"
MODELO_PATH = RAIZ / "modelos" / "modelo_movimientos.pth"
HISTORIAL_PATH = HISTORIAL_DIR / "evaluaciones.csv"

MOVIMIENTOS = ("giro", "salto", "paso_lateral")
ETIQUETAS = {
    "giro": "Giro",
    "salto": "Salto",
    "paso_lateral": "Paso lateral",
}
FORMATOS_VIDEO = {".mp4", ".mov"}
DURACION_MIN = 5.0
DURACION_MAX = 10.0
FPS_CNN = 2
FPS_POSE = 10
IMG_SIZE = 160
UMBRAL_CONFIANZA = 0.60
UMBRAL_VISIBILIDAD = 0.50
PROPORCION_CUERPO_VISIBLE = 0.60
UMBRAL_PARTE = 75.0
TOLERANCIA_ANGULO = 90.0
