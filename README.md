# DanzaEval

Sistema local de visión computacional para apoyar la evaluación de **giro, salto y paso lateral**. Reconoce el movimiento con una CNN propia en PyTorch, estima la pose con MediaPipe, compara los ángulos del estudiante con una referencia del profesor y presenta los resultados en una interfaz Streamlit.

**Equipo 6:** Anabel Satizabal Alvarez · Fabián López

**Asignatura:** Procesamiento Digital de Imágenes · Universidad Autónoma de Occidente · 2026-2

**Repositorio:** https://github.com/fabianlopezar/pf-pdi

**Macroproyecto:** Análisis de la Expresión Humana en el Arte y la Cultura

## 1. Problemática y justificación

La evaluación manual de movimientos de danza puede consumir mucho tiempo y producir retroalimentación general o difícil de repetir con el mismo criterio. DanzaEval cuantifica la diferencia entre la ejecución de un estudiante y la del profesor, señala las partes del cuerpo con mayor diferencia y conserva la decisión del profesor en un historial.

El sistema **apoya**, pero no reemplaza, el criterio docente: si la confianza de la CNN es menor a 0,60, solicita revisión manual.

## 2. Objetivos

### General

Desarrollar un sistema interactivo que reconozca tres movimientos básicos en videos de estudiantes, compare su ejecución con una referencia y presente retroalimentación útil al profesor.

### Específicos

1. Procesar videos propios y extraer fotogramas y puntos corporales.
2. Entrenar y evaluar una CNN con separación por persona y técnicas de regularización.
3. Calcular similitud global y por brazos, piernas y tronco.
4. Integrar carga o grabación, análisis, revisión de excepciones, decisiones, historial y reportes en una GUI.

## 3. Arquitectura

```mermaid
flowchart LR
    A[01 · Video MP4/MOV\n5–10 s] --> B[02 · Validación y preproceso]
    B --> C[03a · MediaPipe Pose\nT × 33 × 4]
    B --> D[03b · CNN PyTorch\nN × 3 × 160 × 160]
    C --> E[04 · Ángulos y comparación]
    D --> F[Promedio de probabilidades\nMovimiento y confianza]
    R[(Biblioteca de referencias\ndel profesor)] --> E
    F --> G{¿Confianza ≥ 0,60?}
    G -->|Sí| E
    G -->|No| H[Revisión manual en la GUI]
    H --> E
    E --> I[JSON de resultado]
    I --> J[05 · Interfaz Streamlit]
    J --> K[Aprobar / repetir / comentar]
    K --> L[(06 · Historial CSV)]
    L --> M[Reporte CSV descargable]
    C --> N[Video lado a lado\ncon esqueletos]
    R --> N
    N --> J
```

La ejecución es local en el computador del profesor. El entrenamiento y la inferencia son procesos distintos: el notebook genera `modelos/modelo_movimientos.pth`; la aplicación solo carga ese checkpoint.

### Contrato de inferencia

La interfaz invoca:

```python
from danzeval import analizar_video
resultado = analizar_video("video.mp4", "Estudiante 01")
```

El resultado incluye los campos acordados: `estudiante`, `movimiento`, `confianza`, `similitud_global`, `similitud_partes`, `partes_a_corregir`, `alertas` y `video_comparacion`. También contiene las probabilidades de las tres clases y metadatos de la evaluación.

## 4. Metodología

### Preprocesamiento

- Formatos: MP4 o MOV; duración entre 5 y 10 segundos.
- CNN: 2 fotogramas/s, recorte cuadrado central, RGB, 160 × 160 y normalización con media/desviación de `train`.
- Pose: 10 fotogramas/s y 33 puntos MediaPipe con `x, y, z, visibilidad`.
- Se verifica la visibilidad de nariz, tobillos y pies en al menos el 60 % de los fotogramas.

### Reconocimiento

CNN propia con cinco bloques convolucionales, BatchNorm, ReLU, max-pooling, global average pooling y clasificador de tres clases. El notebook compara modelo base, Dropout, L1, L2, Data Augmentation, Early Stopping y una configuración combinada.

La partición se realiza **por persona en todo el dataset**, sin compartir una persona entre entrenamiento, validación y prueba. Los experimentos se seleccionan por F1 macro de validación **a nivel de video**, promediando las probabilidades de sus fotogramas; el test se consulta únicamente para el modelo elegido.

### Comparación

Se calculan ángulos 2D de codos, hombros, caderas, rodillas e inclinación del tronco. Las ejecuciones se alinean mediante tiempo normalizado e interpolación. Para una diferencia angular `d`:

```text
similitud = 100 × max(0, 1 − d / 90°)
```

Los valores se agregan por articulación y por parte del cuerpo. Una parte se marca para corrección si su similitud es menor a 75 %. El umbral y la tolerancia son decisiones del prototipo y deben validarse con el profesor durante las pruebas.

## 5. Datos

No se utilizan videos AIST en esta versión. Se requiere un **dataset propio** con consentimiento de los participantes y esta estructura:

```text
datos/videos/
├── giro/
│   ├── persona_01/*.mp4
│   ├── persona_02/*.mp4
│   └── persona_03/*.mp4
├── salto/
│   ├── persona_01/*.mp4
│   ├── persona_02/*.mp4
│   └── persona_03/*.mp4
└── paso_lateral/
    ├── persona_01/*.mp4
    ├── persona_02/*.mp4
    └── persona_03/*.mp4
```

El mínimo técnico son tres personas para obtener train/val/test; se recomienda incorporar más personas y condiciones para lograr una evaluación representativa. Cada persona debe grabar los tres movimientos.

**Dataset utilizado en el entrenamiento actual:** 27 videos verticales de 1080 × 1920 px, de tres personas y tres repeticiones por movimiento (9 videos por clase). La partición quedó así: `persona_03` train, `persona_01` validación y `persona_02` prueba. Se extrajeron 100 fotogramas para train, 114 para validación y 115 para prueba. Once clips duran menos de 5 s; se admitieron con un mínimo de 2 s únicamente durante este entrenamiento, mientras que la GUI conserva el requisito de 5–10 s.

Protocolo sugerido: una persona por cuadro, cuerpo completo, cámara fija, buena iluminación, fondo despejado y videos de 5–10 s. Los videos y el historial están excluidos de Git por privacidad. Para compartirlos, usa Drive/OneDrive con permisos de consulta y documenta aquí el enlace:

- **Enlace al dataset:** pendiente de agregar por el equipo.
- **Descripción estadística y ejemplos:** celdas 2 y 3 del notebook y `salidas/ejemplos_movimientos.png`.

![Ejemplos reales de los tres movimientos](salidas/ejemplos_movimientos.png)

## 6. Instalación

Requisito: **Python 3.11 de 64 bits**. No ejecutes el notebook antiguo de AIST: el archivo incluido ya fue adaptado a DanzaEval.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` contiene solo las dependencias necesarias para ejecutar la GUI y fija PyTorch CPU mediante el índice oficial de PyTorch. Las dependencias adicionales de entrenamiento están separadas en `requirements-notebook.txt`. Para Streamlit Cloud, `packages.txt` instala las bibliotecas Linux que requiere OpenCV.

## 7. Entrenamiento

Desde la raíz del proyecto:

```powershell
pip install -r requirements-notebook.txt
python scripts/preparar_manifest.py
jupyter lab "Parcial2_Danza_CNN(1).ipynb"
```

Revisa el resumen de personas por conjunto y ejecuta todas las celdas. Al finalizar se crean:

- `modelos/modelo_movimientos.pth`: pesos, clases y normalización para inferencia.
- `salidas/resultados_experimentos.csv`: comparación en validación.
- `salidas/predicciones_fotogramas_test.csv`: errores por fotograma, persona y video.
- `salidas/predicciones_video_test.csv`: probabilidades promedio y predicción por video.
- `salidas/metricas_entrenamiento.json`: métricas reales para el informe y póster.

El entrenamiento actual se ejecutó completamente en CPU durante **23,9 minutos**. Las 20 celdas de código terminaron sin errores. La evidencia con salidas y gráficas está en `Entrenamiento_DanzaEval_ejecutado.ipynb`; el modelo seleccionado fue **7. Combinado**, con 25 épocas. El checkpoint entrenado se incluye en el repositorio (9,4 MB) para permitir la inferencia sin repetir el entrenamiento. Los videos y las referencias deben compartirse por un medio externo autorizado.

## 8. Uso de la GUI

```powershell
streamlit run app.py
```

1. **Referencias:** carga una ejecución correcta del profesor para cada movimiento y pulsa “Procesar y guardar referencia”.
2. **Nueva evaluación:** escribe el estudiante y carga un video o usa la grabadora del navegador. La grabación directa requiere un navegador que genere MP4; en caso contrario, graba con el celular y usa “Cargar video”.
3. **Analizar:** observa las etapas de preprocesamiento, pose, CNN y comparación.
4. **Resultado:** revisa movimiento, confianza, similitud, partes a corregir y video lado a lado.
5. Si aparece **cuerpo incompleto**, sigue las indicaciones y carga otro video. Si aparece **confianza baja**, confirma el movimiento manualmente o vuelve a grabar.
6. **Decisión:** aprueba, pide repetición con partes y comentario, o registra retroalimentación.
7. **Historial:** filtra por estudiante y descarga el reporte CSV.

## 9. Estructura del código

```text
app.py                              Interfaz Streamlit y navegación
componentes/grabador_video/         Grabador MP4 para el navegador
danzeval/
├── pipeline.py                     analizar_video y video comparativo
├── video.py                        Validación, muestreo y recorte
├── pose.py                         MediaPipe y validación del cuerpo
├── modelo.py                       CNN, checkpoint e inferencia
├── comparacion.py                  Ángulos, alineación y similitud
├── referencias.py                  Biblioteca del profesor
├── historial.py                    Persistencia y reporte CSV
├── config.py                       Parámetros y rutas
└── errores.py                      Excepciones presentables en la GUI
scripts/preparar_manifest.py        División reproducible por persona
scripts/ejecutar_notebook.py         Ejecución con guardado por celda
scripts/generar_figuras.py           Evidencias visuales desde resultados reales
Parcial2_Danza_CNN(1).ipynb          Entrenamiento y evaluación
Entrenamiento_DanzaEval_ejecutado.ipynb  Resultados y gráficas reales
poster.html                         Plantilla imprimible del póster
guion_sustentacion.md               Guion de presentación y demo
salidas/                            Métricas y videos generados
tests/                              Pruebas automáticas
```

## 10. Verificación

```powershell
pip install -r requirements-dev.txt
pytest
ruff check .
```

Verificación del sistema: **14 pruebas superadas**, MediaPipe inicializado en CPU, servidor Streamlit con respuesta HTTP 200 y cuatro vistas ejecutadas mediante `streamlit.testing.v1.AppTest`. El notebook real terminó sus 20 celdas sin errores y el checkpoint guardado se cargó e inferió correctamente sobre tres videos de prueba.

Las pruebas cubren similitud, visibilidad, lectura de video, guardado/carga del modelo, inferencia, contrato JSON e historial. No sustituyen la validación funcional con personas, movimientos y referencias reales.

## 11. Resultados, limitaciones y conclusiones

### Resultados cuantitativos reales

El experimento **7. Combinado** se seleccionó por validación antes de consultar el test. Los valores siguientes provienen de `salidas/metricas_entrenamiento.json` y no son datos de ejemplo.

| Métrica | Resultado |
|---|---:|
| Accuracy de validación por video | 88,9 % |
| F1 macro de validación por video | 88,6 % |
| Accuracy de prueba por video | **66,7 %** |
| F1 macro de prueba por video | **55,6 %** |
| Accuracy de prueba por fotograma | 67,8 % |
| F1 macro de prueba por fotograma | 58,3 % |

El test contiene 9 videos de `persona_02`, no vista en entrenamiento ni validación. El recall fue **100 % en giro**, **0 % en salto** y **100 % en paso lateral**. Los tres giros y los tres pasos laterales se clasificaron correctamente; los tres saltos se predijeron como paso lateral. Las probabilidades del salto verdadero en esos videos fueron 0,331, 0,351 y 0,303, por lo que la GUI activaría revisión manual al no alcanzar el umbral de 0,60.

![Matriz de confusión real por video](salidas/matriz_confusion.png)

![Comparación de experimentos en validación](salidas/resultados_experimentos.png)

### Prueba integral con referencia real

Se ejecutó `analizar_video()` sobre `giro/persona_02/giro_01.mp4`, sin guardar una decisión en el historial. El pipeline completó validación, pose, CNN, comparación y generación del video. Reconoció **giro con 73,27 % de confianza** y obtuvo **87,6 % de similitud global**: brazos 74,7 %, piernas 90,9 % y tronco 97,1 %. Como los brazos quedaron por debajo de 75 %, el sistema los señaló para corrección. El resultado está en `salidas/prueba_integral_giro.json` y el video comparativo tiene 87 fotogramas de 540 × 480 px a 10 fps.

![Prueba integral con esqueletos del estudiante y profesor](salidas/prueba_integral_giro.png)

### Limitaciones

- Solo hay tres personas: una para entrenamiento, una para validación y una para prueba. La varianza es alta y el resultado no representa a otras personas.
- Hay únicamente 100 fotogramas de entrenamiento y nueve videos por clase.
- Once videos duran menos de 5 s; los saltos más cortos duran entre 2,3 y 4,97 s, lo que puede eliminar fases importantes del movimiento.
- El modelo puede aprender características de la persona o del fondo en lugar del movimiento.
- La comparación usa ángulos 2D y depende de visibilidad, oclusiones, posición de cámara y referencias del profesor.
- La similitud se verificó en un análisis integral de giro, pero aún faltan pruebas adicionales de salto y paso lateral y la validación de los umbrales con docentes.

### Conclusiones

El sistema logra integrar video, pose, CNN, comparación, GUI, historial y reportes, y demuestra un funcionamiento técnico reproducible. En la persona de prueba distinguió correctamente giro y paso lateral, pero **no reconoció el salto**; por ello, el modelo actual no es confiable para evaluar automáticamente ese movimiento ni debe presentarse como un sistema de alto desempeño.

La mejora prioritaria no es aumentar épocas, sino incorporar más personas y repeticiones, especialmente saltos completos de 5–10 s, y volver a evaluar con personas no vistas. Después deben validarse los umbrales de similitud y confianza con docentes antes de incorporar nuevos movimientos.

## 12. Entregables finales

- [ ] Video demostrativo de máximo 3 minutos, grabado con el sistema ya entrenado.
- [x] Código fuente, notebook, GUI, pruebas e instrucciones de ejecución.
- [ ] Enlace público o compartido del dataset y evidencias visuales reales.
- [x] Resultados y conclusiones obtenidos con datos reales.
- [ ] Póster final: abrir `poster.html`, reemplazar los campos pendientes e imprimir a PDF.
- [ ] Sustentación: usar `guion_sustentacion.md` y realizar la demostración en vivo.

## 13. Despliegue en Streamlit Community Cloud

La aplicación no es una función serverless de Vercel; debe ejecutarse como un proceso Streamlit persistente. En Streamlit Community Cloud usa el repositorio `fabianlopezar/pf-pdi`, rama `main`, archivo `app.py` y **Python 3.12**. El servicio instala `requirements.txt` y las bibliotecas Linux de `packages.txt` automáticamente.

Después del despliegue registra nuevamente las tres referencias del profesor. Los videos, referencias e historial usan almacenamiento temporal y pueden perderse al reiniciar la aplicación; para producción se requiere almacenamiento externo.

Documentos de origen: `Equipo6_Definicion_Sistema_DanzaEval(2).docx` y `Rubrica proyecto final PDI 2026-2.pdf`.
