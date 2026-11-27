# Guion de sustentación y video demostrativo — DanzaEval

Este documento es una guía editable. Completa los campos entre corchetes con resultados reales después de entrenar y probar el sistema.

## Presentación oral sugerida

1. **Problemática y usuario.** Profesor de danza que necesita evaluar con un criterio repetible y dar retroalimentación específica.
2. **Solución.** Sistema local para giro, salto y paso lateral; no sustituye la decisión del profesor.
3. **Datos.** Número de participantes, videos por movimiento, protocolo de grabación y separación por persona: `[COMPLETAR]`.
4. **Arquitectura.** Video → preproceso → MediaPipe + CNN → comparación → JSON → Streamlit → historial.
5. **CNN y regularización.** Arquitectura, experimentos y criterio de selección por F1 macro de validación.
6. **Comparación.** Ángulos, alineación temporal, similitud por parte y umbrales del prototipo.
7. **Resultados.** Accuracy de prueba por video **66,7 %**, F1 macro **55,6 %**, recall de salto **0 %**, matriz de confusión, errores y ejemplos de la GUI.
8. **Conclusiones.** Logros `[ ]`, limitaciones `[ ]` y mejoras futuras.

Cada integrante debe poder explicar los módulos que desarrolló y cómo se verifica que no haya fuga de personas entre train, val y test.

## Video demostrativo — máximo 3 minutos

### 0:00–0:25 · Problema y propósito

Presentar DanzaEval, el usuario y la necesidad. Mostrar la pantalla de Inicio.

### 0:25–0:45 · Datos y arquitectura

Mostrar brevemente el diagrama y explicar que hay dos modelos: MediaPipe para pose y CNN propia para clasificación. Mencionar el dataset propio y la separación por persona.

### 0:45–1:05 · Referencia

Abrir **Referencias**, mostrar una ejecución del profesor ya procesada y explicar que sus puntos corporales se usan en la comparación.

### 1:05–1:45 · Evaluación completa

Abrir **Nueva evaluación**, seleccionar un estudiante, cargar un video real válido y pulsar **Analizar**. Mostrar las etapas sin acelerar tanto que impida leerlas.

### 1:45–2:15 · Resultado y decisión

Mostrar movimiento, confianza, similitud global, barras por parte, correcciones y video lado a lado. Pedir una repetición con comentario o aprobar según el caso.

### 2:15–2:35 · Historial y excepción

Abrir **Historial**, mostrar el registro y la descarga del reporte. Si hay tiempo, mostrar un ejemplo real de cuerpo incompleto o confianza baja.

### 2:35–3:00 · Resultados y cierre

Presentar las métricas reales, una limitación y una mejora. Cerrar indicando que el sistema apoya la decisión docente.

## Lista de comprobación antes de grabar

- [ ] El modelo `modelos/modelo_movimientos.pth` fue entrenado con los videos del equipo.
- [ ] Las tres referencias están registradas.
- [ ] Los videos usados en la demo no se muestran como si fueran del test si participaron en entrenamiento.
- [ ] Las métricas coinciden con `salidas/metricas_entrenamiento.json`.
- [ ] Se preparó un video de respaldo por si falla la cámara o el procesamiento en vivo.
- [ ] La demostración dura menos de 3 minutos y los textos se leen claramente.
- [ ] Se cuenta con consentimiento para mostrar a las personas grabadas.
