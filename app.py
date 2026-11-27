import base64
import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from danzeval.config import (
    ETIQUETAS,
    MODELO_PATH,
    MOVIMIENTOS,
    RAIZ,
    REFERENCIAS_DIR,
    UPLOADS_DIR,
)
from danzeval.errores import (
    CuerpoIncompleto,
    DanzaEvalError,
    ModeloNoEntrenado,
    ReferenciaFaltante,
    VideoInvalido,
)
from danzeval.historial import exportar_reporte_csv, guardar_evaluacion, leer_historial
from danzeval.pipeline import analizar_video
from danzeval.referencias import estado_referencias, guardar_referencia, ruta_referencia
from danzeval.video import validar_video

st.set_page_config(page_title="DanzaEval", page_icon="◉", layout="wide")
st.markdown(
    """
    <style>
    .bloque {padding: 1rem; border: 1px solid #ddd; border-radius: .7rem; margin-bottom: 1rem;}
    .grande {font-size: 2rem; font-weight: 700;}
    .nota {color: #5f6368; font-size: .92rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

grabador = components.declare_component(
    "grabador_video", path=str(RAIZ / "componentes" / "grabador_video")
)


def cambiar_pagina(pagina):
    st.session_state.pagina = pagina


def limpiar_evaluacion():
    for clave in ("resultado", "video_actual", "error_cuerpo", "ultimo_guardado"):
        st.session_state.pop(clave, None)


def guardar_bytes(contenido, extension=".mp4"):
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    nombre = hashlib.sha256(contenido).hexdigest()[:20] + extension
    destino = UPLOADS_DIR / nombre
    if not destino.exists():
        destino.write_bytes(contenido)
    return destino


def ejecutar_analisis(video, estudiante, movimiento_manual=None):
    progreso = st.progress(0, text="Preparando análisis")
    try:
        resultado = analizar_video(
            video,
            estudiante,
            movimiento_manual=movimiento_manual,
            progreso=lambda valor, texto: progreso.progress(valor, text=texto),
        )
        st.session_state.resultado = resultado
        st.session_state.video_actual = str(video)
        st.session_state.pop("error_cuerpo", None)
        st.session_state.pop("ultimo_guardado", None)
    except CuerpoIncompleto as exc:
        st.session_state.error_cuerpo = str(exc)
        st.session_state.pop("resultado", None)
    finally:
        progreso.empty()


def mostrar_excepcion(error):
    st.error("No se detecta el cuerpo completo")
    st.write(error)
    st.info(
        "Graba nuevamente en un lugar iluminado, con una sola persona, cuerpo completo "
        "y la cámara fija. El video debe durar entre 5 y 10 segundos."
    )
    if st.button("Cargar otro video"):
        limpiar_evaluacion()
        st.rerun()


def guardar_decision(decision, comentario="", partes=None):
    registro = guardar_evaluacion(
        st.session_state.resultado,
        decision=decision,
        comentario=comentario,
        partes_seleccionadas=partes,
    )
    st.session_state.ultimo_guardado = registro["id"]


def mostrar_resultado():
    resultado = st.session_state.resultado
    if (
        resultado["confianza"] < 0.60
        and not resultado.get("revision_manual", False)
    ):
        st.header("Revisión necesaria: confianza baja")
        st.warning(
            "La CNN no tiene suficiente certeza. Revisa las probabilidades y confirma "
            "el movimiento manualmente o graba otro video."
        )
        for movimiento, probabilidad in resultado["probabilidades"].items():
            st.write(f"{ETIQUETAS[movimiento]}: **{probabilidad:.1%}**")
            st.progress(min(1.0, probabilidad))
        with st.form("revision_manual"):
            seleccion = st.selectbox(
                "Movimiento observado por el profesor",
                MOVIMIENTOS,
                format_func=lambda m: ETIQUETAS[m],
            )
            confirmar = st.form_submit_button("Confirmar movimiento y comparar")
        if confirmar:
            try:
                ejecutar_analisis(
                    st.session_state.video_actual,
                    resultado["estudiante"],
                    movimiento_manual=seleccion,
                )
                st.rerun()
            except (DanzaEvalError, ValueError) as exc:
                st.error(str(exc))
        if st.button("Grabar o cargar otro video"):
            limpiar_evaluacion()
            st.rerun()
        return

    st.header("Resultado de la evaluación")
    for alerta in resultado.get("alertas", []):
        st.warning(alerta)
    col1, col2, col3 = st.columns(3)
    col1.metric("Movimiento", ETIQUETAS[resultado["movimiento"]])
    col2.metric("Confianza CNN", f"{resultado['confianza']:.1%}")
    col3.metric("Similitud global", f"{resultado['similitud_global']:.1f} %")

    st.subheader("Comparación con la referencia del profesor")
    video = Path(resultado["video_comparacion"])
    if not video.is_absolute():
        video = RAIZ / video
    st.video(str(video))

    st.subheader("Similitud por parte del cuerpo")
    for parte, valor in resultado["similitud_partes"].items():
        st.write(f"**{parte.capitalize()}:** {valor:.1f} %")
        st.progress(valor / 100.0)
    if resultado["partes_a_corregir"]:
        st.error("Corregir: " + ", ".join(resultado["partes_a_corregir"]))
    else:
        st.success("No hay partes por debajo del umbral de corrección (75 %).")

    if st.session_state.get("ultimo_guardado"):
        st.success(f"Decisión guardada en el historial: {st.session_state.ultimo_guardado}")
        if st.button("Ver historial"):
            cambiar_pagina("Historial")
            st.rerun()
    else:
        st.subheader("Decisión del profesor")
        tab_aprobar, tab_repetir, tab_comentario = st.tabs(
            ["Aprobar", "Pedir repetición", "Registrar comentario"]
        )
        with tab_aprobar:
            st.write("Confirma que la ejecución cumple el criterio de la clase.")
            if st.button("Aprobar ejecución", type="primary"):
                guardar_decision("aprobado")
                st.rerun()
        with tab_repetir:
            with st.form("pedir_repeticion"):
                partes = st.multiselect(
                    "¿Qué debe corregir?",
                    ["brazos", "piernas", "tronco"],
                    default=resultado["partes_a_corregir"],
                )
                comentario = st.text_area("Indicaciones para el estudiante")
                if st.form_submit_button("Guardar solicitud de repetición"):
                    guardar_decision("repetir", comentario, partes)
                    st.rerun()
        with tab_comentario:
            with st.form("registrar_comentario"):
                comentario = st.text_area("Retroalimentación")
                if st.form_submit_button("Guardar comentario"):
                    guardar_decision("comentario", comentario)
                    st.rerun()

    if st.button("Nueva evaluación"):
        limpiar_evaluacion()
        st.rerun()


def pantalla_inicio():
    st.title("DanzaEval")
    st.markdown('<div class="grande">Evaluación objetiva de movimientos de danza</div>', unsafe_allow_html=True)
    st.write(
        "Reconoce **giro, salto y paso lateral**, compara la ejecución del estudiante "
        "con la referencia del profesor y señala qué partes del cuerpo corregir."
    )
    st.button("Nueva evaluación", type="primary", on_click=cambiar_pagina, args=("Nueva evaluación",))

    st.subheader("Referencias del profesor")
    estados = estado_referencias()
    columnas = st.columns(len(MOVIMIENTOS))
    for columna, movimiento in zip(columnas, MOVIMIENTOS):
        columna.metric(ETIQUETAS[movimiento], "Lista" if estados[movimiento] else "Pendiente")
    if not all(estados.values()):
        st.info("Registra las referencias pendientes antes de realizar esas evaluaciones.")

    st.subheader("Últimas evaluaciones")
    registros = leer_historial()
    if registros:
        columnas = ["fecha", "estudiante", "movimiento", "similitud_global", "decision"]
        st.dataframe(pd.DataFrame(registros[-5:][::-1])[columnas], use_container_width=True, hide_index=True)
    else:
        st.caption("Todavía no hay evaluaciones guardadas.")


def pantalla_nueva():
    st.header("Nueva evaluación")
    if st.session_state.get("error_cuerpo"):
        mostrar_excepcion(st.session_state.error_cuerpo)
        return
    if st.session_state.get("resultado"):
        mostrar_resultado()
        return

    estudiante = st.text_input("Estudiante", placeholder="Nombre o código del estudiante")
    tab_cargar, tab_grabar = st.tabs(["Cargar video", "Grabar video"])
    with tab_cargar:
        archivo = st.file_uploader(
            "Video de 5–10 s, una persona y cuerpo completo", type=["mp4", "mov"]
        )
        if archivo is not None:
            st.session_state.video_actual = str(
                guardar_bytes(archivo.getvalue(), Path(archivo.name).suffix.lower())
            )
    with tab_grabar:
        st.caption("La grabación usa la cámara del navegador y requiere un navegador compatible con MP4.")
        grabacion = grabador(key="grabador_estudiante")
        if grabacion and grabacion.get("data"):
            try:
                contenido = base64.b64decode(grabacion["data"].split(",", 1)[1])
                st.session_state.video_actual = str(guardar_bytes(contenido, ".mp4"))
            except (ValueError, IndexError) as exc:
                st.error(f"No se pudo recuperar la grabación: {exc}")

    ruta = st.session_state.get("video_actual")
    video_valido = False
    if ruta and Path(ruta).is_file():
        st.video(ruta)
        try:
            metadatos = validar_video(ruta)
            st.success(
                f"Video válido: {metadatos['duracion']:.1f} s · "
                f"{metadatos['ancho']} × {metadatos['alto']} px"
            )
            video_valido = True
        except VideoInvalido as exc:
            st.error(str(exc))

    if not MODELO_PATH.is_file():
        st.warning("Modelo pendiente: ejecuta el entrenamiento y guarda modelos/modelo_movimientos.pth.")
    if st.button(
        "Analizar",
        type="primary",
        disabled=not (video_valido and estudiante.strip() and MODELO_PATH.is_file()),
    ):
        try:
            ejecutar_analisis(ruta, estudiante)
            st.rerun()
        except ModeloNoEntrenado as exc:
            st.error(str(exc))
        except ReferenciaFaltante as exc:
            st.error(str(exc))
        except (DanzaEvalError, ValueError, RuntimeError) as exc:
            st.error(f"No se pudo completar el análisis: {exc}")


def pantalla_referencias():
    st.header("Biblioteca de referencias del profesor")
    st.write("Registra una ejecución correcta para cada movimiento. Al reemplazarla se actualiza la comparación.")
    for movimiento in MOVIMIENTOS:
        with st.expander(ETIQUETAS[movimiento], expanded=not ruta_referencia(movimiento).exists()):
            if ruta_referencia(movimiento).exists():
                st.success("Referencia registrada")
                videos = list(REFERENCIAS_DIR.glob(f"{movimiento}.*"))
                videos = [v for v in videos if v.suffix.lower() in {".mp4", ".mov"}]
                if videos:
                    st.video(str(videos[0]))
            archivo = st.file_uploader(
                f"Video del profesor · {ETIQUETAS[movimiento]}",
                type=["mp4", "mov"],
                key=f"referencia_{movimiento}",
            )
            if st.button("Procesar y guardar referencia", key=f"guardar_{movimiento}"):
                if archivo is None:
                    st.error("Selecciona un video primero.")
                else:
                    ruta = guardar_bytes(archivo.getvalue(), Path(archivo.name).suffix.lower())
                    try:
                        with st.spinner("Validando el cuerpo y extrayendo los puntos de referencia..."):
                            guardar_referencia(ruta, movimiento)
                        st.success("Referencia guardada correctamente.")
                        st.rerun()
                    except (DanzaEvalError, ValueError) as exc:
                        st.error(str(exc))


def pantalla_historial():
    st.header("Historial de evaluaciones")
    registros = leer_historial()
    if not registros:
        st.info("Aún no hay evaluaciones registradas.")
        return
    estudiantes = sorted({r["estudiante"] for r in registros})
    filtro = st.selectbox("Filtrar por estudiante", ["Todos", *estudiantes])
    if filtro != "Todos":
        registros = [r for r in registros if r["estudiante"] == filtro]
    columnas = [
        "fecha", "estudiante", "movimiento", "confianza", "similitud_global",
        "similitud_brazos", "similitud_piernas", "similitud_tronco",
        "partes_a_corregir", "decision", "comentario",
    ]
    st.dataframe(
        pd.DataFrame(registros[::-1])[columnas],
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Exportar reporte CSV",
        data=exportar_reporte_csv(registros),
        file_name=f"reporte_danzaeval_{filtro.replace(' ', '_').lower()}.csv",
        mime="text/csv",
    )


with st.sidebar:
    st.title("DanzaEval")
    st.radio(
        "Navegación",
        ["Inicio", "Nueva evaluación", "Referencias", "Historial"],
        key="pagina",
    )
    st.caption("Procesamiento local · Universidad Autónoma de Occidente")

if st.session_state.pagina == "Inicio":
    pantalla_inicio()
elif st.session_state.pagina == "Nueva evaluación":
    pantalla_nueva()
elif st.session_state.pagina == "Referencias":
    pantalla_referencias()
else:
    pantalla_historial()
