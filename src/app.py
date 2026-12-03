"""Interfaz Streamlit para los componentes de gestión del conocimiento."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd  # pyright: ignore[reportMissingImports]
import streamlit as st  # pyright: ignore[reportMissingImports]
from sklearn.pipeline import Pipeline

from chatbot import Chatbot
from clasificador import clasificar as clasificar_textos
from clasificador import cargar_clasificador
from corpus import (
    ROL_PREDETERMINADO,
    ROLES,
    cargar_corpus,
    cargar_nuevos,
    filtrar_por_rol,
)
from grafo import construir_grafo, guardar_visualizacion
from recomendador import Recomendador


st.set_page_config(
    page_title="VantageKM | Gestión del conocimiento",
    page_icon="N",
    layout="wide",
)

st.markdown(
    """
    <style>
      .block-container { max-width: 1180px; padding-top: 2rem; }
      [data-testid="stMetric"] {
        background: #eaf2f8;
        color: #172b4d !important;
        border: 1px solid #cbd9e6;
        padding: 1rem;
        border-radius: 0.75rem;
      }
      [data-testid="stMetric"] [data-testid="stMetricLabel"],
      [data-testid="stMetric"] [data-testid="stMetricValue"],
      [data-testid="stMetric"] [data-testid="stMetricDelta"] {
        color: #172b4d !important;
      }
      div[data-testid="stForm"] {
        border: 1px solid #e8edf3;
        border-radius: 0.75rem;
        padding: 1rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def _cargar_corpus() -> pd.DataFrame:
    return cargar_corpus()


@st.cache_resource(show_spinner="Preparando el recomendador...")
def _cargar_recomendador() -> Recomendador:
    return Recomendador(_cargar_corpus())


@st.cache_resource(show_spinner="Preparando el chatbot...")
def _cargar_chatbot() -> Chatbot:
    return Chatbot(_cargar_corpus())


@st.cache_resource(show_spinner="Cargando el clasificador...")
def _cargar_modelo() -> Pipeline:
    return cargar_clasificador()


def _html_grafo(rol: str) -> str:
    grafo = construir_grafo(_cargar_corpus(), rol=rol)
    with TemporaryDirectory() as temporal:
        salida = guardar_visualizacion(
            grafo,
            Path(temporal) / "grafo.html",
            rol=rol,
        )
        return salida.read_text(encoding="utf-8")


def _mostrar_tabla_documentos(tabla: pd.DataFrame) -> None:
    if tabla.empty:
        st.info("No se encontraron documentos que puedas consultar.")
        return

    columnas = [
        columna
        for columna in (
            "titulo",
            "area_nombre",
            "tipo",
            "clasificacion",
            "similitud",
        )
        if columna in tabla.columns
    ]
    nombres = {
        "titulo": "Documento",
        "area_nombre": "Área",
        "tipo": "Tipo",
        "clasificacion": "Acceso",
        "similitud": "Similitud",
    }
    vista = tabla[columnas].copy()
    vista = vista.rename(columns=nombres)
    if "Similitud" in vista.columns:
        vista["Similitud"] = vista["Similitud"].map(lambda valor: f"{valor:.1%}")
    st.dataframe(vista, hide_index=True, width="stretch")


def _visor_documento(
    id_documento: str,
    permitidos: pd.DataFrame,
    clave: str,
) -> None:
    """Muestra el contenido completo de un documento.

    Solo busca dentro de los documentos permitidos para el rol activo, de modo
    que el visor aplica el mismo control de acceso que el resto de la
    aplicacion: un rol que no puede consultar un documento tampoco puede
    leerlo aqui.
    """
    filas = permitidos[permitidos["id"] == id_documento]
    if filas.empty:
        st.warning(
            "Tu rol no tiene acceso a este documento, por lo que no es "
            "posible mostrar su contenido."
        )
        return

    fila = filas.iloc[0]
    st.caption(
        f"{fila['area_nombre']} \u00b7 {fila['tipo']} \u00b7 "
        f"Acceso {fila['clasificacion']}"
    )
    st.text(fila["texto"])
    st.download_button(
        "Descargar documento",
        data=fila["texto"],
        file_name=f"{id_documento.replace('/', '_')}.txt",
        mime="text/plain",
        key=f"descarga_{clave}",
    )


corpus = _cargar_corpus()
roles = list(ROLES)

with st.sidebar:
    st.title("NovaTech")
    st.caption("Centro de conocimiento")
    rol = st.selectbox(
        "Rol de consulta",
        roles,
        index=roles.index(ROL_PREDETERMINADO),
        format_func=lambda clave: ROLES[clave]["nombre"],
    )
    st.caption(ROLES[rol]["descripcion"])
    st.warning(
        "El selector simula roles para esta demostración; no sustituye "
        "autenticación ni autorización de producción."
    )

if st.session_state.get("rol_activo") != rol:
    st.session_state["rol_activo"] = rol
    for clave in (
        "historial_chat",
        "resultados_clasificacion",
        "resultados_busqueda",
        "resultados_similares",
    ):
        st.session_state.pop(clave, None)

visibles = filtrar_por_rol(corpus, rol)

st.title(" VantageKM - Gestión del conocimiento")
st.caption(
    "Consulta, clasifica y relaciona el conocimiento de NovaTech desde un solo lugar."
)

resumen, clasificador_tab, recomendador_tab, chatbot_tab, grafo_tab = st.tabs(
    ["Resumen", "Clasificador", "Recomendador", "Chatbot", "Grafo"]
)

with resumen:
    st.subheader("Tu repositorio")
    metricas = st.columns(3)
    metricas[0].metric("Documentos disponibles", len(visibles))
    metricas[1].metric("Áreas visibles", visibles["area_nombre"].nunique())
    metricas[2].metric("Tipos documentales", visibles["tipo"].nunique())

    st.markdown("#### Documentos que puedes consultar")
    listado = visibles[
        ["titulo", "area_nombre", "tipo", "clasificacion"]
    ].sort_values(["area_nombre", "titulo"])
    _mostrar_tabla_documentos(listado)

    st.divider()
    st.markdown("#### Leer un documento")
    if visibles.empty:
        st.info("Tu rol no tiene documentos disponibles para leer.")
    else:
        indice_visibles = visibles.set_index("id")
        documento_elegido = st.selectbox(
            "Elige un documento",
            indice_visibles.index.tolist(),
            format_func=lambda id_doc: (
                f"{indice_visibles.loc[id_doc, 'titulo']} \u00b7 "
                f"{indice_visibles.loc[id_doc, 'area_nombre']}"
            ),
            key="documento_resumen",
        )
        _visor_documento(documento_elegido, visibles, "resumen")

with clasificador_tab:
    st.subheader("Clasificación de documentos nuevos")
    if rol != "direccion":
        st.info(
            "Los documentos pendientes aún no tienen área ni nivel de acceso. "
            "Solo Dirección puede procesarlos hasta que se les asigne su clasificación."
        )
    else:
        st.write(
            "El modelo predice el área más probable para cada documento pendiente."
        )
        with st.form("form_clasificar"):
            ejecutar_clasificacion = st.form_submit_button(
                "Clasificar documentos pendientes",
                type="primary",
            )

        if ejecutar_clasificacion:
            nuevos = cargar_nuevos()
            if nuevos.empty:
                st.session_state["resultados_clasificacion"] = pd.DataFrame()
            else:
                modelo = _cargar_modelo()
                predicciones = clasificar_textos(
                    nuevos["texto"].tolist(),
                    clasificador=modelo,
                )
                st.session_state["resultados_clasificacion"] = pd.concat(
                    [nuevos[["archivo"]], predicciones],
                    axis=1,
                )

        resultados = st.session_state.get("resultados_clasificacion")
        if resultados is not None:
            if resultados.empty:
                st.info("No hay documentos pendientes por clasificar.")
            else:
                vista = resultados[
                    ["archivo", "area_nombre", "confianza", "segunda_opcion"]
                ].rename(
                    columns={
                        "archivo": "Archivo",
                        "area_nombre": "Área sugerida",
                        "confianza": "Confianza",
                        "segunda_opcion": "Segunda opción",
                    }
                )
                vista["Confianza"] = vista["Confianza"] * 100
                st.dataframe(
                    vista,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Confianza": st.column_config.ProgressColumn(
                            "Confianza",
                            format="%.0f%%",
                            min_value=0,
                            max_value=100,
                        )
                    },
                )
                st.caption(
                    "La predicción propone un área; no asigna automáticamente "
                    "un nivel de confidencialidad ni publica el documento."
                )

        st.divider()
        st.markdown("#### Clasificar un documento nuevo")
        st.write(
            "Sube un archivo .txt o pega el texto de un documento y el modelo "
            "propondrá el área a la que pertenece."
        )

        with st.form("form_documento_nuevo"):
            archivo_subido = st.file_uploader(
                "Archivo .txt",
                type=["txt"],
                accept_multiple_files=False,
            )
            texto_pegado = st.text_area(
                "O pega el texto aquí",
                height=180,
                placeholder=(
                    "Ej. Procedimiento para atender un ticket de prioridad alta..."
                ),
            )
            clasificar_nuevo = st.form_submit_button(
                "Clasificar este documento",
                type="primary",
            )

        if clasificar_nuevo:
            if archivo_subido is not None:
                texto_nuevo = archivo_subido.getvalue().decode(
                    "utf-8", errors="replace"
                )
            else:
                texto_nuevo = texto_pegado
            texto_nuevo = texto_nuevo.strip()

            if len(texto_nuevo) < 80:
                st.warning(
                    "El texto es demasiado corto para clasificarlo con sentido. "
                    "Pega al menos un párrafo completo."
                )
                st.session_state.pop("resultado_documento_nuevo", None)
            else:
                prediccion = clasificar_textos(
                    [texto_nuevo],
                    clasificador=_cargar_modelo(),
                ).iloc[0]
                st.session_state["resultado_documento_nuevo"] = {
                    "area": prediccion["area_nombre"],
                    "confianza": float(prediccion["confianza"]),
                    "segunda": prediccion["segunda_opcion"],
                }

        resultado_nuevo = st.session_state.get("resultado_documento_nuevo")
        if resultado_nuevo:
            columnas_nuevo = st.columns(3)
            columnas_nuevo[0].metric("Área sugerida", resultado_nuevo["area"])
            columnas_nuevo[1].metric(
                "Confianza", f"{resultado_nuevo['confianza']:.0%}"
            )
            columnas_nuevo[2].metric(
                "Segunda opción", resultado_nuevo["segunda"]
            )
            st.caption(
                "El documento no se guarda en el repositorio. El corpus es la "
                "base de todas las métricas del sistema, así que agregarle "
                "documentos desde la interfaz haría que dejaran de ser "
                "reproducibles. Guardarlo requeriría una base de datos."
            )


with recomendador_tab:
    st.subheader("Encuentra conocimiento relacionado")
    recomendador = None

    with st.form("form_busqueda"):
        consulta = st.text_input(
            "Buscar por tema o pregunta",
            placeholder="Ej. ¿Cómo se atiende un error de timbrado?",
        )
        cantidad = st.slider("Resultados", min_value=1, max_value=10, value=5)
        buscar = st.form_submit_button("Buscar", type="primary")

    if buscar:
        if not consulta.strip():
            st.warning("Escribe un tema o una pregunta para buscar.")
            st.session_state.pop("resultados_busqueda", None)
        else:
            recomendador = _cargar_recomendador()
            st.session_state["resultados_busqueda"] = recomendador.buscar(
                consulta,
                k=cantidad,
                rol=rol,
            )

    resultados_busqueda = st.session_state.get("resultados_busqueda")
    if resultados_busqueda is not None:
        _mostrar_tabla_documentos(resultados_busqueda)

    st.divider()
    st.markdown("#### Documentos similares")
    if len(visibles) < 2:
        st.info("No hay suficientes documentos visibles para generar similitudes.")
    else:
        filas_visibles = visibles.set_index("id")
        opciones = filas_visibles.index.tolist()
        with st.form("form_similares"):
            seleccionado = st.selectbox(
                "Documento de referencia",
                opciones,
                format_func=lambda id_doc: (
                    f"{filas_visibles.loc[id_doc, 'titulo']} · "
                    f"{filas_visibles.loc[id_doc, 'area_nombre']}"
                ),
            )
            comparar = st.form_submit_button("Ver similares")

        if comparar:
            recomendador = recomendador or _cargar_recomendador()
            st.session_state["resultados_similares"] = recomendador.similares(
                seleccionado,
                k=cantidad,
                rol=rol,
            )

        resultados_similares = st.session_state.get("resultados_similares")
        if resultados_similares is not None:
            _mostrar_tabla_documentos(resultados_similares)

with chatbot_tab:
    st.subheader("Pregunta al asistente")
    with st.form("form_chatbot", clear_on_submit=True):
        pregunta = st.text_input(
            "Tu pregunta",
            placeholder="Ej. ¿Cuántos días de vacaciones me corresponden?",
        )
        preguntar = st.form_submit_button("Enviar", type="primary")

    if preguntar:
        if not pregunta.strip():
            st.warning("Escribe una pregunta para continuar.")
        else:
            with st.spinner("Consultando documentos permitidos..."):
                resultado = _cargar_chatbot().responder(pregunta, rol=rol)
            st.session_state.setdefault("historial_chat", []).append(
                {"pregunta": pregunta, "resultado": resultado}
            )

    for indice_turno, turno in enumerate(
        st.session_state.get("historial_chat", [])
    ):
        with st.chat_message("user"):
            st.write(turno["pregunta"])
        with st.chat_message("assistant"):
            resultado = turno["resultado"]
            st.write(resultado["respuesta"])
            if resultado.get("destacado"):
                st.caption(f"Fragmento destacado: {resultado['destacado']}")
            fuentes = resultado.get("fuentes", pd.DataFrame())
            if not fuentes.empty:
                st.markdown("**Fuentes consultadas**")
                _mostrar_tabla_documentos(fuentes)
                for fuente in fuentes.itertuples():
                    with st.expander(
                        f"Leer el documento: {fuente.titulo}"
                    ):
                        _visor_documento(
                            fuente.id_documento,
                            visibles,
                            f"chat_{indice_turno}_{fuente.id_documento}",
                        )
            relacionados = resultado.get("relacionados", pd.DataFrame())
            if not relacionados.empty:
                st.markdown("**También te puede interesar**")
                _mostrar_tabla_documentos(relacionados)

with grafo_tab:
    st.subheader("Explora las relaciones")
    st.caption(
        "El grafo incluye solo documentos visibles para el rol seleccionado. "
        "Selecciona un nodo para resaltar sus relaciones."
    )
    st.iframe(
        _html_grafo(rol),
        height=940,
        alt=f"Grafo de conocimiento para {ROLES[rol]['nombre']}",
    )
