"""Construye y publica una vista interactiva del grafo de conocimiento."""

import argparse
import html
import importlib
import re
import webbrowser
from pathlib import Path

import networkx as nx
import pandas as pd


def Network(*args, **kwargs):
    """Carga PyVis de forma diferida para no bloquear otros usos del módulo."""
    try:
        modulo_pyvis = importlib.import_module("pyvis.network")
    except ImportError as exc:
        raise RuntimeError(
            "PyVis no está instalado. Instálalo con 'python -m pip install pyvis'."
        ) from exc
    return modulo_pyvis.Network(*args, **kwargs)

if __package__:
    from .corpus import (
        ROL_PREDETERMINADO,
        ROLES,
        cargar_corpus,
        documentos_visibles,
        limpiar_texto,
    )
else:
    from corpus import (
        ROL_PREDETERMINADO,
        ROLES,
        cargar_corpus,
        documentos_visibles,
        limpiar_texto,
    )

BASE_DIR = Path(__file__).resolve().parent.parent
SALIDA_DEFAULT = BASE_DIR / "evidencias" / "grafo_conocimiento.html"

COLORES = {
    "Área": "#2563eb",
    "Tipo": "#7c3aed",
    "Clasificación": "#ea580c",
    "Documento": "#0f766e",
    "Concepto": "#ca8a04",
}

CONCEPTOS: dict[str, tuple[str, tuple[str, ...]]] = {
    "facturacion": (
        "Facturación y CFDI",
        ("factura", "facturas", "facturación", "cfdi", "timbrado", "timbrar"),
    ),
    "tickets": (
        "Tickets y atención de soporte",
        ("ticket", "tickets", "escalamiento de tickets", "mesa de ayuda"),
    ),
    "clientes": (
        "Atención a clientes",
        ("cliente", "clientes", "satisfacción del cliente", "servicio al cliente"),
    ),
    "proyectos_agiles": (
        "Proyectos ágiles",
        ("scrum", "sprint", "sprints", "backlog", "historia de usuario"),
    ),
    "riesgos": (
        "Gestión de riesgos",
        ("riesgo", "riesgos", "matriz de riesgos"),
    ),
    "gestion_proyectos": (
        "Gestión de proyectos",
        ("cronograma", "hito", "hitos", "entregable", "entregables"),
    ),
    "accesos": (
        "Accesos y credenciales",
        (
            "control de acceso",
            "control de accesos",
            "credencial",
            "credenciales",
            "contraseña",
            "contraseñas",
            "permisos",
        ),
    ),
    "incidentes": (
        "Incidentes y vulnerabilidades",
        ("incidente", "incidentes", "phishing", "vulnerabilidad", "vulnerabilidades"),
    ),
    "continuidad": (
        "Respaldos y continuidad",
        ("respaldo", "respaldos", "continuidad del negocio", "recuperación"),
    ),
    "desarrollo": (
        "Desarrollo de software",
        ("código fuente", "repositorio", "pipeline", "despliegue", "software"),
    ),
    "pruebas": (
        "Pruebas y calidad",
        ("prueba", "pruebas", "pruebas unitarias", "calidad"),
    ),
    "bases_datos": (
        "Bases de datos",
        ("base de datos", "bases de datos", "consulta sql"),
    ),
    "api": (
        "API e integraciones",
        ("api", "endpoint", "integración", "integraciones", "webhook"),
    ),
    "vacaciones_prestaciones": (
        "Vacaciones y prestaciones",
        ("vacaciones", "prima vacacional", "prestaciones", "aguinaldo", "home office"),
    ),
    "capacitacion_desempeno": (
        "Capacitación y desempeño",
        ("capacitación", "desempeño", "competencias", "certificación técnica"),
    ),
    "reclutamiento_induccion": (
        "Reclutamiento e inducción",
        ("reclutamiento", "candidato", "candidatos", "inducción", "vacante"),
    ),
    "documentacion": (
        "Documentación y conocimiento",
        (
            "documentación",
            "manual",
            "base de conocimiento",
            "lecciones aprendidas",
            "preguntas frecuentes",
        ),
    ),
}


def _nodo(
    grafo: nx.Graph, identificador: str, etiqueta: str, tipo: str, detalle: str
) -> None:
    grafo.add_node(
        identificador,
        label=etiqueta,
        title=f"<b>{html.escape(tipo)}</b><br>{html.escape(detalle)}",
        kind=tipo,
        color=COLORES[tipo],
        group=tipo,
        shape="dot" if tipo in {"Documento", "Concepto"} else "box",
        size=24 if tipo in {"Área", "Tipo", "Clasificación"} else 18,
    )


def _relacion(grafo: nx.Graph, origen: str, destino: str, nombre: str) -> None:
    grafo.add_edge(
        origen,
        destino,
        title=html.escape(nombre),
        color="#94a3b8",
        width=1,
    )


def _conceptos_del_texto(texto: str) -> list[str]:
    texto_limpio = f" {limpiar_texto(texto)} "
    encontrados = []
    for identificador, (_, aliases) in CONCEPTOS.items():
        if any(f" {limpiar_texto(alias)} " in texto_limpio for alias in aliases):
            encontrados.append(identificador)
    return encontrados


def construir_grafo(
    corpus: pd.DataFrame | None = None, rol: str = ROL_PREDETERMINADO
) -> nx.DiGraph:
    """Crea un grafo de documentos visibles para el rol indicado."""
    if rol not in ROLES:
        raise ValueError(f"Rol desconocido: {rol}")

    corpus = corpus if corpus is not None else cargar_corpus()
    visibles = documentos_visibles(corpus, rol)
    grafo = nx.DiGraph()

    for _, documento in corpus.loc[visibles].iterrows():
        id_documento = f"documento:{documento['id']}"
        titulo = str(documento["titulo"])
        area = str(documento["area"])
        area_nombre = str(documento["area_nombre"])
        tipo = str(documento["tipo"])
        clasificacion = str(documento["clasificacion"])

        id_area = f"area:{area}"
        _nodo(grafo, id_area, area_nombre, "Área", area_nombre)
        _nodo(
            grafo,
            f"tipo:{tipo}",
            tipo,
            "Tipo",
            f"Tipo documental: {tipo}",
        )
        _nodo(
            grafo,
            f"clasificacion:{clasificacion}",
            clasificacion,
            "Clasificación",
            f"Nivel de confidencialidad: {clasificacion}",
        )
        _nodo(
            grafo,
            id_documento,
            titulo,
            "Documento",
            (
                f"{titulo} | Área: {area_nombre} | Tipo: {tipo} | "
                f"Clasificación: {clasificacion}"
            ),
        )
        _relacion(grafo, id_documento, id_area, "pertenece al área")
        _relacion(grafo, id_documento, f"tipo:{tipo}", "tiene tipo documental")
        _relacion(
            grafo,
            id_documento,
            f"clasificacion:{clasificacion}",
            "tiene clasificación",
        )

        for concepto in _conceptos_del_texto(str(documento["texto"])):
            etiqueta, _ = CONCEPTOS[concepto]
            id_concepto = f"concepto:{concepto}"
            _nodo(grafo, id_concepto, etiqueta, "Concepto", etiqueta)
            _relacion(grafo, id_documento, id_concepto, "trata sobre")

    return grafo


def guardar_visualizacion(
    grafo: nx.Graph,
    salida: Path = SALIDA_DEFAULT,
    abrir: bool = False,
    rol: str = ROL_PREDETERMINADO,
) -> Path:
    """Exporta el grafo a un HTML interactivo e independiente."""
    salida.parent.mkdir(parents=True, exist_ok=True)
    visualizacion = Network(
        height="720px",
        width="100%",
        bgcolor="#ffffff",
        font_color="#1f2937",
        directed=True,
        cdn_resources="in_line",
    )
    visualizacion.heading = ""
    visualizacion.neighborhood_highlight = True
    visualizacion.from_nx(grafo)
    for nodo in visualizacion.nodes:
        atributos = grafo.nodes[nodo["id"]]
        tipo = atributos["kind"]
        nodo.update(
            label=atributos["label"],
            kind=tipo,
            group=tipo,
            color=COLORES[tipo],
        )
    visualizacion.set_options(
        """
        {
          "interaction": {
            "hover": true,
            "navigationButtons": true,
            "multiselect": true,
            "tooltipDelay": 150
          },
          "physics": {
            "barnesHut": {
              "gravitationalConstant": -4500,
              "centralGravity": 0.25,
              "springLength": 150,
              "springConstant": 0.04,
              "damping": 0.12
            },
            "stabilization": {"iterations": 250}
          }
        }
        """
    )

    documento_html = visualizacion.generate_html(notebook=False)
    documento_html = re.sub(
        r"<center>\s*<h1></h1>\s*</center>",
        "",
        documento_html,
    )
    titulo = html.escape(f"Grafo de conocimiento — {ROLES[rol]['nombre']}")
    leyenda = " ".join(
        (
            '<span style="display:inline-flex;align-items:center;gap:6px;'
            'margin:0 12px 6px 0;">'
            f'<span style="width:12px;height:12px;border-radius:50%;'
            f'background:{color};display:inline-block;"></span>'
            f"{html.escape(tipo)}</span>"
        )
        for tipo, color in COLORES.items()
    )
    cabecera = (
        '<header style="font-family:Arial,sans-serif;text-align:center;'
        'padding:12px 16px 4px;">'
        f"<h1>{titulo}</h1>"
        "<p>Haz clic en un nodo para resaltar sus relaciones; pasa el puntero "
        "para ver detalles. Arrastra para mover y usa la rueda para acercar.</p>"
        f'<div aria-label="Leyenda" style="display:flex;flex-wrap:wrap;'
        f'justify-content:center;">{leyenda}</div></header>'
    )
    marcador_body = "<body>"
    if marcador_body not in documento_html:
        raise RuntimeError("La plantilla de PyVis no contiene el inicio del cuerpo HTML.")
    documento_html = documento_html.replace(
        marcador_body,
        f"{marcador_body}{cabecera}",
        1,
    )
    salida.write_text(documento_html, encoding="utf-8")
    if abrir:
        webbrowser.open(salida.resolve().as_uri())
    return salida


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera una visualización interactiva del grafo de conocimiento."
    )
    parser.add_argument(
        "--rol",
        choices=sorted(ROLES),
        default=ROL_PREDETERMINADO,
        help="Muestra solo los documentos que este rol puede consultar.",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=SALIDA_DEFAULT,
        help=f"Ruta del HTML generado (por defecto: {SALIDA_DEFAULT}).",
    )
    parser.add_argument(
        "--abrir",
        action="store_true",
        help="Abre el HTML en el navegador al terminar.",
    )
    argumentos = parser.parse_args()

    grafo = construir_grafo(rol=argumentos.rol)
    salida = guardar_visualizacion(
        grafo, argumentos.salida, argumentos.abrir, rol=argumentos.rol
    )
    documentos = sum(
        atributos["kind"] == "Documento"
        for _, atributos in grafo.nodes(data=True)
    )
    conceptos = sum(
        atributos["kind"] == "Concepto"
        for _, atributos in grafo.nodes(data=True)
    )
    print(
        f"Grafo generado para {ROLES[argumentos.rol]['nombre']}: "
        f"{documentos} documentos, {conceptos} conceptos, "
        f"{grafo.number_of_nodes()} nodos y {grafo.number_of_edges()} relaciones."
    )
    print(f"Visualización: {salida}")


if __name__ == "__main__":
    main()
