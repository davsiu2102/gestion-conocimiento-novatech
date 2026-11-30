"""
Carga del corpus documental de NovaTech y limpieza de texto.

Este modulo es la base comun de los cuatro componentes del sistema: el
clasificador, el recomendador, el chatbot y el grafo de conocimiento leen el
corpus desde aqui, de modo que todos trabajen sobre los mismos documentos y la
misma limpieza de texto.
"""

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import pandas as pd
from nltk.stem import SnowballStemmer
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CORPUS_DIR = DATA_DIR / "corpus"
NUEVOS_DIR = DATA_DIR / "nuevos"
MODELO_PATH = BASE_DIR / "modelos" / "clasificador.joblib"

# Nombre legible de cada area de conocimiento. La llave es el nombre de la
# carpeta y la etiqueta que aprende el clasificador.
AREAS: dict[str, str] = {
    "recursos_humanos": "Recursos Humanos",
    "desarrollo_software": "Desarrollo de Software",
    "seguridad_informacion": "Seguridad de la Información",
    "soporte_clientes": "Soporte a Clientes",
    "gestion_proyectos": "Gestión de Proyectos",
}

# Titulo legible de cada documento, para mostrarlo en la interfaz, en las
# respuestas del chatbot y en el grafo.
TITULOS: dict[str, str] = {
    "politica_vacaciones": "Política de vacaciones",
    "politica_home_office": "Política de home office",
    "manual_induccion": "Manual de inducción",
    "plan_capacitacion": "Plan anual de capacitación",
    "evaluacion_desempeno": "Evaluación del desempeño",
    "reclutamiento_seleccion": "Reclutamiento y selección",
    "prestaciones": "Prestaciones del colaborador",
    "codigo_conducta": "Código de conducta",
    "clima_laboral": "Encuesta de clima laboral",
    "estandares_codigo": "Estándares de código fuente",
    "documentacion_api_facturacion": "Documentación de la API de facturación",
    "arquitectura_plataforma": "Arquitectura de la plataforma SaaS",
    "manual_despliegue_cicd": "Manual de despliegue CI/CD",
    "estrategia_pruebas": "Estrategia de pruebas",
    "control_versiones": "Guía de control de versiones",
    "base_datos": "Diseño de base de datos",
    "aplicacion_movil": "Desarrollo de aplicaciones móviles",
    "deuda_tecnica": "Registro de deuda técnica",
    "politica_contrasenas": "Política de contraseñas",
    "respuesta_incidentes": "Respuesta a incidentes de seguridad",
    "politica_respaldos": "Política de respaldos",
    "control_accesos": "Política de control de accesos",
    "auditoria_seguridad": "Informe de auditoría de seguridad",
    "phishing": "Alerta de phishing",
    "cifrado_datos": "Estándar de cifrado de datos",
    "continuidad_negocio": "Plan de continuidad del negocio",
    "gestion_vulnerabilidades": "Gestión de vulnerabilidades",
    "procedimiento_tickets": "Procedimiento de atención de tickets",
    "acuerdo_sla": "Acuerdo de nivel de servicio (SLA)",
    "preguntas_frecuentes": "Preguntas frecuentes de clientes",
    "manual_usuario_plataforma": "Manual de usuario de la plataforma",
    "articulo_error_timbrado": "Error al timbrar factura",
    "escalamiento_tickets": "Matriz de escalamiento de tickets",
    "encuesta_satisfaccion": "Encuesta de satisfacción del cliente",
    "guion_atencion_telefonica": "Guion de atención telefónica",
    "reporte_tickets_mensual": "Reporte mensual de soporte",
    "metodologia_scrum": "Metodología Scrum",
    "acta_constitucion_proyecto": "Acta de constitución del proyecto",
    "reporte_avance": "Reporte de avance del proyecto",
    "minuta_reunion": "Minuta de reunión de seguimiento",
    "lecciones_aprendidas": "Reporte de lecciones aprendidas",
    "matriz_riesgos": "Matriz de riesgos del proyecto",
    "cronograma_proyecto": "Cronograma del proyecto",
    "retrospectiva_sprint": "Retrospectiva del sprint",
    "cierre_proyecto": "Acta de cierre del proyecto",
}

# Tipo de documento segun la ontologia (clase TipoDocumento). Se usa en el
# grafo de conocimiento y como filtro en la interfaz.
TIPOS: dict[str, str] = {
    "politica_vacaciones": "Politica",
    "politica_home_office": "Politica",
    "manual_induccion": "Manual",
    "plan_capacitacion": "Plan",
    "evaluacion_desempeno": "Procedimiento",
    "reclutamiento_seleccion": "Procedimiento",
    "prestaciones": "Politica",
    "codigo_conducta": "Politica",
    "clima_laboral": "Reporte",
    "estandares_codigo": "DocumentacionTecnica",
    "documentacion_api_facturacion": "DocumentacionTecnica",
    "arquitectura_plataforma": "DocumentacionTecnica",
    "manual_despliegue_cicd": "Manual",
    "estrategia_pruebas": "Plan",
    "control_versiones": "Manual",
    "base_datos": "DocumentacionTecnica",
    "aplicacion_movil": "DocumentacionTecnica",
    "deuda_tecnica": "Reporte",
    "politica_contrasenas": "Politica",
    "respuesta_incidentes": "Procedimiento",
    "politica_respaldos": "Politica",
    "control_accesos": "Politica",
    "auditoria_seguridad": "Reporte",
    "phishing": "Reporte",
    "cifrado_datos": "Politica",
    "continuidad_negocio": "Plan",
    "gestion_vulnerabilidades": "Procedimiento",
    "procedimiento_tickets": "Procedimiento",
    "acuerdo_sla": "Politica",
    "preguntas_frecuentes": "Manual",
    "manual_usuario_plataforma": "Manual",
    "articulo_error_timbrado": "DocumentacionTecnica",
    "escalamiento_tickets": "Procedimiento",
    "encuesta_satisfaccion": "Procedimiento",
    "guion_atencion_telefonica": "Procedimiento",
    "reporte_tickets_mensual": "Reporte",
    "metodologia_scrum": "Procedimiento",
    "acta_constitucion_proyecto": "Acta",
    "reporte_avance": "Reporte",
    "minuta_reunion": "Acta",
    "lecciones_aprendidas": "Reporte",
    "matriz_riesgos": "Plan",
    "cronograma_proyecto": "Plan",
    "retrospectiva_sprint": "Acta",
    "cierre_proyecto": "Acta",
}

# Palabras vacias del espanol: aportan poco para distinguir un area de otra.
# Es la misma lista que se uso en el avance de proyecto. Se probaron listas mas
# amplias y la exactitud bajo, asi que se conservo esta.
STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "al", "algo", "algunas", "algunos", "ante", "como", "con",
        "contra", "cual", "cuando", "de", "del", "desde", "donde", "dos",
        "el", "ella", "ellas", "ellos", "en", "entre", "era", "es", "esta",
        "este", "esto", "fue", "ha", "hasta", "hay", "la", "las", "lo",
        "los", "mas", "me", "mi", "muy", "no", "o", "para", "pero", "por",
        "porque", "que", "se", "sin", "sobre", "su", "sus", "tambien", "te",
        "tiene", "un", "una", "uno", "unos", "y", "ya",
    }
)


# Palabras propias de una pregunta. Se quitan ademas de las anteriores porque
# un interrogativo no dice nada del tema: sin esto, "¿quién ganó el mundial?"
# empata con "quién aprueba los entregables" y el chatbot responde cualquier
# cosa en lugar de admitir que no sabe.
PALABRAS_PREGUNTA: frozenset[str] = frozenset(
    {
        "que", "quien", "quienes", "cual", "cuales", "cuanto", "cuanta",
        "cuantos", "cuantas", "como", "donde", "cuando", "porque",
        "es", "son", "esta", "estan", "hay", "ser", "estar", "haber",
        "debo", "debe", "deben", "debemos", "puedo", "puede", "pueden",
        "podemos", "hago", "hace", "hacer", "hacen", "dan", "da", "dar",
        "tengo", "tiene", "tienen", "tener", "necesito", "necesita",
        "quiero", "saber", "dime", "dame", "cuentame", "explica",
        "explicame", "pasa", "pasar", "sirve", "toca", "tocan", "llevo",
        "recibo", "mi", "mis", "me", "yo",
    }
)

_stemmer = SnowballStemmer("spanish")


@lru_cache(maxsize=100_000)
def raiz(palabra: str) -> str:
    """Raiz de una palabra en espanol (stemming de Snowball).

    Sirve para que "cancelo", "cancelar" y "cancelacion" se reconozcan como la
    misma palabra. Sin esto, una pregunta escrita con otra conjugacion no
    encuentra el documento que si la responde.
    """
    return _stemmer.stem(palabra)


def limpiar_texto(texto: str) -> str:
    """Pasa el texto a minusculas, quita acentos y deja solo letras y espacios.

    Se eliminan los digitos a proposito: en el corpus los numeros estan
    escritos con letra ("doce dias"), de modo que se conserven como palabras.
    """
    texto = texto.lower()
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z\s]", " ", texto)).strip()


def normalizar(texto: str) -> str:
    """Limpia el texto y reduce cada palabra a su raiz."""
    return " ".join(raiz(palabra) for palabra in limpiar_texto(texto).split())


# Las palabras vacias se guardan ya convertidas a raiz, porque el vectorizador
# las compara despues de aplicar el preprocesamiento.
PALABRAS_VACIAS: tuple[str, ...] = tuple(
    sorted({raiz(palabra) for palabra in STOPWORDS | PALABRAS_PREGUNTA})
)


def construir_vectorizador() -> TfidfVectorizer:
    """Vectorizador TF-IDF compartido por todos los componentes del sistema.

    Se usa el mismo en el clasificador, el recomendador y el chatbot para que
    los tres midan los textos de la misma forma. TF-IDF da mas peso a una
    palabra que aparece mucho en un documento y poco en los demas: "timbrado"
    distingue, "NovaTech" no, porque esta en los cuarenta y cinco.
    """
    return TfidfVectorizer(
        preprocessor=normalizar,
        stop_words=list(PALABRAS_VACIAS),
        ngram_range=(1, 1),
        sublinear_tf=True,
    )


def titulo_de(nombre_archivo: str) -> str:
    """Devuelve el titulo legible de un documento a partir de su nombre."""
    clave = Path(nombre_archivo).stem
    return TITULOS.get(clave, clave.replace("_", " ").capitalize())


def tipo_de(nombre_archivo: str) -> str:
    """Devuelve el tipo de documento (clase TipoDocumento de la ontologia)."""
    return TIPOS.get(Path(nombre_archivo).stem, "Documento")


# ---------------------------------------------------------------------------
# Clasificacion de la informacion y control de acceso
# ---------------------------------------------------------------------------
# Cada documento lleva un nivel de confidencialidad. La regla la toma la propia
# Politica de control de accesos de NovaTech: cada usuario recibe solo los
# permisos minimos necesarios para su puesto.
#
#   Publica      lo que NovaTech entrega a sus clientes.
#   Interna      cualquier colaborador de NovaTech.
#   Confidencial solo los roles que trabajan en el area del documento.
CLASIFICACION: dict[str, str] = {
    # Recursos Humanos
    "politica_vacaciones": "Interna",
    "politica_home_office": "Interna",
    "manual_induccion": "Interna",
    "plan_capacitacion": "Interna",
    "evaluacion_desempeno": "Interna",
    "reclutamiento_seleccion": "Interna",
    "prestaciones": "Interna",
    "codigo_conducta": "Interna",
    "clima_laboral": "Confidencial",
    # Desarrollo de Software
    "estandares_codigo": "Interna",
    "documentacion_api_facturacion": "Pública",
    "arquitectura_plataforma": "Confidencial",
    "manual_despliegue_cicd": "Interna",
    "estrategia_pruebas": "Interna",
    "control_versiones": "Interna",
    "base_datos": "Confidencial",
    "aplicacion_movil": "Interna",
    "deuda_tecnica": "Confidencial",
    # Seguridad de la Informacion
    "politica_contrasenas": "Interna",
    "respuesta_incidentes": "Interna",
    "politica_respaldos": "Confidencial",
    "control_accesos": "Interna",
    "auditoria_seguridad": "Confidencial",
    "phishing": "Interna",
    "cifrado_datos": "Confidencial",
    "continuidad_negocio": "Confidencial",
    "gestion_vulnerabilidades": "Confidencial",
    # Soporte a Clientes
    "procedimiento_tickets": "Interna",
    "acuerdo_sla": "Pública",
    "preguntas_frecuentes": "Pública",
    "manual_usuario_plataforma": "Pública",
    "articulo_error_timbrado": "Interna",
    "escalamiento_tickets": "Interna",
    "encuesta_satisfaccion": "Interna",
    "guion_atencion_telefonica": "Interna",
    "reporte_tickets_mensual": "Confidencial",
    # Gestion de Proyectos
    "metodologia_scrum": "Interna",
    "acta_constitucion_proyecto": "Confidencial",
    "reporte_avance": "Confidencial",
    "minuta_reunion": "Confidencial",
    "lecciones_aprendidas": "Interna",
    "matriz_riesgos": "Confidencial",
    "cronograma_proyecto": "Confidencial",
    "retrospectiva_sprint": "Interna",
    "cierre_proyecto": "Confidencial",
}

# Roles del sistema. Los cinco primeros son los individuos de la clase Rol de
# la ontologia; Cliente externo y Direccion se agregaron para cubrir los
# extremos del control de acceso.
ROLES: dict[str, dict] = {
    "cliente_externo": {
        "nombre": "Cliente externo",
        "descripcion": "Cliente de la plataforma. Solo ve documentación pública.",
        "ve_interna": False,
        "areas_confidenciales": frozenset(),
    },
    "colaborador": {
        "nombre": "Colaborador",
        "descripcion": "Cualquier persona de NovaTech, sin acceso confidencial.",
        "ve_interna": True,
        "areas_confidenciales": frozenset(),
    },
    "especialista_rh": {
        "nombre": "Especialista de RH",
        "descripcion": "Trabaja en Recursos Humanos.",
        "ve_interna": True,
        "areas_confidenciales": frozenset({"recursos_humanos"}),
    },
    "desarrollador": {
        "nombre": "Desarrollador",
        "descripcion": "Trabaja en Desarrollo de Software.",
        "ve_interna": True,
        "areas_confidenciales": frozenset({"desarrollo_software"}),
    },
    "analista_seguridad": {
        "nombre": "Analista de seguridad",
        "descripcion": "Trabaja en Seguridad de la Información.",
        "ve_interna": True,
        "areas_confidenciales": frozenset({"seguridad_informacion"}),
    },
    "agente_soporte": {
        "nombre": "Agente de soporte",
        "descripcion": "Trabaja en Soporte a Clientes.",
        "ve_interna": True,
        "areas_confidenciales": frozenset({"soporte_clientes"}),
    },
    "lider_proyecto": {
        "nombre": "Líder de proyecto",
        "descripcion": "Trabaja en Gestión de Proyectos.",
        "ve_interna": True,
        "areas_confidenciales": frozenset({"gestion_proyectos"}),
    },
    "direccion": {
        "nombre": "Dirección",
        "descripcion": "Acceso a todo el repositorio.",
        "ve_interna": True,
        "areas_confidenciales": frozenset(AREAS),
    },
}

ROL_PREDETERMINADO = "colaborador"


def clasificacion_de(nombre_archivo: str) -> str:
    """Nivel de confidencialidad de un documento."""
    return CLASIFICACION.get(Path(nombre_archivo).stem, "Interna")


def puede_ver(rol: str, clasificacion: str, area: str) -> bool:
    """Indica si un rol tiene permitido consultar un documento."""
    permisos = ROLES.get(rol, ROLES[ROL_PREDETERMINADO])
    if clasificacion == "Pública":
        return True
    if clasificacion == "Interna":
        return bool(permisos["ve_interna"])
    return area in permisos["areas_confidenciales"]


def documentos_visibles(corpus: pd.DataFrame, rol: str) -> pd.Series:
    """Serie booleana: que documentos del corpus puede consultar un rol."""
    return corpus.apply(
        lambda fila: puede_ver(rol, fila["clasificacion"], fila["area"]), axis=1
    )


def filtrar_por_rol(corpus: pd.DataFrame, rol: str) -> pd.DataFrame:
    """Subconjunto del corpus que un rol tiene permitido consultar."""
    return corpus[documentos_visibles(corpus, rol)].reset_index(drop=True)


def resumen_acceso(corpus: pd.DataFrame | None = None) -> pd.DataFrame:
    """Cuantos documentos ve cada rol, para la evidencia del control de acceso."""
    corpus = corpus if corpus is not None else cargar_corpus()
    filas = []
    for clave, permisos in ROLES.items():
        visibles = documentos_visibles(corpus, clave)
        filas.append(
            {
                "Rol": permisos["nombre"],
                "Documentos visibles": int(visibles.sum()),
                "Documentos ocultos": int((~visibles).sum()),
            }
        )
    return pd.DataFrame(filas)


def cargar_corpus(directorio: Path | None = None) -> pd.DataFrame:
    """Carga los 45 documentos etiquetados.

    Devuelve un DataFrame con las columnas: id, archivo, titulo, area,
    area_nombre, tipo, clasificacion y texto.
    """
    directorio = directorio or CORPUS_DIR
    if not directorio.is_dir():
        raise FileNotFoundError(
            f"No existe {directorio}. Ejecuta primero: python src/crear_datos.py"
        )

    registros = []
    for carpeta in sorted(p for p in directorio.iterdir() if p.is_dir()):
        for ruta in sorted(carpeta.glob("*.txt")):
            registros.append(
                {
                    "id": f"{carpeta.name}/{ruta.stem}",
                    "archivo": ruta.name,
                    "titulo": titulo_de(ruta.name),
                    "area": carpeta.name,
                    "area_nombre": AREAS.get(carpeta.name, carpeta.name),
                    "tipo": tipo_de(ruta.name),
                    "clasificacion": clasificacion_de(ruta.name),
                    "texto": ruta.read_text(encoding="utf-8").strip(),
                }
            )

    if not registros:
        raise ValueError(f"No se encontraron documentos .txt en {directorio}.")
    return pd.DataFrame(registros)


def cargar_nuevos(directorio: Path | None = None) -> pd.DataFrame:
    """Carga los documentos sin etiqueta que el clasificador debe archivar."""
    directorio = directorio or NUEVOS_DIR
    if not directorio.is_dir():
        return pd.DataFrame(columns=["archivo", "texto"])

    registros = [
        {"archivo": ruta.name, "texto": ruta.read_text(encoding="utf-8").strip()}
        for ruta in sorted(directorio.glob("*.txt"))
    ]
    return pd.DataFrame(registros)


def resumen_corpus(corpus: pd.DataFrame | None = None) -> pd.DataFrame:
    """Tabla con el numero de documentos y la longitud promedio por area."""
    corpus = corpus if corpus is not None else cargar_corpus()
    resumen = (
        corpus.assign(caracteres=corpus["texto"].str.len())
        .groupby("area_nombre")
        .agg(documentos=("id", "count"), caracteres_promedio=("caracteres", "mean"))
        .round(0)
        .astype(int)
        .reset_index()
        .rename(
            columns={
                "area_nombre": "Área de conocimiento",
                "documentos": "Documentos",
                "caracteres_promedio": "Caracteres promedio",
            }
        )
    )
    return resumen


if __name__ == "__main__":
    corpus = cargar_corpus()
    print(f"{len(corpus)} documentos cargados desde {CORPUS_DIR}\n")
    print(resumen_corpus(corpus).to_string(index=False))
    print("\nClasificación de la información:")
    print(
        corpus["clasificacion"]
        .value_counts()
        .rename_axis("Nivel")
        .rename("Documentos")
        .to_string()
    )
    print("\nAcceso por rol:")
    print(resumen_acceso(corpus).to_string(index=False))
    nuevos = cargar_nuevos()
    print(f"\n{len(nuevos)} documentos sin etiqueta en {NUEVOS_DIR}")
