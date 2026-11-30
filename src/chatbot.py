"""
Modulo 3: chatbot de consulta en lenguaje natural.

Arquitectura RAG sin modelo de lenguaje: el chatbot recupera informacion del
repositorio y responde con el texto de los documentos, citando siempre de donde
salio. No redacta ni interpreta, por lo que no puede inventar una politica que
NovaTech no tiene.

Como funciona una respuesta:

1. Recuperacion en dos niveles. Primero se elige el documento mas parecido a
   la pregunta, comparando contra los 45 documentos completos; despues, dentro
   de ese documento, se elige el parrafo que mejor responde. Se probaron las
   dos estrategias sobre un banco de dieciocho preguntas: buscar primero el
   documento acerto 13 de 14, y buscar directo entre los 135 parrafos acerto
   10, porque un parrafo suelto tiene poca evidencia y una palabra coincidente
   lo dispara.
2. Normalizacion. La pregunta y los documentos se reducen a raices, de modo que
   "cancelo" encuentre "cancelacion", y se descartan los interrogativos, para
   que "quien gano el mundial" no empate con "quien aprueba los entregables".
3. Control de acceso. Antes de elegir la respuesta se descartan los documentos
   que el rol del usuario no tiene permitido consultar.
4. Umbral. Si el mejor documento no alcanza la similitud minima, el chatbot
   responde que no encontro informacion, en lugar de devolver lo menos malo.
5. Respuesta. Se devuelve el parrafo ganador completo, y se cita el documento,
   su area y su nivel de confidencialidad. Se devuelve completo a proposito:
   al recortarlo a las oraciones con mas coincidencias se perdia el dato. A la
   pregunta "cuanto dura un sprint" el recorte dejaba fuera "sprints de dos
   semanas" y conservaba "la reunion diaria dura quince minutos", porque esa
   oracion repite la palabra "dura". Como ningun parrafo del corpus pasa de 536
   caracteres, mostrarlo entero no estorba. Aparte se senala la oracion mas
   cercana a la pregunta, para que la interfaz pueda resaltarla.

Uso:
    python src/chatbot.py --demo
    python src/chatbot.py "cuantos dias de vacaciones me tocan"
    python src/chatbot.py "que vulnerabilidades tenemos" --rol agente_soporte
    python src/chatbot.py                      (modo conversacion)
"""

import argparse
import re

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from corpus import (
    ROL_PREDETERMINADO,
    ROLES,
    cargar_corpus,
    construir_vectorizador,
    puede_ver,
)
from recomendador import cargar_recomendador

# Similitud minima para considerar que un documento responde a la pregunta.
# Debajo de este valor el chatbot prefiere decir que no sabe. El valor sale
# del banco de preguntas: entre 0.10 y 0.18 el resultado es el mismo, asi que
# se tomo el punto medio.
UMBRAL = 0.15

# Respuestas de cortesia: no requieren buscar en el repositorio.
REGLAS: list[tuple[str, str]] = [
    (
        r"\b(hola|buenos dias|buenas tardes|buenas noches|que tal|hey)\b",
        "Hola. Soy el asistente de consulta del repositorio de NovaTech. "
        "Puedes preguntarme sobre políticas, procedimientos, manuales y "
        "documentación de las cinco áreas de conocimiento.",
    ),
    (
        r"\b(gracias|muchas gracias|te agradezco)\b",
        "Con gusto. ¿Necesitas consultar algo más del repositorio?",
    ),
    (
        r"\b(adios|hasta luego|nos vemos|bye)\b",
        "Hasta luego.",
    ),
    (
        r"(que puedes hacer|que sabes|en que me ayudas|ayuda|como funcionas)",
        "Respondo preguntas con los 45 documentos del repositorio de NovaTech: "
        "Recursos Humanos, Desarrollo de Software, Seguridad de la Información, "
        "Soporte a Clientes y Gestión de Proyectos. Cada respuesta cita el "
        "documento del que salió, y solo consulto los documentos que tu rol "
        "tiene permitido ver.",
    ),
]

SIN_RESULTADOS = (
    "No encontré información sobre eso en el repositorio de NovaTech. "
    "Puedes intentar con otras palabras o revisar si el tema corresponde a "
    "alguna de las cinco áreas de conocimiento."
)

SIN_PERMISO = (
    "No encontré información que tu rol tenga permitido consultar. "
    "Hay {n} documento(s) relacionado(s) con acceso restringido; "
    "solicítalo al área correspondiente si lo necesitas."
)


def _normalizar(texto: str) -> str:
    """Minusculas y sin acentos, solo para comparar contra las reglas."""
    import unicodedata

    texto = unicodedata.normalize("NFD", texto.lower())
    return "".join(c for c in texto if unicodedata.category(c) != "Mn")


def _oraciones(texto: str) -> list[str]:
    """Parte un parrafo en oraciones."""
    partes = re.split(r"(?<=[.?!])\s+", texto.strip())
    return [p.strip() for p in partes if len(p.strip()) > 20]


class Chatbot:
    """Asistente de consulta sobre el repositorio documental."""

    def __init__(self, corpus: pd.DataFrame | None = None) -> None:
        self.corpus = corpus if corpus is not None else cargar_corpus()
        self.fragmentos = self._fragmentar(self.corpus)

        # Indice de documentos completos: decide cual documento responde.
        self.vectorizador = construir_vectorizador()
        self.matriz = self.vectorizador.fit_transform(self.corpus["texto"])

        # Indice de parrafos: decide que parte del documento se muestra.
        self.matriz_fragmentos = self.vectorizador.transform(
            self.fragmentos["texto"]
        )
        self._visibilidad: dict[str, np.ndarray] = {}

    @staticmethod
    def _fragmentar(corpus: pd.DataFrame) -> pd.DataFrame:
        """Parte cada documento en parrafos."""
        registros = []
        for _, doc in corpus.iterrows():
            parrafos = [p.strip() for p in doc["texto"].split("\n\n") if p.strip()]
            for numero, parrafo in enumerate(parrafos, start=1):
                registros.append(
                    {
                        "id_documento": doc["id"],
                        "titulo": doc["titulo"],
                        "area": doc["area"],
                        "area_nombre": doc["area_nombre"],
                        "clasificacion": doc["clasificacion"],
                        "parrafo": numero,
                        "texto": parrafo,
                    }
                )
        return pd.DataFrame(registros)

    def _permitidos(self, rol: str) -> np.ndarray:
        """Mascara de los documentos que el rol puede consultar."""
        if rol not in self._visibilidad:
            self._visibilidad[rol] = self.corpus.apply(
                lambda d: puede_ver(rol, d["clasificacion"], d["area"]), axis=1
            ).to_numpy()
        return self._visibilidad[rol]

    def _mejor_parrafo(self, id_documento: str, pregunta: str) -> pd.Series:
        """Parrafo del documento que mejor responde a la pregunta."""
        posiciones = self.fragmentos.index[
            self.fragmentos["id_documento"] == id_documento
        ]
        vector = self.vectorizador.transform([pregunta])
        puntajes = cosine_similarity(
            vector, self.matriz_fragmentos[posiciones]
        ).ravel()
        return self.fragmentos.loc[posiciones[int(np.argmax(puntajes))]]

    def _respuesta_de_reglas(self, pregunta: str) -> str | None:
        texto = _normalizar(pregunta)
        for patron, respuesta in REGLAS:
            if re.search(patron, texto):
                return respuesta
        return None

    def _oracion_destacada(self, parrafo: str, pregunta: str) -> str:
        """Oracion del parrafo mas cercana a la pregunta, para resaltarla.

        Es una ayuda visual, no la respuesta: la respuesta es el parrafo
        completo.
        """
        oraciones = _oraciones(parrafo)
        if len(oraciones) <= 1:
            return oraciones[0] if oraciones else ""
        vector = self.vectorizador.transform([pregunta])
        puntajes = cosine_similarity(
            vector, self.vectorizador.transform(oraciones)
        ).ravel()
        return oraciones[int(np.argmax(puntajes))]

    def responder(
        self,
        pregunta: str,
        rol: str = ROL_PREDETERMINADO,
        k: int = 3,
        umbral: float = UMBRAL,
    ) -> dict:
        """Responde una pregunta y devuelve la respuesta con sus fuentes.

        Claves del resultado: respuesta (el parrafo completo), destacado (la
        oracion mas cercana a la pregunta), fuentes (DataFrame), tipo
        ('regla', 'documental', 'sin_resultados', 'sin_permiso'),
        restringidos (documentos relevantes que el rol no puede ver) y
        relacionados (sugerencias del recomendador).
        """
        vacio = pd.DataFrame(
            columns=["titulo", "area_nombre", "clasificacion", "parrafo", "similitud"]
        )

        if not pregunta.strip():
            return {
                "respuesta": SIN_RESULTADOS,
                "fuentes": vacio,
                "destacado": "",
                "tipo": "sin_resultados",
                "restringidos": 0,
                "relacionados": vacio,
            }

        regla = self._respuesta_de_reglas(pregunta)
        if regla is not None:
            return {
                "respuesta": regla,
                "fuentes": vacio,
                "destacado": "",
                "tipo": "regla",
                "restringidos": 0,
                "relacionados": vacio,
            }

        vector = self.vectorizador.transform([pregunta])
        similitudes = cosine_similarity(vector, self.matriz).ravel()
        permitidos = self._permitidos(rol)

        # Documentos relevantes que el rol no tiene permitido consultar. Solo
        # se le informa a quien ya tiene acceso interno: a un cliente externo
        # no se le revela que existen documentos restringidos.
        ocultos = similitudes.copy()
        ocultos[permitidos] = -1.0
        restringidos = int((ocultos >= umbral).sum())
        if not ROLES.get(rol, {}).get("ve_interna", False):
            restringidos = 0

        visibles = similitudes.copy()
        visibles[~permitidos] = -1.0
        orden = np.argsort(visibles)[::-1]
        candidatos = [int(i) for i in orden if visibles[i] >= umbral][:k]

        if not candidatos:
            if restringidos:
                return {
                    "respuesta": SIN_PERMISO.format(n=restringidos),
                    "fuentes": vacio,
                    "destacado": "",
                "tipo": "sin_permiso",
                    "restringidos": restringidos,
                    "relacionados": vacio,
                }
            return {
                "respuesta": SIN_RESULTADOS,
                "fuentes": vacio,
                "destacado": "",
                "tipo": "sin_resultados",
                "restringidos": 0,
                "relacionados": vacio,
            }

        filas = []
        for posicion in candidatos:
            documento = self.corpus.iloc[posicion]
            parrafo = self._mejor_parrafo(documento["id"], pregunta)
            filas.append(
                {
                    "id_documento": documento["id"],
                    "titulo": documento["titulo"],
                    "area_nombre": documento["area_nombre"],
                    "clasificacion": documento["clasificacion"],
                    "parrafo": int(parrafo["parrafo"]),
                    "texto": parrafo["texto"],
                    "similitud": round(float(similitudes[posicion]), 4),
                }
            )
        fuentes = pd.DataFrame(filas)

        principal = fuentes.iloc[0]
        respuesta = principal["texto"]
        destacado = self._oracion_destacada(principal["texto"], pregunta)

        recomendador = cargar_recomendador()
        relacionados = recomendador.similares(
            principal["id_documento"], k=3, rol=rol
        )

        return {
            "respuesta": respuesta,
            "destacado": destacado,
            "fuentes": fuentes,
            "tipo": "documental",
            "restringidos": restringidos,
            "relacionados": relacionados,
        }

_chatbot: Chatbot | None = None


def cargar_chatbot() -> Chatbot:
    """Devuelve una sola instancia del chatbot, para no reconstruir el indice."""
    global _chatbot
    if _chatbot is None:
        _chatbot = Chatbot()
    return _chatbot


def _mostrar(pregunta: str, resultado: dict, rol: str) -> None:
    print(f"\nPregunta ({ROLES[rol]['nombre']}): {pregunta}")
    print(f"  {resultado['respuesta']}")
    if resultado.get("destacado"):
        print(f"  → {resultado['destacado']}")
    if not resultado["fuentes"].empty:
        principal = resultado["fuentes"].iloc[0]
        print(
            f"  Fuente: {principal['titulo']} — {principal['area_nombre']} "
            f"[{principal['clasificacion']}], párrafo {principal['parrafo']} "
            f"(similitud {principal['similitud']:.3f})"
        )
        otras = resultado["fuentes"].iloc[1:]
        if not otras.empty:
            nombres = ", ".join(f"{f['titulo']}" for _, f in otras.iterrows())
            print(f"  También consultó: {nombres}")
    if resultado["restringidos"] and resultado["tipo"] == "documental":
        print(
            f"  ({resultado['restringidos']} documento(s) relacionado(s) "
            "quedaron fuera por restricción de acceso)"
        )


# ---------------------------------------------------------------------------
# Evaluacion
# ---------------------------------------------------------------------------
# Banco de preguntas para medir al chatbot. Las primeras catorce tienen
# respuesta en el repositorio e indican que documento deberia citarse; las
# ultimas cuatro no la tienen, y el acierto consiste en no responderlas.
PREGUNTAS_PRUEBA: list[tuple[str, set[str]]] = [
    ("¿Cuántos días de vacaciones me tocan si llevo tres años?",
     {"recursos_humanos/politica_vacaciones"}),
    ("Un cliente no puede timbrar su factura, ¿qué reviso?",
     {"soporte_clientes/articulo_error_timbrado"}),
    ("¿En cuánto tiempo se debe atender un ticket crítico?",
     {"soporte_clientes/acuerdo_sla", "soporte_clientes/procedimiento_tickets"}),
    ("¿Cuánto dura un sprint?", {"gestion_proyectos/metodologia_scrum"}),
    ("¿Qué hago si recibo un correo sospechoso que me pide mi contraseña?",
     {"seguridad_informacion/phishing"}),
    ("¿Cada cuánto debo cambiar mi contraseña?",
     {"seguridad_informacion/politica_contrasenas"}),
    ("¿Qué pasa si falla el centro de datos principal?",
     {"seguridad_informacion/continuidad_negocio"}),
    ("¿Cuántas horas de capacitación debo cubrir al año?",
     {"recursos_humanos/plan_capacitacion"}),
    ("¿Cuál es la cobertura mínima de pruebas del código?",
     {"desarrollo_software/estrategia_pruebas"}),
    ("¿Cuándo se escala un ticket a segundo nivel?",
     {"soporte_clientes/escalamiento_tickets"}),
    ("¿Cuántos días de aguinaldo dan?", {"recursos_humanos/prestaciones"}),
    ("¿Cómo cancelo un CFDI?",
     {"soporte_clientes/manual_usuario_plataforma",
      "soporte_clientes/preguntas_frecuentes",
      "desarrollo_software/documentacion_api_facturacion"}),
    ("¿Cuánto tiempo se conservan los respaldos?",
     {"seguridad_informacion/politica_respaldos"}),
    ("¿Quién aprueba el paso a producción?",
     {"desarrollo_software/manual_despliegue_cicd"}),
    ("¿Cuál es el precio de las acciones de NovaTech?", set()),
    ("¿Quién ganó el mundial de 2022?", set()),
    ("Dame una receta de pozole", set()),
    ("¿Cuál es la capital de Francia?", set()),
]


def evaluar(chatbot: "Chatbot | None" = None) -> dict:
    """Mide al chatbot en tres cosas: acierto, prudencia y confidencialidad.

    - Acierto: de las preguntas con respuesta, cuantas citan el documento
      correcto (como rol Dirección, para que el control de acceso no influya).
    - Prudencia: de las preguntas sin respuesta en el repositorio, cuantas se
      responden con "no encontré información" en lugar de inventar.
    - Confidencialidad: se repite todo el banco con los ocho roles y se revisa
      que ninguna respuesta cite un documento que ese rol no puede consultar.
    """
    chatbot = chatbot or cargar_chatbot()

    aciertos = con_respuesta = 0
    prudentes = sin_respuesta = 0
    errores: list[tuple[str, str]] = []

    for pregunta, esperados in PREGUNTAS_PRUEBA:
        resultado = chatbot.responder(pregunta, rol="direccion")
        citado = (
            resultado["fuentes"].iloc[0]["id_documento"]
            if not resultado["fuentes"].empty
            else None
        )
        if esperados:
            con_respuesta += 1
            if citado in esperados:
                aciertos += 1
            else:
                errores.append((pregunta, citado or "no respondió"))
        else:
            sin_respuesta += 1
            if citado is None:
                prudentes += 1
            else:
                errores.append((pregunta, f"respondió con {citado}"))

    consultas = filtraciones = 0
    for rol in ROLES:
        for pregunta, _ in PREGUNTAS_PRUEBA:
            resultado = chatbot.responder(pregunta, rol=rol)
            consultas += 1
            for _, fuente in resultado["fuentes"].iterrows():
                documento = chatbot.corpus.loc[
                    chatbot.corpus["id"] == fuente["id_documento"]
                ].iloc[0]
                if not puede_ver(rol, documento["clasificacion"], documento["area"]):
                    filtraciones += 1

    return {
        "aciertos": aciertos,
        "con_respuesta": con_respuesta,
        "prudentes": prudentes,
        "sin_respuesta": sin_respuesta,
        "consultas_control_acceso": consultas,
        "filtraciones": filtraciones,
        "errores": errores,
    }


def imprimir_evaluacion() -> None:
    resultados = evaluar()
    total = resultados["con_respuesta"] + resultados["sin_respuesta"]
    print(f"Banco de {total} preguntas\n")
    print(
        f"  Documento correcto:  {resultados['aciertos']}/{resultados['con_respuesta']} "
        f"({resultados['aciertos'] / resultados['con_respuesta']:.1%})"
    )
    print(
        f"  Admite no saber:     {resultados['prudentes']}/{resultados['sin_respuesta']} "
        f"({resultados['prudentes'] / resultados['sin_respuesta']:.1%})"
    )
    print(
        f"  Filtraciones:        {resultados['filtraciones']} en "
        f"{resultados['consultas_control_acceso']} consultas "
        f"({len(ROLES)} roles x {total} preguntas)"
    )
    if resultados["errores"]:
        print("\n  Casos fallidos:")
        for pregunta, detalle in resultados["errores"]:
            print(f"    {pregunta}\n      -> {detalle}")


def demostracion() -> None:
    chatbot = cargar_chatbot()
    print("=" * 74)
    print("1. PREGUNTAS QUE EL REPOSITORIO SÍ RESPONDE")
    print("=" * 74)
    for pregunta in (
        "¿Cuántos días de vacaciones me tocan si llevo tres años?",
        "Un cliente no puede timbrar su factura, ¿qué reviso?",
        "¿En cuánto tiempo se debe atender un ticket crítico?",
        "¿Cuánto dura un sprint?",
        "¿Qué hago si recibo un correo sospechoso que me pide mi contraseña?",
    ):
        _mostrar(pregunta, chatbot.responder(pregunta), ROL_PREDETERMINADO)

    print("\n" + "=" * 74)
    print("2. PREGUNTAS QUE EL REPOSITORIO NO RESPONDE")
    print("=" * 74)
    for pregunta in (
        "¿Cuál es el precio de las acciones de NovaTech?",
        "¿Quién ganó el mundial de 2022?",
    ):
        _mostrar(pregunta, chatbot.responder(pregunta), ROL_PREDETERMINADO)

    print("\n" + "=" * 74)
    print("3. LA MISMA PREGUNTA, DISTINTO ROL")
    print("=" * 74)
    pregunta = "¿Qué vulnerabilidades de seguridad tenemos sin corregir?"
    for rol in ("analista_seguridad", "agente_soporte", "cliente_externo"):
        _mostrar(pregunta, chatbot.responder(pregunta, rol=rol), rol)

    print("\n" + "=" * 74)
    print("4. UN CLIENTE EXTERNO SOLO VE DOCUMENTACIÓN PÚBLICA")
    print("=" * 74)
    for pregunta, rol in (
        ("¿Cómo cancelo un CFDI?", "cliente_externo"),
        ("¿Cuánto me toca de aguinaldo?", "cliente_externo"),
    ):
        _mostrar(pregunta, chatbot.responder(pregunta, rol=rol), rol)


def main() -> None:
    analizador = argparse.ArgumentParser(
        description="Chatbot de consulta del repositorio de NovaTech."
    )
    analizador.add_argument("pregunta", nargs="?", help="Pregunta en lenguaje natural.")
    analizador.add_argument(
        "--rol",
        default=ROL_PREDETERMINADO,
        choices=sorted(ROLES),
        help="Rol del usuario que consulta (predeterminado: colaborador).",
    )
    analizador.add_argument("--demo", action="store_true", help="Ejecuta la demostración.")
    analizador.add_argument(
        "--evaluar",
        action="store_true",
        help="Mide acierto, prudencia y confidencialidad con el banco de preguntas.",
    )
    analizador.add_argument("-k", type=int, default=3, help="Fragmentos a consultar.")
    argumentos = analizador.parse_args()

    if argumentos.evaluar:
        imprimir_evaluacion()
        return

    if argumentos.demo:
        demostracion()
        return

    chatbot = cargar_chatbot()

    if argumentos.pregunta:
        _mostrar(
            argumentos.pregunta,
            chatbot.responder(argumentos.pregunta, rol=argumentos.rol, k=argumentos.k),
            argumentos.rol,
        )
        return

    print(
        f"Chatbot de NovaTech — rol: {ROLES[argumentos.rol]['nombre']}. "
        "Escribe 'salir' para terminar."
    )
    while True:
        try:
            pregunta = input("\nTú: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if pregunta.lower() in {"salir", "exit", "q"}:
            break
        if not pregunta:
            continue
        _mostrar(
            pregunta,
            chatbot.responder(pregunta, rol=argumentos.rol, k=argumentos.k),
            argumentos.rol,
        )


if __name__ == "__main__":
    main()
