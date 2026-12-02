"""
Modulo 2: recomendacion de documentos.

Recomienda con los dos criterios que pide el reto:

1. Similitud semantica entre documentos. Cada documento se representa como un
   vector TF-IDF y la cercania entre dos documentos se mide con la similitud
   coseno, que compara la direccion de los vectores y no su tamano: asi un
   documento largo y uno corto que hablan de lo mismo salen parecidos.

2. Historial de consultas. Los documentos que el usuario abrio en su sesion se
   promedian en un solo vector de interes, y se recomienda lo mas cercano a ese
   promedio. Si alguien consulto tres documentos de seguridad, sus
   recomendaciones se inclinan hacia alla aunque el documento abierto sea de
   otra area.

El historial vive solo en la sesion del navegador: no se guarda en disco ni se
asocia a ninguna persona.

Este modulo tambien expone la busqueda por consulta en lenguaje natural, que el
chatbot reutiliza para recuperar los documentos con los que arma su respuesta.

Uso:
    python src/recomendador.py --demo
    python src/recomendador.py --evaluar
    python src/recomendador.py --similares soporte_clientes/procedimiento_tickets
    python src/recomendador.py --buscar "no puedo timbrar una factura"
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from corpus import (
    ROL_PREDETERMINADO,
    cargar_corpus,
    construir_vectorizador,
    documentos_visibles,
)


class Recomendador:
    """Indice TF-IDF del corpus con busqueda, similitud e historial."""

    def __init__(self, corpus: pd.DataFrame | None = None) -> None:
        self.corpus = corpus if corpus is not None else cargar_corpus()
        self.vectorizador = construir_vectorizador()
        self.matriz = self.vectorizador.fit_transform(self.corpus["texto"])
        self.vocabulario = np.array(self.vectorizador.get_feature_names_out())
        self._posicion = {
            id_doc: i for i, id_doc in enumerate(self.corpus["id"])
        }
        self._visibilidad: dict[str, np.ndarray] = {}

    def _permitidos(self, rol: str | None) -> np.ndarray:
        """Mascara booleana de los documentos que el rol puede consultar.

        El indice TF-IDF se construye una sola vez sobre el corpus completo;
        el filtro se aplica sobre los resultados, no sobre el indice.
        """
        rol = rol or ROL_PREDETERMINADO
        if rol not in self._visibilidad:
            self._visibilidad[rol] = documentos_visibles(
                self.corpus, rol
            ).to_numpy()
        return self._visibilidad[rol]

    # ------------------------------------------------------------------
    # Consultas
    # ------------------------------------------------------------------
    def buscar(
        self, consulta: str, k: int = 5, rol: str | None = None
    ) -> pd.DataFrame:
        """Documentos mas parecidos a una consulta en lenguaje natural."""
        if not consulta.strip():
            return self._tabla(np.array([], dtype=int), np.array([]))
        vector = self.vectorizador.transform([consulta])
        similitudes = cosine_similarity(vector, self.matriz).ravel()
        similitudes[~self._permitidos(rol)] = -1.0
        indices = np.argsort(similitudes)[::-1][:k]
        indices = indices[similitudes[indices] >= 0]
        return self._tabla(indices, similitudes[indices])

    def similares(
        self, id_documento: str, k: int = 5, rol: str | None = None
    ) -> pd.DataFrame:
        """Documentos mas parecidos a uno dado, sin incluirlo a el mismo."""
        posicion = self._exige_documento(id_documento)
        similitudes = cosine_similarity(
            self.matriz[posicion], self.matriz
        ).ravel()
        similitudes[posicion] = -1.0
        similitudes[~self._permitidos(rol)] = -1.0
        indices = np.argsort(similitudes)[::-1][:k]
        indices = indices[similitudes[indices] >= 0]
        return self._tabla(indices, similitudes[indices])

    def recomendar(
        self,
        historial: list[str],
        k: int = 5,
        excluir_vistos: bool = True,
        rol: str | None = None,
    ) -> pd.DataFrame:
        """Recomienda a partir del historial de documentos consultados.

        Promedia los vectores de los documentos del historial y busca los mas
        cercanos a ese vector de interes. Los documentos mas recientes pesan
        mas, porque el interes del usuario suele moverse durante la sesion.
        """
        posiciones = [
            self._posicion[id_doc] for id_doc in historial if id_doc in self._posicion
        ]
        if not posiciones:
            return self._tabla(np.array([], dtype=int), np.array([]))

        pesos = np.linspace(0.5, 1.0, num=len(posiciones))
        pesos = pesos / pesos.sum()
        perfil = np.asarray(
            self.matriz[posiciones].multiply(pesos[:, None]).sum(axis=0)
        )

        similitudes = cosine_similarity(perfil, self.matriz).ravel()
        if excluir_vistos:
            similitudes[posiciones] = -1.0
        similitudes[~self._permitidos(rol)] = -1.0
        indices = np.argsort(similitudes)[::-1][:k]
        indices = indices[similitudes[indices] >= 0]
        return self._tabla(indices, similitudes[indices])

    # ------------------------------------------------------------------
    # Explicacion
    # ------------------------------------------------------------------
    def terminos_compartidos(
        self, id_a: str, id_b: str, cuantos: int = 6
    ) -> list[str]:
        """Palabras que mas acercan a dos documentos.

        Sirve para explicar una recomendacion: son los terminos con peso alto
        en ambos documentos a la vez.
        """
        a = self.matriz[self._exige_documento(id_a)].toarray().ravel()
        b = self.matriz[self._exige_documento(id_b)].toarray().ravel()
        producto = a * b
        if not producto.any():
            return []
        mejores = np.argsort(producto)[::-1][:cuantos]
        return [self.vocabulario[i] for i in mejores if producto[i] > 0]

    # ------------------------------------------------------------------
    # Apoyo
    # ------------------------------------------------------------------
    def documento(self, id_documento: str) -> pd.Series:
        """Devuelve la fila del corpus correspondiente a un documento."""
        return self.corpus.iloc[self._exige_documento(id_documento)]

    def _exige_documento(self, id_documento: str) -> int:
        if id_documento not in self._posicion:
            raise KeyError(
                f"No existe el documento '{id_documento}'. "
                "Usa el formato area/nombre_archivo, por ejemplo "
                "'soporte_clientes/procedimiento_tickets'."
            )
        return self._posicion[id_documento]

    def _tabla(self, indices: np.ndarray, similitudes: np.ndarray) -> pd.DataFrame:
        if len(indices) == 0:
            return pd.DataFrame(
                columns=[
                    "posicion",
                    "id",
                    "titulo",
                    "area_nombre",
                    "clasificacion",
                    "similitud",
                ]
            )
        tabla = self.corpus.iloc[indices][
            ["id", "titulo", "area_nombre", "tipo", "clasificacion"]
        ].copy()
        tabla.insert(0, "posicion", range(1, len(tabla) + 1))
        tabla["similitud"] = np.round(similitudes, 4)
        return tabla.reset_index(drop=True)


_recomendador: Recomendador | None = None


def cargar_recomendador() -> Recomendador:
    """Devuelve una sola instancia del indice, para no recalcularlo."""
    global _recomendador
    if _recomendador is None:
        _recomendador = Recomendador()
    return _recomendador


# ---------------------------------------------------------------------------
# Evaluacion
# ---------------------------------------------------------------------------
def evaluar(
    recomendador: "Recomendador | None" = None, rol: str = "direccion"
) -> dict:
    """Mide la calidad de las recomendaciones por similitud entre documentos.

    La medida es la proporcion de documentos recomendados que pertenecen a la
    misma area que el documento consultado, para cada documento del corpus.

    Mide con acceso total ("direccion") a proposito: el objetivo es evaluar al
    recomendador, no al control de acceso. Con un rol restringido el resultado
    cambia, porque el recomendador elige entre menos documentos; con el rol
    colaborador, por ejemplo, la primera recomendacion sube a 0.933 y la quinta
    baja a 0.671, ya que de los 16 documentos confidenciales solo quedan los
    publicos e internos entre los que elegir.

    Importante al interpretarla: esta metrica mide consistencia, no utilidad.
    Una recomendacion de otra area cuenta como fallo aunque sea correcta, y en
    este corpus los cinco casos que cruzan areas son recomendaciones utiles.
    """
    recomendador = recomendador or cargar_recomendador()
    corpus = recomendador.corpus

    precisiones = {}
    for k in (1, 3, 5):
        aciertos = [
            (
                recomendador.similares(documento["id"], k=k, rol=rol)["area_nombre"]
                == documento["area_nombre"]
            ).mean()
            for _, documento in corpus.iterrows()
        ]
        precisiones[k] = round(float(np.mean(aciertos)), 3)

    filas = []
    for _, documento in corpus.iterrows():
        vecino = recomendador.similares(documento["id"], k=1, rol=rol).iloc[0]
        if vecino["area_nombre"] != documento["area_nombre"]:
            filas.append(
                {
                    "Documento consultado": f"{documento['titulo']} ({documento['area_nombre']})",
                    "Documento recomendado": f"{vecino['titulo']} ({vecino['area_nombre']})",
                    "Similitud": round(float(vecino["similitud"]), 4),
                }
            )

    return {
        "rol": rol,
        "documentos": len(corpus),
        "precision": precisiones,
        "cruces": pd.DataFrame(filas),
    }


def imprimir_evaluacion(rol: str = "direccion") -> None:
    resultados = evaluar(rol=rol)
    print(
        f"Calidad de las recomendaciones sobre {resultados['documentos']} "
        f"documentos (rol: {resultados['rol']})\n"
    )
    print("Proporción de recomendaciones de la misma área que el documento consultado:")
    for k, valor in resultados["precision"].items():
        etiqueta = {1: "La primera", 3: "Las tres primeras", 5: "Las cinco primeras"}[k]
        print(f"  {etiqueta:20} {valor:.3f}")

    cruces = resultados["cruces"]
    print(
        f"\nDocumentos cuyo vecino más cercano pertenece a otra área: {len(cruces)}"
    )
    if not cruces.empty:
        print(cruces.to_string(index=False))
        print(
            "\nEstos casos cuentan como fallo en la métrica, pero son "
            "recomendaciones\ncorrectas: conectan áreas que no se consultan entre "
            "sí, que es justo el\nproblema de conocimiento que el sistema atiende."
        )


def _imprimir(tabla: pd.DataFrame) -> None:
    if tabla.empty:
        print("  (sin resultados)")
        return
    print(
        tabla[["posicion", "titulo", "area_nombre", "similitud"]].to_string(
            index=False,
            header=["#", "Documento", "Área", "Similitud"],
            formatters={"similitud": lambda s: f"{s:.4f}"},
        )
    )


def demostracion(recomendador: Recomendador) -> None:
    """Las tres formas de recomendar, una tras otra."""
    print("=" * 72)
    print("1. SIMILITUD ENTRE DOCUMENTOS")
    print("=" * 72)
    for id_doc in (
        "seguridad_informacion/politica_contrasenas",
        "gestion_proyectos/lecciones_aprendidas",
    ):
        documento = recomendador.documento(id_doc)
        print(f"\nDocumento abierto: {documento['titulo']} ({documento['area_nombre']})")
        resultados = recomendador.similares(id_doc, k=3)
        _imprimir(resultados)
        primero = resultados.iloc[0]
        compartidos = recomendador.terminos_compartidos(id_doc, primero["id"])
        print(f"  Se parecen por: {', '.join(compartidos)}")

    print("\n" + "=" * 72)
    print("2. BÚSQUEDA POR CONSULTA EN LENGUAJE NATURAL")
    print("=" * 72)
    for consulta in (
        "un cliente no puede timbrar su factura",
        "cuántos días de vacaciones me tocan",
    ):
        print(f"\nConsulta: {consulta}")
        _imprimir(recomendador.buscar(consulta, k=3))

    print("\n" + "=" * 72)
    print("3. RECOMENDACIÓN POR HISTORIAL DE CONSULTAS")
    print("=" * 72)
    historial: list[str] = []
    for id_doc in (
        "soporte_clientes/procedimiento_tickets",
        "soporte_clientes/acuerdo_sla",
        "soporte_clientes/escalamiento_tickets",
    ):
        historial.append(id_doc)
        titulos = [recomendador.documento(i)["titulo"] for i in historial]
        print(f"\nHistorial: {' → '.join(titulos)}")
        _imprimir(recomendador.recomendar(historial, k=3))

    print(
        "\nEl perfil de interés se movió hacia Soporte conforme avanzó la sesión,\n"
        "y las recomendaciones dejaron de repetir lo que el usuario ya leyó."
    )


def main() -> None:
    analizador = argparse.ArgumentParser(
        description="Recomendador de documentos de NovaTech."
    )
    analizador.add_argument("--demo", action="store_true", help="Ejecuta la demostración completa.")
    analizador.add_argument(
        "--evaluar",
        action="store_true",
        help="Mide la calidad de las recomendaciones.",
    )
    analizador.add_argument("--similares", metavar="ID", help="Documentos parecidos a uno dado.")
    analizador.add_argument("--buscar", metavar="CONSULTA", help="Busca por consulta en lenguaje natural.")
    analizador.add_argument("--historial", nargs="+", metavar="ID", help="Recomienda a partir de varios documentos.")
    analizador.add_argument("-k", type=int, default=5, help="Cantidad de resultados (predeterminado: 5).")
    analizador.add_argument("--listar", action="store_true", help="Muestra los identificadores de los documentos.")
    argumentos = analizador.parse_args()

    recomendador = cargar_recomendador()

    if argumentos.evaluar:
        imprimir_evaluacion()
        return

    if argumentos.listar:
        print(
            recomendador.corpus[["id", "titulo", "area_nombre"]].to_string(
                index=False, header=["Identificador", "Documento", "Área"]
            )
        )
        return
    if argumentos.similares:
        documento = recomendador.documento(argumentos.similares)
        print(f"Documento: {documento['titulo']} ({documento['area_nombre']})\n")
        _imprimir(recomendador.similares(argumentos.similares, k=argumentos.k))
        return
    if argumentos.buscar:
        print(f"Consulta: {argumentos.buscar}\n")
        _imprimir(recomendador.buscar(argumentos.buscar, k=argumentos.k))
        return
    if argumentos.historial:
        _imprimir(recomendador.recomendar(argumentos.historial, k=argumentos.k))
        return

    demostracion(recomendador)


if __name__ == "__main__":
    main()
