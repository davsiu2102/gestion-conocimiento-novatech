"""
Modulo 1: clasificacion automatica de documentos.

Archiva cada documento en una de las cinco areas de conocimiento de NovaTech a
partir de su texto. El texto se vectoriza con TF-IDF y la decision la toma una
regresion logistica.

Por que regresion logistica y no Naive Bayes: al enriquecer el corpus, los
documentos empezaron a mencionar conceptos de otras areas (el registro de deuda
tecnica habla de vulnerabilidades, la retrospectiva habla de tickets). Naive
Bayes supone que las palabras son independientes y trata igual a "proyecto",
que aparece en las cinco areas, y a "ticket", que casi solo aparece en soporte.
La regresion logistica aprende el peso de cada palabra, asi que distingue mejor
cuando las fronteras entre areas no son limpias. La funcion comparar_modelos()
reproduce la comparacion que respalda esta decision.

Uso:
    python src/clasificador.py              entrena, evalua y clasifica
    python src/clasificador.py --comparar   compara los tres modelos
"""

import argparse
from html import escape
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline

from corpus import (
    AREAS,
    BASE_DIR,
    MODELO_PATH,
    cargar_corpus,
    cargar_nuevos,
    construir_vectorizador,
)

RESULTADOS_DIR = BASE_DIR / "evidencias"
SEMILLA = 42


def construir_clasificador() -> Pipeline:
    """Pipeline TF-IDF + regresion logistica."""
    return Pipeline(
        [
            ("tfidf", construir_vectorizador()),
            ("modelo", LogisticRegression(max_iter=1000, random_state=SEMILLA)),
        ]
    )


def entrenar(corpus: pd.DataFrame | None = None, guardar: bool = True) -> Pipeline:
    """Entrena el clasificador con todo el corpus y lo guarda en disco."""
    corpus = corpus if corpus is not None else cargar_corpus()
    clasificador = construir_clasificador()
    clasificador.fit(corpus["texto"], corpus["area"])
    if guardar:
        MODELO_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(clasificador, MODELO_PATH)
    return clasificador


def cargar_clasificador() -> Pipeline:
    """Devuelve el modelo guardado; si no sirve o no existe, lo entrena.

    El archivo guardado depende de la version de scikit-learn que lo escribio.
    Al cambiar de version puede cargarse y aun asi fallar al predecir, por eso
    se comprueba con una prediccion de prueba antes de devolverlo. Si falla, se
    entrena de nuevo en memoria: el resultado es el mismo modelo, porque el
    corpus y la semilla no cambian.
    """
    if MODELO_PATH.is_file():
        try:
            clasificador = joblib.load(MODELO_PATH)
            clasificador.predict_proba(["prueba de compatibilidad"])
            return clasificador
        except Exception:
            return entrenar(guardar=False)
    return entrenar()


def clasificar(textos: list[str], clasificador: Pipeline | None = None) -> pd.DataFrame:
    """Asigna un area a cada texto, con su nivel de confianza."""
    clasificador = clasificador or cargar_clasificador()
    areas = clasificador.predict(textos)
    probabilidades = clasificador.predict_proba(textos)
    clases = list(clasificador.classes_)
    return pd.DataFrame(
        {
            "area": areas,
            "area_nombre": [AREAS.get(a, a) for a in areas],
            "confianza": probabilidades.max(axis=1),
            "segunda_opcion": [
                AREAS.get(clases[i], clases[i])
                for i in np.argsort(probabilidades, axis=1)[:, -2]
            ],
        }
    )


def evaluar(corpus: pd.DataFrame | None = None) -> dict:
    """Evalua el clasificador con particion de prueba y validacion cruzada.

    La particion de prueba (30 %) muestra el comportamiento sobre documentos no
    vistos. La validacion cruzada de cinco particiones es la medida principal,
    porque con 45 documentos una sola particion depende mucho del azar: cada
    documento pasa por el conjunto de prueba exactamente una vez.
    """
    corpus = corpus if corpus is not None else cargar_corpus()
    X, y = corpus["texto"], corpus["area"]
    etiquetas = sorted(y.unique())

    X_entrena, X_prueba, y_entrena, y_prueba = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=SEMILLA
    )
    clasificador = construir_clasificador()
    clasificador.fit(X_entrena, y_entrena)
    prediccion_prueba = clasificador.predict(X_prueba)

    particiones = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    puntajes = cross_val_score(
        construir_clasificador(), X, y, cv=particiones, scoring="accuracy"
    )
    prediccion_cv = cross_val_predict(
        construir_clasificador(), X, y, cv=particiones
    )
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, prediccion_cv, average="macro", zero_division=0
    )

    por_clase = pd.DataFrame(
        classification_report(
            y, prediccion_cv, output_dict=True, zero_division=0
        )
    ).transpose()
    por_clase = por_clase.loc[etiquetas, ["precision", "recall", "f1-score", "support"]]
    por_clase.index = [AREAS.get(e, e) for e in por_clase.index]
    por_clase = por_clase.rename(
        columns={
            "precision": "Precisión",
            "recall": "Recall",
            "f1-score": "F1",
            "support": "Documentos",
        }
    )

    matriz = confusion_matrix(y, prediccion_cv, labels=etiquetas)

    return {
        "documentos": len(corpus),
        "areas": len(etiquetas),
        "etiquetas": etiquetas,
        "exactitud_prueba": accuracy_score(y_prueba, prediccion_prueba),
        "exactitud_cv": puntajes.mean(),
        "desviacion_cv": puntajes.std(),
        "precision_cv": precision,
        "recall_cv": recall,
        "f1_cv": f1,
        "por_clase": por_clase,
        "matriz": matriz,
        "reporte_texto": classification_report(y, prediccion_cv, zero_division=0),
    }


def comparar_modelos(corpus: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compara los tres modelos considerados, con el mismo TF-IDF y particiones.

    Es la evidencia de por que el sistema usa regresion logistica.
    """
    corpus = corpus if corpus is not None else cargar_corpus()
    X, y = corpus["texto"], corpus["area"]
    particiones = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)

    candidatos = {
        "Naive Bayes multinomial": MultinomialNB(),
        "Naive Bayes complementario": ComplementNB(),
        "Regresión logística": LogisticRegression(max_iter=1000, random_state=SEMILLA),
    }

    filas = []
    for nombre, modelo in candidatos.items():
        pipeline = Pipeline([("tfidf", construir_vectorizador()), ("modelo", modelo)])
        prediccion = cross_val_predict(pipeline, X, y, cv=particiones)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y, prediccion, average="macro", zero_division=0
        )
        filas.append(
            {
                "Modelo": nombre,
                "Exactitud": round(accuracy_score(y, prediccion), 3),
                "Precisión": round(precision, 3),
                "Recall": round(recall, 3),
                "F1": round(f1, 3),
            }
        )
    return pd.DataFrame(filas)


def palabras_decisivas(
    clasificador: Pipeline | None = None, cuantas: int = 8
) -> pd.DataFrame:
    """Palabras con mayor peso para cada area, segun el modelo entrenado.

    Permite explicar una clasificacion: son los terminos que empujan un
    documento hacia un area.
    """
    clasificador = clasificador or cargar_clasificador()
    vocabulario = np.array(
        clasificador.named_steps["tfidf"].get_feature_names_out()
    )
    pesos = clasificador.named_steps["modelo"].coef_
    filas = []
    for indice, etiqueta in enumerate(clasificador.classes_):
        mejores = np.argsort(pesos[indice])[::-1][:cuantas]
        filas.append(
            {
                "Área": AREAS.get(etiqueta, etiqueta),
                "Palabras decisivas": ", ".join(vocabulario[mejores]),
            }
        )
    return pd.DataFrame(filas)


def guardar_matriz_confusion(matriz, etiquetas: list[str]) -> Path:
    """Dibuja la matriz de confusion como SVG, sin dependencias de graficado."""
    salida = RESULTADOS_DIR / "matriz_confusion.svg"
    salida.parent.mkdir(parents=True, exist_ok=True)

    nombres = [AREAS.get(e, e) for e in etiquetas]
    ancho_celda, alto_celda = 104, 58
    izq, arriba, der, abajo = 185, 118, 28, 68
    ancho = izq + len(etiquetas) * ancho_celda + der
    alto = arriba + len(etiquetas) * alto_celda + abajo
    maximo = max(1, int(matriz.max()))

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{ancho}" height="{alto}" '
        f'viewBox="0 0 {ancho} {alto}" role="img" aria-labelledby="titulo descripcion">',
        '<title id="titulo">Matriz de confusión del clasificador</title>',
        '<desc id="descripcion">Las filas son el área real del documento y las '
        "columnas el área que predijo el modelo.</desc>",
        f'<rect width="{ancho}" height="{alto}" fill="#ffffff"/>',
        f'<text x="{ancho / 2}" y="34" text-anchor="middle" font-family="sans-serif" '
        'font-size="21" font-weight="bold" fill="#111827">Matriz de confusión</text>',
        f'<text x="{ancho / 2}" y="56" text-anchor="middle" font-family="sans-serif" '
        'font-size="12" fill="#6b7280">Validación cruzada de 5 particiones sobre 45 '
        "documentos</text>",
        f'<text x="{izq + len(etiquetas) * ancho_celda / 2}" y="{alto - 18}" '
        'text-anchor="middle" font-family="sans-serif" font-size="13" fill="#374151">'
        "Área predicha</text>",
        f'<text x="24" y="{arriba + len(etiquetas) * alto_celda / 2}" '
        f'transform="rotate(-90 24 {arriba + len(etiquetas) * alto_celda / 2})" '
        'text-anchor="middle" font-family="sans-serif" font-size="13" fill="#374151">'
        "Área real</text>",
    ]

    for columna, nombre in enumerate(nombres):
        x = izq + columna * ancho_celda + ancho_celda / 2
        palabras = nombre.split()
        y_inicial = arriba - 16 - 12 * (len(palabras) - 1)
        lineas = "".join(
            f'<tspan x="{x}" dy="{0 if i == 0 else 12}">{escape(p)}</tspan>'
            for i, p in enumerate(palabras)
        )
        svg.append(
            f'<text x="{x}" y="{y_inicial}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="11" fill="#374151">{lineas}</text>'
        )

    for fila, nombre in enumerate(nombres):
        y = arriba + fila * alto_celda
        svg.append(
            f'<text x="{izq - 12}" y="{y + alto_celda / 2 + 4}" text-anchor="end" '
            f'font-family="sans-serif" font-size="12" fill="#374151">'
            f"{escape(nombre)}</text>"
        )
        for columna in range(len(etiquetas)):
            valor = int(matriz[fila, columna])
            intensidad = valor / maximo
            relleno = (
                f"rgb({round(245 - 208 * intensidad)},"
                f"{round(248 - 202 * intensidad)},"
                f"{round(255 - 24 * intensidad)})"
            )
            color_texto = "#ffffff" if intensidad > 0.55 else "#1f2937"
            x = izq + columna * ancho_celda
            svg.extend(
                [
                    f'<rect x="{x}" y="{y}" width="{ancho_celda}" height="{alto_celda}" '
                    f'fill="{relleno}" stroke="#ffffff" stroke-width="2"/>',
                    f'<text x="{x + ancho_celda / 2}" y="{y + alto_celda / 2 + 5}" '
                    'text-anchor="middle" font-family="sans-serif" font-size="15" '
                    f'font-weight="bold" fill="{color_texto}">{valor}</text>',
                ]
            )

    svg.append("</svg>")
    salida.write_text("\n".join(svg), encoding="utf-8")
    return salida


def main() -> None:
    analizador = argparse.ArgumentParser(
        description="Clasificador automático de documentos de NovaTech."
    )
    analizador.add_argument(
        "--comparar",
        action="store_true",
        help="Compara Naive Bayes contra regresión logística y termina.",
    )
    argumentos = analizador.parse_args()

    corpus = cargar_corpus()

    if argumentos.comparar:
        comparacion = comparar_modelos(corpus)
        print("Comparación de modelos (validación cruzada, 5 particiones):\n")
        print(comparacion.to_string(index=False))
        RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
        destino = RESULTADOS_DIR / "comparacion_modelos.csv"
        comparacion.to_csv(destino, index=False, encoding="utf-8")
        print(f"\nTabla guardada en: {destino}")
        return

    print(f"Corpus: {len(corpus)} documentos en {corpus['area'].nunique()} áreas\n")

    resultados = evaluar(corpus)
    print(f"Exactitud (partición de prueba del 30 %): {resultados['exactitud_prueba']:.3f}")
    print(
        f"Exactitud (validación cruzada): {resultados['exactitud_cv']:.3f} "
        f"± {resultados['desviacion_cv']:.3f}"
    )
    print(
        f"Precisión macro: {resultados['precision_cv']:.3f} | "
        f"Recall macro: {resultados['recall_cv']:.3f} | "
        f"F1 macro: {resultados['f1_cv']:.3f}\n"
    )
    print("Métricas por área:")
    print(resultados["por_clase"].round(3).to_string())

    print("\nMatriz de confusión:")
    nombres = [AREAS.get(e, e) for e in resultados["etiquetas"]]
    print(
        pd.DataFrame(resultados["matriz"], index=nombres, columns=nombres).to_string()
    )
    print(f"Imagen guardada en: {guardar_matriz_confusion(resultados['matriz'], resultados['etiquetas'])}")

    clasificador = entrenar(corpus)
    print(f"\nModelo entrenado y guardado en: {MODELO_PATH}")

    print("\nPalabras decisivas por área:")
    print(palabras_decisivas(clasificador).to_string(index=False))

    nuevos = cargar_nuevos()
    if not nuevos.empty:
        predicciones = clasificar(nuevos["texto"].tolist(), clasificador)
        tabla = pd.concat([nuevos[["archivo"]], predicciones], axis=1)
        print("\nClasificación de los documentos nuevos:")
        for _, fila in tabla.iterrows():
            print(
                f"  {fila['archivo']}: {fila['area_nombre']} "
                f"({fila['confianza']:.1%}; segunda opción: {fila['segunda_opcion']})"
            )


if __name__ == "__main__":
    main()
