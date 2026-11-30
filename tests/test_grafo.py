import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.grafo import COLORES, construir_grafo, guardar_visualizacion


class ConstruirGrafoTests(unittest.TestCase):
    def setUp(self) -> None:
        self.corpus = pd.DataFrame(
            [
                {
                    "id": "soporte_clientes/manual_facturacion",
                    "titulo": "Manual de facturación",
                    "area": "soporte_clientes",
                    "area_nombre": "Soporte a Clientes",
                    "tipo": "Manual",
                    "clasificacion": "Pública",
                    "texto": "Guía para timbrar una factura CFDI.",
                },
                {
                    "id": "desarrollo_software/arquitectura",
                    "titulo": "Arquitectura de la plataforma",
                    "area": "desarrollo_software",
                    "area_nombre": "Desarrollo de Software",
                    "tipo": "DocumentacionTecnica",
                    "clasificacion": "Confidencial",
                    "texto": "La plataforma usa una base de datos.",
                },
            ]
        )

    def test_links_documents_to_categories_and_matching_concepts(self) -> None:
        grafo = construir_grafo(self.corpus, rol="cliente_externo")
        documento = "documento:soporte_clientes/manual_facturacion"

        self.assertTrue(grafo.has_edge(documento, "area:soporte_clientes"))
        self.assertTrue(grafo.has_edge(documento, "tipo:Manual"))
        self.assertTrue(
            grafo.has_edge(documento, "clasificacion:Pública")
        )
        self.assertTrue(grafo.has_edge(documento, "concepto:facturacion"))

    def test_role_filter_excludes_confidential_documents(self) -> None:
        publico = construir_grafo(self.corpus, rol="cliente_externo")
        desarrollador = construir_grafo(self.corpus, rol="desarrollador")

        self.assertIn(
            "documento:soporte_clientes/manual_facturacion", publico
        )
        self.assertNotIn(
            "documento:desarrollo_software/arquitectura", publico
        )
        self.assertIn(
            "documento:desarrollo_software/arquitectura", desarrollador
        )

    def test_unknown_role_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            construir_grafo(self.corpus, rol="rol_inexistente")

    def test_export_has_one_heading_and_visible_interactive_network(self) -> None:
        grafo = construir_grafo(self.corpus, rol="cliente_externo")
        with TemporaryDirectory() as directorio:
            salida = guardar_visualizacion(
                grafo,
                Path(directorio) / "grafo.html",
                rol="cliente_externo",
            )
            contenido = salida.read_text(encoding="utf-8")

        coincidencia = re.search(
            r"nodes = new vis\.DataSet\((\[.*?\])\);",
            contenido,
        )
        self.assertIsNotNone(coincidencia)
        nodos_exportados = {
            nodo["id"]: nodo for nodo in json.loads(coincidencia.group(1))
        }

        self.assertEqual(contenido.count("<h1"), 1)
        self.assertIn("Grafo de conocimiento — Cliente externo", contenido)
        self.assertIn('id="mynetwork"', contenido)
        self.assertIn("neighbourhoodHighlight", contenido)
        self.assertIn("new vis.Network(container, data, options)", contenido)
        for identificador, atributos in grafo.nodes(data=True):
            nodo = nodos_exportados[identificador]
            self.assertEqual(nodo["label"], atributos["label"])
            self.assertEqual(nodo["color"], COLORES[atributos["kind"]])


if __name__ == "__main__":
    unittest.main()
