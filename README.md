# Sistema de gestión del conocimiento con IA — NovaTech Soluciones

Prototipo integrado de gestión del conocimiento para NovaTech Soluciones S.A.
de C.V., empresa ficticia del caso de estudio: desarrollo de software a la
medida, plataforma SaaS de facturación electrónica e inventarios, y consultoría
de TI, con alrededor de 180 colaboradores en Monterrey, Nuevo León.

El sistema integra cuatro componentes sobre una misma base documental:

| Componente | Qué hace | Estado |
| --- | --- | --- |
| Clasificación automática | Archiva cada documento en su área de conocimiento | Listo |
| Recomendador | Sugiere documentos relacionados y aprende del historial de la sesión | Listo |
| Chatbot | Responde preguntas en lenguaje natural citando la fuente | Listo |
| Grafo de conocimiento | Permite explorar documentos, conceptos, áreas y tipos | Listo |
| Control de acceso | Filtra por nivel de confidencialidad y rol del usuario | Listo |
| Aplicación Streamlit | Integra los cuatro módulos en una interfaz con roles | Listo |

## Base documental

45 documentos ficticios de NovaTech, nueve por cada área de conocimiento:
Recursos Humanos, Desarrollo de Software, Seguridad de la Información, Soporte a
Clientes y Gestión de Proyectos. Más 6 documentos sin etiqueta que simulan
documentos nuevos que llegan al sistema.

Los documentos se generan con un script, de modo que el corpus sea
reproducible. Los números están escritos con letra ("doce días") porque la
limpieza de texto elimina los dígitos.

## Estructura

```
novatech-sgc/
├── src/
│   ├── crear_datos.py     genera el corpus documental
│   ├── corpus.py          carga del corpus, texto, clasificación y roles
│   ├── clasificador.py    módulo 1: clasificación automática
│   ├── recomendador.py    módulo 2: recomendación de documentos
│   ├── chatbot.py         módulo 3: consultas en lenguaje natural
│   ├── grafo.py           módulo 4: grafo de conocimiento interactivo
│   └── app.py             interfaz integrada de Streamlit
├── data/
│   ├── corpus/<area>/     45 documentos etiquetados
│   └── nuevos/            6 documentos sin etiqueta
├── modelos/               modelo entrenado (.joblib)
├── evidencias/            métricas, matriz de confusión y capturas
├── docs/                  documentación técnica
└── requirements.txt
```

## Cómo empezar

```
git clone https://github.com/<usuario>/novatech-sgc.git
cd novatech-sgc
```

Después sigue la instalación de abajo y ejecuta `python src/crear_datos.py`
para generar el corpus. El modelo entrenado no está en el repositorio: se crea
solo la primera vez que se ejecuta el clasificador.

### Trabajo en equipo

`src/corpus.py` es el archivo compartido: lo usan el clasificador, el
recomendador y el chatbot. Antes de modificarlo conviene avisar, para no
sobrescribir el trabajo de alguien más. Los módulos `clasificador.py`,
`recomendador.py` y `chatbot.py` están terminados y no deberían requerir
cambios.

## Instalación

Desde la carpeta raíz del proyecto.

Windows (PowerShell):

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS / Linux:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Ejecución

```
# 1. Generar el corpus documental
python src/crear_datos.py

# 2. Ver el resumen del corpus
python src/corpus.py

# 3. Entrenar, evaluar y clasificar los documentos nuevos
python src/clasificador.py

# 4. Comparar los modelos de clasificación evaluados
python src/clasificador.py --comparar

# 5. Recomendador
python src/recomendador.py --demo
python src/recomendador.py --evaluar
python src/recomendador.py --similares seguridad_informacion/politica_contrasenas
python src/recomendador.py --buscar "no puedo timbrar una factura"

# 6. Chatbot
python src/chatbot.py --demo
python src/chatbot.py --evaluar
python src/chatbot.py "¿cuántos días de vacaciones me tocan?"
python src/chatbot.py "¿qué vulnerabilidades tenemos?" --rol analista_seguridad
python src/chatbot.py                 # modo conversación

# 7. Grafo interactivo de documentos y conceptos
python src/grafo.py
python src/grafo.py --rol cliente_externo --abrir

# 8. Aplicación integrada
streamlit run src/app.py
```

En la aplicación, el rol seleccionado limita los documentos visibles en el
resumen, el recomendador, el asistente y el grafo. Los documentos nuevos sin
clasificar solo se procesan desde el perfil de Dirección porque todavía no
tienen un nivel de acceso asignado. El selector de rol es una simulación para
el prototipo, no un mecanismo de autenticación.

El grafo se construye con NetworkX y se exporta como HTML interactivo a
`evidencias/grafo_conocimiento.html`. En el navegador se pueden mover y acercar
los nodos, resaltar sus relaciones al seleccionarlos y consultar metadatos al
pasar el puntero. Los documentos se conectan con su área, tipo documental,
clasificación y conceptos temáticos reconocidos mediante un vocabulario de
términos y sinónimos mantenido en `src/grafo.py`. La opción `--rol` filtra los
documentos antes de generar la vista, usando las mismas reglas de acceso que el
resto del sistema; por defecto se usa el rol Colaborador. Los documentos de
`data/nuevos` no se incluyen hasta
que se clasifiquen y tengan metadatos de acceso.

## Resultados del clasificador

Evaluación por validación cruzada de cinco particiones sobre los 45 documentos.

| Métrica | Valor |
| --- | --- |
| Exactitud | 0.956 |
| Precisión (macro) | 0.958 |
| Recall (macro) | 0.956 |
| F1 (macro) | 0.955 |

Comparación de los modelos evaluados, con el mismo TF-IDF y las mismas
particiones:

| Modelo | Exactitud | Precisión | Recall | F1 |
| --- | --- | --- | --- | --- |
| Naive Bayes multinomial | 0.911 | 0.915 | 0.911 | 0.908 |
| Naive Bayes complementario | 0.956 | 0.960 | 0.956 | 0.954 |
| **Regresión logística** | **0.956** | **0.958** | **0.956** | **0.955** |

La diferencia que importa está entre el Naive Bayes multinomial y los otros
dos. Los documentos del corpus mencionan conceptos de otras áreas, y Naive
Bayes supone que las palabras son independientes: trata igual a "proyecto",
que aparece en las cinco áreas, y a "ticket", que casi solo aparece en
Soporte.

Entre el Naive Bayes complementario y la regresión logística hay un empate.
Se conservó la regresión logística porque sus coeficientes expresan cuánto
empuja cada palabra hacia un área frente a las demás, que es la lectura de la
tabla de palabras decisivas, y porque ya estaba integrada en el resto del
sistema.

## Resultados del recomendador

Proporción de recomendaciones que pertenecen a la misma área que el documento
consultado: 0.889 en la primera, 0.844 en las tres primeras y 0.791 en las
cinco primeras.

La métrica mide consistencia, no utilidad. Los casos en que el documento más
parecido pertenece a otra área son recomendaciones correctas y además las más
valiosas: quien diseña la base de datos sí necesita la política de respaldos, y
quien documenta la API sí necesita saber qué preguntan los clientes. El
problema de NovaTech es que el conocimiento está encerrado por área, así que
las recomendaciones que cruzan áreas son las que aportan más.

## Resultados del chatbot

Banco de 18 preguntas: 14 con respuesta en el repositorio y 4 sin ella.

| Métrica | Resultado |
| --- | --- |
| Cita el documento correcto | 13 / 14 (92.9 %) |
| Admite no saber cuando no hay respuesta | 4 / 4 (100 %) |
| Filtraciones de documentos restringidos | 0 en 144 consultas |

La prueba de confidencialidad repite el banco completo con los ocho roles y
verifica que ninguna respuesta cite un documento que ese rol no puede
consultar.

Dos decisiones salieron de medir, no de suponer:

- **Buscar primero el documento y después el párrafo.** Buscar directamente
  entre los 135 párrafos acertaba 10 de 14; buscar primero entre los 45
  documentos acierta 13. Un párrafo suelto tiene poca evidencia y una palabra
  coincidente lo dispara.
- **Descartar los interrogativos y reducir las palabras a su raíz.** Sin esto,
  "¿quién ganó el mundial?" empataba con "quién aprueba los entregables", y
  "¿cómo cancelo un CFDI?" no encontraba el documento que habla de
  "cancelación".

## Clasificación de la información y control de acceso

Cada documento tiene un nivel de confidencialidad, y cada rol ve únicamente lo
que le corresponde. La regla de los documentos confidenciales sale de la
ontología: un rol consulta lo confidencial del área en la que trabaja.

| Nivel | Quién lo consulta | Documentos |
| --- | --- | --- |
| Pública | Clientes y público general | 4 |
| Interna | Cualquier colaborador de NovaTech | 25 |
| Confidencial | Solo los roles del área del documento | 16 |

| Rol | Documentos visibles |
| --- | --- |
| Cliente externo | 4 |
| Colaborador | 29 |
| Especialista de RH | 30 |
| Agente de soporte | 30 |
| Desarrollador | 32 |
| Analista de seguridad | 34 |
| Líder de proyecto | 35 |
| Dirección | 45 |

El filtro se aplica en los tres módulos: el chatbot, la búsqueda y el
recomendador. A un cliente externo no se le informa siquiera que existen
documentos restringidos.

## Limitaciones conocidas

- TF-IDF empareja palabras, no significados. "¿Quién aprueba el paso a
  producción?" no alcanza el umbral, porque el documento que lo responde usa
  otras palabras; el sistema prefiere admitir que no sabe antes que responder
  con un documento equivocado.
- Dentro del documento correcto, el párrafo elegido no siempre es el que trae
  el dato exacto. La respuesta cita el documento, de modo que el usuario puede
  abrirlo completo.
- El corpus tiene 45 documentos. Una diferencia de dos centésimas en las
  métricas del clasificador equivale a un solo documento.

## Caso de estudio

Proyecto de la materia Sistemas y tecnologías de administración del
conocimiento. NovaTech Soluciones y sus documentos son ficticios.
