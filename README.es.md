# map2onto

*[English](README.md) | Español*

**Relaciona tus datos con ontologías que ya existen.** Carga tus propias
ontologías OWL/RDF y descubre qué clases y propiedades corresponden a tus
términos, modelos UML y tablas, desde Python o desde la terminal:

- **Recomendar ontologías** para un diagrama PlantUML o una lista de términos.
- **Mapear entidades** a clases, y **relaciones y atributos** a propiedades
  de objeto y de datos.
- **Anotar tablas**: mapear las cabeceras o los valores de un DataFrame,
  un CSV o un Excel a clases y propiedades de datos de las ontologías.

Las ontologías se procesan con rdflib, se convierten en embeddings con
sentence-transformers y se guardan en una **carpeta local** (sin servidor)
o, si lo prefieres, en Neo4j 5.26 o superior. Todo se ejecuta en tu
ordenador.

## Instalación

```bash
pip install "git+https://github.com/andreargr/map2onto.git"
```

No necesitas nada más. Si prefieres guardar las ontologías en Neo4j en
lugar de en una carpeta, instala el extra y arranca un Neo4j 5.26+ (por
ejemplo con `docker compose -f examples/docker-compose.yml up -d`):

```bash
pip install "map2onto[neo4j] @ git+https://github.com/andreargr/map2onto.git"
```

## Uso rápido

```python
from map2onto import Map2Onto

with Map2Onto.local("mi_indice/") as rag:    # o Map2Onto.neo4j(uri, usuario, contraseña)
    rag.load_ontologies("mis_ontologias/")      # procesa y guarda (los ficheros sin cambios se saltan)

    rag.list_ontologies()
    rag.similar_ontologies("Patient, Visit, Diagnosis")
    rag.similar_entities("Patient, Doctor", top_class_per_entity=3)
    rag.similar_relations("Patient has visit Visit")
    rag.annotate_columns("pacientes.csv")
    rag.annotate_rows("pacientes.xlsx", column_name="diagnosis", include_individuals=True)
```

Desde la terminal:

```bash
map2onto --path mi_indice load mis_ontologias/
map2onto --path mi_indice list
map2onto --path mi_indice entities "Patient, Doctor"
map2onto --path mi_indice delete mi_ontologia
```

Para comprobar que todo funciona con las ontologías de ejemplo incluidas:

```bash
python examples/smoke_test.py           # añade --neo4j para probar tu Neo4j
```

## Características

| | |
|---|---|
| **Sin servidor** | Por defecto, una carpeta local; Neo4j es opcional y da los mismos resultados |
| **Carga incremental** | Los ficheros sin cambios se saltan; al activar un modelo nuevo solo se calculan los embeddings que faltan |
| **Varios modelos** | `minilm` (general, por defecto), `biolord` (biomédico) o cualquier modelo de sentence-transformers |
| **Predicados RDF configurables** | SKOS, RDFS, schema.org, OBO y NCIt de serie |
| **PlantUML o texto libre** | Se extraen entidades, asociaciones y atributos de los diagramas |
| **Anotación de tablas** | DataFrames, CSV, TSV y Excel; columnas a clases y a propiedades de datos (comprobando el tipo con los valores); recomendación automática de ontologías |
| **Mismos resultados que la API** | Misma estructura de resultados que la API Ontology RAG y mismo esquema en Neo4j |

> **Sobre las puntuaciones.** Neo4j devuelve las puntuaciones de las clases
> como `0,5 × (1 + coseno)`, así que **0,5 significa "sin relación"**. Usa
> umbrales de 0,7–0,8 para quedarte solo con coincidencias plausibles. Lo
> explica la sección *Querying → About scores* de la documentación.

map2onto trabaja con ontologías existentes: no crea ni aprende ontologías
nuevas.

## Documentación

Documentación completa (en inglés): **https://andreargr.github.io/map2onto/** (fuentes en `docs/`). Para generarla en local:

```bash
pip install -e ".[docs]"
mkdocs serve          # http://127.0.0.1:8000
```

## Desarrollo

```bash
pip install -e ".[dev]"
pytest                # no necesita Neo4j ni descargar el modelo
```

## Licencia

[Licencia Apache 2.0](LICENSE). Consulta también [NOTICE](NOTICE).
