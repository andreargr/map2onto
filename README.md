# map2onto

*English | [Español](README.es.md)*

**Map your data to existing ontologies.** Load your own OWL/RDF ontologies
and find which classes and properties match your terms, UML models and
tables, from Python or the command line:

- **Recommend ontologies** for a PlantUML diagram or a list of terms.
- **Map entities** to ontology classes, and **relations/attributes** to
  object and data properties.
- **Annotate tables**: map the column headers or cell values of a
  DataFrame, CSV or Excel file to ontology classes and data properties.

Ontologies are parsed with rdflib, embedded with sentence-transformers and
stored in a **local folder** (no server needed) or, optionally, in Neo4j
5.26+. Everything runs on your machine.

## Installation

```bash
pip install "git+https://github.com/andreargr/map2onto.git"
```

That is all you need. To store ontologies in Neo4j instead of a local
folder, install the extra and start Neo4j 5.26+ (for example with
`docker compose -f examples/docker-compose.yml up -d`):

```bash
pip install "map2onto[neo4j] @ git+https://github.com/andreargr/map2onto.git"
```

## Quickstart

```python
from map2onto import Map2Onto

with Map2Onto.local("my_index/") as rag:     # or Map2Onto.neo4j(uri, user, password)
    rag.load_ontologies("my_ontologies/")       # parse, embed and store (unchanged files are skipped)

    rag.list_ontologies()
    rag.similar_ontologies("Patient, Visit, Diagnosis")
    rag.similar_entities("Patient, Doctor", top_class_per_entity=3)
    rag.similar_relations("Patient has visit Visit")
    rag.annotate_columns("patients.csv")
    rag.annotate_rows("patients.xlsx", column_name="diagnosis", include_individuals=True)
```

From the terminal:

```bash
map2onto --path my_index load my_ontologies/
map2onto --path my_index list
map2onto --path my_index entities "Patient, Doctor"
map2onto --path my_index delete my_ontology
```

Check everything with the bundled example ontologies:

```bash
python examples/smoke_test.py           # add --neo4j to test your Neo4j
```

## Main features

| | |
|---|---|
| **No server needed** | A local index folder by default; Neo4j optional, with identical results |
| **Incremental loading** | Unchanged files are skipped; enabling a new model only computes the missing embeddings |
| **Several models** | `minilm` (general, default), `biolord` (biomedical) or any sentence-transformers model |
| **Configurable RDF predicates** | SKOS, RDFS, schema.org, OBO and NCIt out of the box |
| **PlantUML or free text** | Entities, associations and attributes are extracted from diagrams |
| **Table annotation** | DataFrames, CSV, TSV and Excel; columns to classes and data properties (type-checked against the values); automatic ontology recommendation |
| **Same results as the API** | Same result shapes as the Ontology RAG API, and the same graph schema in Neo4j |

> **About scores.** Class scores come from Neo4j as `0.5 × (1 + cosine)`, so
> **0.5 means unrelated**. Use thresholds around 0.7–0.8 to keep only
> plausible matches. See *Querying → About scores* in the docs.

map2onto works with ontologies that already exist: it does not create or
learn new ones.

## Documentation

Full documentation: **https://andreargr.github.io/map2onto/** (sources in `docs/`). To build it locally:

```bash
pip install -e ".[docs]"
mkdocs serve          # http://127.0.0.1:8000
```

## Development

```bash
pip install -e ".[dev]"
pytest                # no Neo4j or model download needed
```

## License

[Apache License 2.0](LICENSE). See also [NOTICE](NOTICE).
