# Configuration

All settings are arguments of [`Map2Onto`](reference.md#map2onto.Map2Onto).

## Storage backends

map2onto stores the extracted ontologies and their embeddings either in a
**local folder** or in **Neo4j**. Both give **identical results**: the local
backend computes similarity on the same scale as Neo4j
(`0.5 × (1 + cosine)`), so thresholds mean the same in both.

| | Local folder (default) | Neo4j |
|---|---|---|
| Install | Nothing else | `pip install "map2onto[neo4j]"` + a Neo4j 5.26+ server |
| Create | `Map2Onto.local("my_index/")` | `Map2Onto.neo4j(uri, user, password)` |
| Search | Exact, in memory with NumPy | Neo4j functions and vector index |
| Several users writing at once | No | Yes |
| Share | Copy the folder | Share the server |
| Browse the data | Files (JSON + NumPy) | Neo4j Browser |

### Local folder

```python
from map2onto import Map2Onto

rag = Map2Onto.local("my_index/")
```

- The folder is created if needed. An existing **non-empty** folder must
  already be a map2onto index (it contains `map2onto-index.json`), so map2onto
  never writes into, or deletes from, an unrelated folder.
- Each ontology is a sub-folder with its summary and one `.npy` file of
  vectors per model. Files are written atomically, so an interruption never
  leaves a half-written file.
- Vectors are loaded into memory on first use. As a guide, measured on one
  machine with the default model:

    | Classes in the index | Disk | First query (loads from disk) | Later queries |
    |---|---|---|---|
    | 10,000 | 16 MB | ~20 ms | <1 ms |
    | 100,000 | 160 MB | ~0.3 s | ~10 ms |
    | 300,000 | 490 MB | ~0.9 s | ~40 ms |

- Use one process at a time per index folder: two programs loading
  ontologies into the same folder simultaneously can overwrite each
  other's changes. Reading from several processes is fine.

### Neo4j

```python
rag = Map2Onto.neo4j(
    uri="bolt://localhost:7687",    # default: $NEO4J_URI
    user="neo4j",                   # default: $NEO4J_USER
    password="...",                 # default: $NEO4J_PASSWORD (required)
    database=None,                  # default database of the server
)
```

`Map2Onto` checks the connection on start-up and raises
`DatabaseConnectionError` with a clear message if it fails, or if the
`neo4j` package is not installed. The graph schema is the same as the
original Ontology RAG API's, so a database loaded by either can be read by
the other.

Ontology IDs are global within a database. When several people share one
Neo4j server, give each of them a **separate database** (Neo4j Enterprise),
run one instance per user, or agree on ID prefixes.

### Choosing automatically

`Map2Onto(...)` without `.local` / `.neo4j` picks the backend from its
arguments and the environment, in this order:

1. `path=...` → local folder.
2. Any Neo4j argument (`uri`, `user`, `password`, `database`) → Neo4j.
3. Environment variable `MAP2ONTO_PATH` → local folder at that path.
4. Environment variables `NEO4J_URI` or `NEO4J_PASSWORD` → Neo4j.
5. Otherwise → local folder `./map2onto_index`.

`rag.backend` tells you which one was chosen. The command-line tool follows
the same rules, with `--path` for the local folder.

Use it as a context manager, or call `close()`, to release resources.

## Embedding models

Two models are built in:

| Key | Model | Dimensions | Best for |
|---|---|---|---|
| `minilm` (default) | `sentence-transformers/all-MiniLM-L6-v2` | 384 | General vocabulary; fast |
| `biolord` | `FremyCompany/BioLORD-2023` | 768 | Biomedical and clinical terms |

Each loaded ontology is embedded with **every enabled model**; each query
uses one of them:

```python
rag = Map2Onto.local("my_index/", models=["minilm", "biolord"], default_model="biolord")

rag.load_ontologies("ontologies/")        # embeds with both models
rag.similar_entities("myocardial infarction")             # uses biolord
rag.similar_entities("invoice", model_key="minilm")       # this call only
```

Enabling a model later and reloading your ontologies only computes the
missing embeddings (status `models_added`).

### Custom models

Any sentence-transformers model can be registered with a `ModelConfig`:

```python
from map2onto import ModelConfig, Map2Onto

multilingual = ModelConfig(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    dimensions=384,
    ontology_label="OntologyEmbeddingMultiMiniLM",
    index_name="idx-embedding-multiminilm",
    class_label="ClassMultiMiniLM",
)
rag = Map2Onto.local("my_index/", models={"multi": multilingual})
```

The labels and index name must be unique per model, because they keep each
model's vectors apart in Neo4j (the local backend uses the model key). `dimensions` must match the model's output
size.

### Offline use or a local model

Pass an encoder you created yourself, for example a model stored on disk:

```python
from sentence_transformers import SentenceTransformer

rag = Map2Onto.local(
    "my_index/",
    encoders={"minilm": SentenceTransformer("/models/all-MiniLM-L6-v2")},
)
```

Any object with an `encode(texts, normalize_embeddings=True, ...)` method
that returns a NumPy array works.

## RDF predicates

[`ParserConfig`](reference.md#map2onto.ParserConfig) decides which predicates
hold labels, synonyms and descriptions. The defaults cover SKOS, RDFS,
schema.org, OBO (oboInOwl, IAO) and the NCI Thesaurus:

| Field | Default predicates |
|---|---|
| `labels` | `skos:prefLabel`, `rdfs:label`, `schema:name`, NCIt `P108` |
| `synonyms` | `skos:altLabel`, `oboInOwl:hasExactSynonym`, `hasRelatedSynonym`, `hasBroadSynonym`, `hasNarrowSynonym`, NCIt `P90`, `IAO:0000118` |
| `descriptions` | `skos:definition`, `rdfs:comment`, `IAO:0000115`, `dc:description`, NCIt `P97` |

For descriptions, the first predicate in the list that has a value is used.

```python
from map2onto import Map2Onto, ParserConfig

cfg = ParserConfig()
cfg.synonyms.append("http://www.w3.org/2004/02/skos/core#hiddenLabel")
rag = Map2Onto.local("my_index/", parser_config=cfg)
```

Configurations can also be loaded from JSON. Missing keys keep their
defaults:

```json
{
  "labels": ["http://www.w3.org/2000/01/rdf-schema#label"],
  "synonyms": ["http://www.w3.org/2004/02/skos/core#altLabel"]
}
```

```python
rag = Map2Onto.local("my_index/", parser_config=ParserConfig.from_file("parser.json"))
```

Changing the parser configuration changes what is extracted, so the next
load of each ontology recomputes it (status `updated`).

## Limits

To keep each query bounded, these limits are enforced and can be changed:

| Argument | Default | Applies to |
|---|---|---|
| `max_entities` | 200 | Entities per query, columns or distinct values per annotation |
| `max_relations` | 200 | Relations per `similar_relations` query |
| `max_ontology_ids` | 50 | Ontology IDs per query |

```python
rag = Map2Onto.local("my_index/", max_entities=1000)
```

Exceeding a limit raises `LimitExceededError`.

## Logging

map2onto logs through the standard `logging` module under the `map2onto`
logger. To see loading progress:

```python
import logging
logging.basicConfig(level=logging.INFO)
```
