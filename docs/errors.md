# Error handling

All exceptions raised by map2onto inherit from `Map2OntoError`.

```
Map2OntoError
├── InvalidInputError (also a ValueError)   empty text, out-of-range argument...
│   ├── LimitExceededError                  too many entities / relations / IDs / values
│   ├── UnknownModelError                   model_key not enabled
│   └── ColumnNotFoundError                 column missing in the table (.column, .available)
├── NoOntologiesError                       nothing loaded yet
├── OntologyNotFoundError                   unknown ontology IDs (.missing, .available)
├── OntologyParseError                      file is not valid RDF/OWL
├── ModelLoadError                          PyTorch or the embedding model could not be loaded
└── DatabaseConnectionError                 Neo4j unreachable, wrong credentials or neo4j not installed
```

Two more standard exceptions can occur: `FileNotFoundError` for missing
files, and Neo4j driver errors (`neo4j.exceptions.*`) for database problems
after the connection was established, such as a Neo4j version without
vector support.

## Typical causes

| Exception | Typical cause | Fix |
|---|---|---|
| `DatabaseConnectionError` | Neo4j not running, wrong URI or password, or the `neo4j` package is missing | Check `NEO4J_*` variables and `docker ps`; `pip install "map2onto[neo4j]"`; or use `Map2Onto.local(...)` |
| `InvalidInputError` ("not a map2onto index") | The local index path is a non-empty folder that is not an index | Choose a new or empty folder |
| `NoOntologiesError` | Querying before loading | `rag.load_ontologies(...)` |
| `OntologyNotFoundError` | Typo in an ID | `e.available` lists the loaded IDs |
| `OntologyParseError` | Not RDF, or corrupt file | Open it in Protégé or `rdfpipe` to check |
| `ModelLoadError` | PyTorch broken, or no internet on first use | See [Installation › Troubleshooting](installation.md#troubleshooting) |
| `UnknownModelError` | `model_key` not passed in `models=` | Enable it when creating `Map2Onto` |
| `ColumnNotFoundError` | Wrong column name (case matters) | `e.available` lists the columns |
| `LimitExceededError` | Input too large | Split it, or raise the [limit](configuration.md#limits) |
| `InvalidInputError` | Empty text, argument out of range | The message names the argument and its range |

## Example

```python
from map2onto import (
    ColumnNotFoundError, DatabaseConnectionError, NoOntologiesError,
    OntologyNotFoundError, Map2Onto, Map2OntoError,
)

try:
    rag = Map2Onto.neo4j()          # or Map2Onto.local("my_index/"), which needs no server
except DatabaseConnectionError as e:
    raise SystemExit(f"Is Neo4j running? {e}")

try:
    result = rag.annotate_rows("patients.csv", "Diagnosis", ontology_ids="clinic")
except ColumnNotFoundError as e:
    print("Choose one of:", e.available)
except OntologyNotFoundError as e:
    print("Unknown:", e.missing, "- loaded:", e.available)
except NoOntologiesError:
    rag.load_ontologies("ontologies/")
except Map2OntoError as e:
    print("Error:", e)
```

When loading several files, parse errors do not stop the batch:
`load_ontologies` reports them with `status="failed"` and an `error`
message. Pass `raise_on_error=True` to stop at the first failure instead.
