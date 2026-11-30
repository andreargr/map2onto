# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project uses [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-11-30

First public release.

### Added

- `Map2Onto` class to load your own ontologies (OWL/RDF: Turtle, RDF/XML,
  N-Triples, JSON-LD…) and query them: `load_ontology`, `load_ontologies`,
  `list_ontologies`, `get_ontology_summary`, `delete_ontology`, `reset`.
- Incremental loading: unchanged files are skipped, changed files are
  updated (embeddings of removed classes are deleted) and new models are
  added to ontologies that are already loaded.
- Two storage backends with the same scores:
    - **local folder** (default, `Map2Onto.local(path)`): embeddings stored
      on disk and searched with NumPy, no server needed;
    - **Neo4j** (optional, `pip install "map2onto[neo4j]"`,
      `Map2Onto.neo4j(uri, user, password)`) with vector indexes.
  `Map2Onto(...)` chooses the backend from its arguments and the
  `MAP2ONTO_PATH` / `NEO4J_*` environment variables.
- Queries:
    - `similar_ontologies` (per class or whole ontology),
    - `similar_entities` (terms → classes),
    - `similar_relations` (PlantUML diagrams or free text → object and data
      properties).
- Table annotation (DataFrames, CSV/TSV/Excel files):
    - `annotate_columns` matches column names to classes and, with
      `include_properties=True`, to **data properties** whose range is
      compatible with the column's inferred datatype; properties with
      several domains (e.g. `owl:unionOf`) are returned once with all their
      domains;
    - `annotate_rows` matches cell values to classes and individuals;
    - `recommend_ontologies` ranks the loaded ontologies by coverage of a
      table (reproducible with `random_state`).
- Embedding models `minilm` (default) and `biolord`, or any
  sentence-transformers model; several models per index.
- Lexical boost for near-exact label matches. Score thresholds apply to the
  final score shown in the results.
- Configurable RDF predicates for labels, synonyms and descriptions.
  Classes without any text are embedded from their IRI local name.
- `map2onto` command-line tool: `load`, `list`, `entities`, `delete`,
  `reset`.
- Typed errors (`Map2OntoError` and subclasses). Model or PyTorch failures
  raise `ModelLoadError` before anything is written, so an ontology is
  never left half-loaded.
- On Windows, PyTorch is imported first to avoid the `WinError 1114`
  (`c10.dll`) DLL conflict.
