# Loading ontologies

## Loading files

```python
from map2onto import Map2Onto

rag = Map2Onto.local("my_index/")      # or Map2Onto.neo4j(...)

# One file
rag.load_ontology("ontologies/clinic.ttl")

# Every ontology file in a folder (add recursive=True for sub-folders)
results = rag.load_ontologies("ontologies/")

# A mix of files and folders
rag.load_ontologies(["clinic.owl", "more_ontologies/"])
```

Supported extensions: `.ttl`, `.owl`, `.rdf`, `.xml`, `.n3`, `.nt` and
`.jsonld`. The format is detected automatically: if the extension does not
match the content, the other formats are tried in turn.

Each call returns one result per file:

```python
{
    "ontology_id": "clinic",
    "filename": "clinic.ttl",
    "status": "created",
    "class_count": 5,
    "object_property_count": 3,
    "data_property_count": 3,
    "models": ["minilm"],     # models embedded in this call
}
```

| `status` | Meaning |
|---|---|
| `created` | New ontology, stored and embedded |
| `updated` | The content changed: everything was recomputed |
| `models_added` | Content unchanged, but a newly enabled model was missing and was computed |
| `unchanged` | Same content and all models present: nothing was done |
| `failed` | Only from `load_ontologies`: the file could not be parsed. `error` explains why |

## Ontology IDs

The ID is the file name without extension (`clinic.ttl` → `clinic`). You
can choose another one:

```python
rag.load_ontology("downloads/v2/clinic.ttl", ontology_id="clinic-v2")
```

Loading a file with an ID that already exists **replaces** that ontology.
If two files in one `load_ontologies` call share a name, the last one wins
and a warning is logged.

## Incremental loading

Loading is safe to repeat. Every ontology stores a hash of its extracted
content:

- If the content is unchanged and all enabled models are embedded, the
  file is skipped (`unchanged`). This is fast.
- If you enable a new model (see [Configuration](configuration.md#embedding-models)),
  only the missing embeddings are computed (`models_added`).
- If the content changed, the ontology is recomputed (`updated`), and
  embeddings of classes that no longer exist are removed.

Use `force=True` to recompute everything regardless.

The hash is computed on the **extracted** content (classes, labels,
properties...), not on the raw file. Reformatting a file or changing a
comment that map2onto does not read does not trigger a recomputation.

## What is extracted

For every named `owl:Class`:

| Field | Source |
|---|---|
| `id` | The class IRI |
| `label` | All values of the label predicates (`rdfs:label`, `skos:prefLabel`...) |
| `synonyms` | All values of the synonym predicates (`skos:altLabel`, `oboInOwl:hasExactSynonym`...) |
| `comment` | The first value found among the description predicates (`skos:definition`, `rdfs:comment`...) |
| `individuals` | Resources typed with the class, with their preferred label |
| `objectProperties` / `dataProperties` | Properties whose `rdfs:domain` is the class |

The exact predicates are configurable, see
[Configuration](configuration.md#rdf-predicates).

Some details:

- A domain declared as `owl:unionOf (A B)` attaches the property to both `A`
  and `B`.
- Properties without a usable domain (none, or an anonymous class other
  than a union) are kept in a special entry with an empty ID. They can
  still be matched by [`similar_relations`](querying.md#mapping-relations-and-attributes-to-properties),
  with an empty domain, but they never count as a class.
- A class without labels, synonyms, description or individuals is embedded
  using its IRI local name (`MedicalRecordNumber` → "medical record
  number"), so it can still be found.

Inspect what was extracted for an ontology:

```python
for cls in rag.get_ontology_summary("clinic"):
    print(cls["id"], cls["label"], len(cls["objectProperties"]))
```

## Listing and deleting

```python
rag.list_ontologies()
# [{"ontologyId": "clinic", "filename": "clinic.ttl", "classCount": 5, "models": ["minilm"]}, ...]

rag.ontology_ids()          # ["billing", "clinic"]
rag.delete_ontology("clinic")   # True if it existed
rag.reset()                 # deletes ALL ontologies and embeddings
```

`reset()` only deletes what this package created: the ontologies in the
index folder, or the `Ontology`, `OntologyEmbedding` and `ClassEmbedding`
nodes in Neo4j. Any other data is left untouched.

## Large ontologies

Loading time is dominated by computing embeddings, so on a CPU an ontology
with tens of thousands of classes can take several minutes; a GPU speeds it
up considerably. Pass `store_content=False` to avoid storing the raw file text, which
saves space for very large files.

## How the data is stored

**Local folder:**

```
my_index/
  map2onto-index.json
  ontologies/
    clinic-1a2b3c4d/
      meta.json          id, filename, summary hash, class count
      summary.json       what get_ontology_summary() returns
      content.txt        raw file text (unless store_content=False)
      minilm/
        ontology_vector.npy
        class_vectors.npy   one row per class
        classes.json        class IRI, labels, comment, synonyms per row
```

**Neo4j:**

```
(:Ontology {id, filename, content, summary, summary_hash, class_count})
   ├─[:HAS_EMBEDDING]──────► (:OntologyEmbedding:OntologyEmbeddingMiniLM {ontology_id, vector, model_key})
   └─[:HAS_CLASS_EMBEDDING]► (:ClassEmbedding:ClassMiniLM {class_id, ontology_id, vector, labels, comment, synonyms})
```

The Neo4j schema is the same as the one used by the original Ontology RAG
API, so databases loaded by either tool can be read by the other.
