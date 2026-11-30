# map2onto

**map2onto maps your data to existing ontologies.** Each user loads **their
own OWL/RDF ontologies** and finds which classes and properties match their
terms, UML models and tables, from Python or the command line:

- **Recommend ontologies** for a PlantUML diagram or a list of terms.
- **Map entities** (class names, terms) to ontology classes.
- **Map relations and attributes** to object and data properties.
- **Annotate tables**: map the column headers or cell values of a
  DataFrame, CSV or Excel file to ontology classes.

Everything runs on your machine: your ontologies are parsed with
[rdflib](https://rdflib.readthedocs.io), embedded with
[sentence-transformers](https://www.sbert.net) and stored in a **local
folder** (default, no server needed) or, optionally, in **Neo4j**.

## In 30 seconds

```python
from map2onto import Map2Onto

with Map2Onto.local("my_index/") as rag:
    # Parse, embed and store every ontology file in a folder
    rag.load_ontologies("my_ontologies/")

    # Query them
    rag.similar_ontologies("Patient, Visit, Diagnosis")
    rag.similar_entities("Patient, Doctor", top_class_per_entity=3)
    rag.similar_relations("Patient has visit Visit")
    rag.annotate_columns("patients.csv")
```

Or from a terminal:

```bash
map2onto --path my_index load my_ontologies/
map2onto --path my_index entities "Patient, Doctor"
```

## How it works

```
 your .ttl/.owl files ──► rdflib extraction ──► sentence-transformers ──► local folder
                          classes, labels,       one vector per class     or Neo4j
                          synonyms, properties   and per ontology

 your query ──► embedding ──► cosine search ──► lexical boost ──► results (dict)
```

1. **Loading** extracts every `owl:Class` with its labels, synonyms,
   description and individuals, plus the object and data properties
   attached to each class through `rdfs:domain`.
2. Each class gets **one embedding**: the average of the embeddings of its
   labels, synonyms, description and individual labels. Each ontology also
   gets one embedding of a text summary of all its classes.
3. **Queries** embed your terms and compare them with the stored vectors.
   Exact or near-exact label matches get a small extra boost so that the
   obvious match comes first.

map2onto works with ontologies that already exist: it does not create or
learn new ontologies from data.

## Where to go next

| I want to... | Read |
|---|---|
| Install the package (and optionally Neo4j) | [Installation](installation.md) |
| Load, update and delete ontologies | [Loading ontologies](loading.md) |
| Search my ontologies | [Querying](querying.md) |
| Annotate a spreadsheet | [Table annotation](table-annotation.md) |
| Choose local folder or Neo4j, another model, other RDF predicates | [Configuration](configuration.md) |
| Work from the terminal | [Command line](cli.md) |
| Look up a method | [API reference](reference.md) |

## License

Released under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
