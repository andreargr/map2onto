# Querying

Three methods take a text, either a PlantUML diagram or free text, and
search your loaded ontologies:

| Method | Answers |
|---|---|
| [`similar_ontologies`](#recommending-ontologies) | Which of my ontologies fit this data model? |
| [`similar_entities`](#mapping-entities-to-classes) | Which class corresponds to each of my entities? |
| [`similar_relations`](#mapping-relations-and-attributes-to-properties) | Which property corresponds to each relation and attribute? |

All results are plain `dict`s that can be serialised to JSON directly.

## Input formats

### PlantUML

The input is treated as PlantUML when it contains tokens such as
`@startuml`, `class `, `entity `, `--`, `..` or `::`.

```python
plantuml = """
@startuml
class Patient {
  name : string
  birthDate : date
}
class Visit {
  visitDate : dateTime
}
Patient -- Visit : has visit
@enduml
"""
```

From this diagram map2onto extracts:

- **Entities** from `class X { ... }` and `entity "X" { ... }` blocks:
  `Patient`, `Visit`.
- **Relations** from associations: `Patient -- Visit : has visit`.
- **Attributes** from `name : type` lines inside class bodies.

### Free text

Items separated by commas, semicolons or new lines:

```python
"Patient, Visit; Diagnosis"
"Person works at Company\nPatient has Visit"
```

## Choosing which ontologies to search

`similar_entities` and `similar_relations` accept `ontology_ids` as a list or
a comma-separated string. When omitted, **all loaded ontologies** are
searched:

```python
rag.similar_entities("Patient")                         # all ontologies
rag.similar_entities("Patient", ["clinic", "snomed"])   # only these
rag.similar_entities("Patient", "clinic,snomed")        # same
```

An ID that is not loaded raises `OntologyNotFoundError`, which lists the
available IDs.

## Recommending ontologies

```python
result = rag.similar_ontologies(plantuml, include_class_matches=True, top_k=5)
```

### `per_class` mode (default)

Each input class is compared with every class of every ontology. An
ontology **covers** an input class when one of its classes reaches
`class_score_threshold` (default 0.8). Ontologies are ranked by the number
of covered classes, with ties broken by the best score.

```python
rag.similar_ontologies(
    plantuml,
    minimum_class_coverage=2,       # must cover at least 2 input classes
    class_score_threshold=0.75,
    include_class_matches=True,
    blacklist=["deprecated_onto"],
    top_k=5,
)
```

```json
{
  "search_mode_used": "per_class",
  "is_plantuml": true,
  "entities_count": 2,
  "relations_count": 1,
  "warnings": [],
  "results": [
    {
      "ontologyId": "clinic",
      "covered_classes_count": 2,
      "class_matches": [
        {"input_class": "Patient",
         "matches": [{"class_id": "http://example.org/clinic#Patient", "labels": ["Patient"], "score": 0.97}]}
      ]
    }
  ]
}
```

### `ontology` mode

The whole input is compared with one summary embedding per ontology, using
Neo4j's vector index. It is faster and accepts any text, but is less
precise for individual terms.

```python
rag.similar_ontologies("invoices, payments and customers", search_mode="ontology", top_k=3)
```

```json
{"search_mode_used": "ontology",
 "results": [{"ontologyId": "billing", "filename": "billing.ttl", "score": 0.81}],
 "...": "..."}
```

## Mapping entities to classes

```python
result = rag.similar_entities(
    "Patient, Doctor",
    ontology_ids="clinic",
    top_class_per_entity=3,
    score_threshold=0.6,
    include_individuals=True,
    context=True,
)
```

```json
{
  "is_plantuml": false,
  "warnings": [],
  "ontologies": [
    {
      "ontology_id": "clinic",
      "score_threshold": 0.6,
      "mapping": {
        "Patient": [
          {
            "score": 1.0,
            "class": {
              "iri": "http://example.org/clinic#Patient",
              "label": ["Patient"],
              "comment": "A person who receives medical care"
            },
            "individuals": []
          }
        ],
        "Doctor": [
          {"score": 0.93, "class": {"iri": "http://example.org/clinic#Physician", "label": ["Physician"], "comment": ""},
           "individuals": []}
        ]
      }
    }
  ],
  "context": [
    {"id": "http://example.org/clinic#Patient", "label": ["Patient"], "synonyms": ["Client"], "...": "..."}
  ]
}
```

- `individuals` appears with `include_individuals=True`: the individuals
  of the matched class, ranked by similarity to the entity.
- `context` appears with `context=True`: the full extracted metadata of
  every matched class, without duplicates.
- With `timing=True`, a `timing` list adds one entry per ontology with
  `encoding_seconds`, `search_seconds` and `total_seconds`.

Iterating over the result:

```python
for onto in result["ontologies"]:
    for entity, matches in onto["mapping"].items():
        if not matches:
            print(f"[{onto['ontology_id']}] {entity}: no match")
        for m in matches:
            print(f"[{onto['ontology_id']}] {entity} -> {m['class']['iri']} ({m['score']:.2f})")
```

## Mapping relations and attributes to properties

```python
result = rag.similar_relations(plantuml, "clinic", top_property_per_relation=2)
```

- **Relations** (PlantUML associations, or each free-text item) are matched
  against **object properties**. Each property is represented by several
  texts combining its domain, label, range and definition, and the best one
  counts.
- **Attributes** (PlantUML only) are matched against **data properties**,
  keeping only candidates whose datatype family (number, temporal, string)
  matches the attribute type.

```json
{
  "is_plantuml": true,
  "warnings": [],
  "ontologies": [
    {
      "ontology_id": "clinic",
      "relations": [
        {
          "raw_relation": "Patient -- Visit : has visit",
          "query_text": "patient has visit visit",
          "matches": [
            {
              "domain": {"iri": "http://example.org/clinic#Patient", "label": "Patient"},
              "property": {"iri": "http://example.org/clinic#hasVisit", "label": "has visit", "definition": ""},
              "range": {"iri": "http://example.org/clinic#Visit", "label": "Visit"},
              "score": 0.95,
              "matched_field": "composite",
              "matched_text": "Patient has visit Visit"
            }
          ]
        }
      ],
      "properties": [
        {
          "class_name": "Patient",
          "attribute_name": "birthDate",
          "attribute_type": "date",
          "matches": [
            {
              "domain_label": "Patient",
              "domain_iri": "http://example.org/clinic#Patient",
              "property": {"iri": "http://example.org/clinic#birthDate", "label": "birth date", "definition": ""},
              "range_label": "http://www.w3.org/2001/XMLSchema#date",
              "score": 0.91,
              "matched_field": "composite",
              "matched_text": "Patient birth date"
            }
          ]
        }
      ]
    }
  ]
}
```

- `matched_field` is the kind of text that matched best: `token`,
  `composite`, `definition` or `semantic`.
- Properties without a usable domain have an empty domain.
- `topk_index` (5-200, default 30) is how many candidates are considered
  before aggregation. Raise it if expected properties are missing.
- The property index of each ontology is built on first use and cached in
  memory until the ontology changes, so later queries are much faster.

## About scores

!!! warning "Class scores use Neo4j's similarity scale"
    Class and ontology scores come from Neo4j, which reports cosine
    similarity rescaled to [0, 1] as **0.5 × (1 + cosine)**. On this
    scale, **0.5 means unrelated** (cosine 0), not "half similar".

    | Neo4j score | Cosine | Typical meaning with the default model |
    |---|---|---|
    | 1.0 | 1.0 | Identical text |
    | ~0.9 | ~0.8 | Very close (synonyms, exact label) |
    | ~0.75 | ~0.5 | Related |
    | 0.5 | 0.0 | Unrelated |

    The default `score_threshold=0.5` therefore filters almost nothing,
    which is useful to always get candidates but means low-scoring matches
    should be read with care. Raise it to around 0.7–0.8 to keep only
    plausible matches. The defaults are the same as in the original Ontology
    RAG API so that results stay comparable.

    Scores of **properties** (`similar_relations`) and **individuals** are
    computed in memory as plain cosine similarity, in [-1, 1].

Scores of class matches include the lexical boost: up to **+0.15** when a
class label is an exact or near-exact match for the query (after
CamelCase and snake_case normalisation), capped at 1.0.

**Thresholds apply to the final score**, the same one you see in the
results, including the boost. A class whose label matches your term
exactly is therefore kept even when its embedding alone scores a bit
lower, which happens with classes that have many individuals or a long
description, because their embedding is an average of all those texts.

!!! tip "Choosing a threshold"
    In a test with two small ontologies and the default `minilm` model,
    correct first candidates for single terms scored **0.81–1.0** and wrong
    ones **0.72–0.78**, so `score_threshold=0.8` separated them cleanly.
    Check the value with your own ontologies. Second and later candidates
    are weaker: when you ask for several, compare their scores with the first one.
