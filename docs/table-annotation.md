# Table annotation

| Method | Annotates |
|---|---|
| `annotate_columns` | The **column headers** of a table (classes and, optionally, data properties) |
| `annotate_rows` | The **unique values** of one column |

## Inputs

The `data` argument accepts:

| Input | Example |
|---|---|
| pandas `DataFrame` | `df` |
| Path to `.csv`, `.tsv`, `.xls`, `.xlsx` | `"data/patients.xlsx"` |
| Binary file object | `open("patients.csv", "rb")` |

```python
rag.annotate_columns("patients.csv")
rag.annotate_columns("patients.csv", sep=";")                # other separator
rag.annotate_columns("patients.xlsx", sheet_name="2026")     # another sheet

import pandas as pd
rag.annotate_columns(pd.read_parquet("patients.parquet"))   # any format pandas reads
```

## Choosing the ontologies

When `ontology_ids` is given, those ontologies are used. When it is omitted,
map2onto **recommends** them first:

1. Each text (the column names, or a sample of up to `sample_size` values
   for `annotate_rows`) votes for the ontology of its best class match
   with a score of at least 0.8. A text without such a match votes for the
   ontology whose summary embedding is closest.
2. The `top_n` most-voted ontologies are used, ties included (default 2).
   `top_n=0` keeps every ontology that received a vote.

```python
rag.annotate_columns("patients.csv", ontology_ids=["clinic"])   # explicit
rag.annotate_columns("patients.csv", top_n=1)                   # best recommended one
```

You can also call the recommender directly:

```python
rag.recommend_ontologies(["patient", "visit date", "diagnosis"], top_n=2)
# ['clinic', 'billing']
```

!!! note
    Because every text votes, unrelated columns (IDs, internal codes) can
    pull in an unrelated ontology when `top_n` is 2 or more. Use `top_n=1`
    or pass `ontology_ids` when you know which ontology applies.

## Annotating column headers

```python
result = rag.annotate_columns(
    "patients.csv",
    ontology_ids="clinic",
    top_class_per_entity=2,
    score_threshold=0.7,
    show_all=True,
)
```

```json
{
  "model_key": "minilm",
  "ontologies": [
    {
      "ontology_id": "clinic",
      "score_threshold": 0.7,
      "mapping": {
        "patient": [
          {"score": 1.0, "class": {"iri": "http://example.org/clinic#Patient", "label": ["Patient"],
                                   "comment": "A person who receives medical care"}}
        ],
        "internal_code": []
      }
    }
  ]
}
```

- `show_all=True` keeps unmatched columns as empty lists; otherwise they are
  left out.
- `context=True` adds `{"description", "entities": {column: [{"ontology_id",
  "iri", "label", "comment", "score"}]}}`.
- `timing=True` adds `[{"encoding_seconds", "search_seconds", "total_seconds"}]`.

See [About scores](querying.md#about-scores) before choosing
`score_threshold`.

## Matching columns to data properties

Many columns are not things but **attributes** of things: `credits`,
`birth date`, `email`. In an ontology these are data properties
(`owl:DatatypeProperty`), not classes. Add `include_properties=True` to
look for them too:

```python
result = rag.annotate_columns("students.csv", include_properties=True,
                              score_threshold=0.8, show_all=True)
```

Each ontology gets a `property_mapping` next to the class `mapping`, and
the result reports the type inferred for each column:

```json
{
  "model_key": "minilm",
  "ontologies": [
    {
      "ontology_id": "university",
      "score_threshold": 0.8,
      "mapping": {"student": [{"score": 1.0, "class": {"iri": "...#Student", "...": "..."}}],
                  "credits": [], "birth date": []},
      "property_mapping": {
        "student": [],
        "credits": [
          {"domains": [{"iri": "...#Course", "label": "Course"}],
           "property": {"iri": "...#credits", "label": "credits", "definition": ""},
           "range_label": "http://www.w3.org/2001/XMLSchema#integer",
           "score": 1.0, "matched_field": "token", "matched_text": "credits"}
        ],
        "birth date": [
          {"domains": [{"iri": "...#Student", "label": "Student"}, {"iri": "...#Professor", "label": "Professor"}],
           "property": {"iri": "...#birthDate", "label": "birth date", "...": "..."},
           "range_label": "http://www.w3.org/2001/XMLSchema#date", "score": 1.0, "...": "..."}
        ]
      }
    }
  ],
  "column_types": {"student": "string", "credits": "number", "birth date": "temporal"}
}
```

How it works:

- **Column names are compared with the data properties** of each target
  ontology, using the same texts as
  [`similar_relations`](querying.md#mapping-relations-and-attributes-to-properties)
  (property label, domain, definition...). Properties without a domain can
  match too, with an empty `domains` list.
- **Each property appears once.** A property attached to several classes,
  for example through an `owl:unionOf` domain, is returned as a single match
  whose `domains` lists all of them, best match first.
- **The values decide which properties are allowed.** Each column's type
  is inferred from its values:

    | Values | Column type | Accepted property ranges |
    |---|---|---|
    | All numeric | `number` | `xsd:integer`, `xsd:decimal`, `xsd:double`... |
    | All dates or times | `temporal` | `xsd:date`, `xsd:dateTime`, `xsd:gYear`... |
    | Booleans | `boolean` | `xsd:boolean` |
    | Anything else | `string` | `xsd:string`, `rdf:langString`, `xsd:anyURI`... |
    | Empty column | *(none)* | any |

    Properties with no range or a generic one (`rdfs:Literal`) are always
    accepted. So a `birth date` column filled with `"unknown"` will not be
    matched to an `xsd:date` property.
- **Scores use the same scale as classes** (0.5 = unrelated, 1.0 = exact),
  including the lexical boost for exact labels, so one `score_threshold`
  works for both and you can compare them directly: if a column's best
  property scores higher than its best class, it is probably an attribute.
- `top_class_per_entity` also limits the properties per column, and
  `show_all=True` lists columns without property matches as empty lists.
- With `timing=True`, the timing entry also has `property_search_seconds`.

The option is off by default, so existing code gets exactly the same
results as before. It is only available for `annotate_columns`: cell
values are instances, not attributes.

Choosing the best match per column:

```python
result = rag.annotate_columns("students.csv", include_properties=True, score_threshold=0.8)
for onto in result["ontologies"]:
    for col in result["column_types"]:
        cls = (onto["mapping"].get(col) or [None])[0]
        prop = (onto["property_mapping"].get(col) or [None])[0]
        best = max([c for c in (cls, prop) if c], key=lambda m: m["score"], default=None)
        if best is None:
            print(f"{col}: no match")
        elif best is cls:
            print(f"{col}: class {cls['class']['iri']} ({cls['score']:.2f})")
        else:
            domains = ", ".join(d["label"] for d in prop["domains"]) or "-"
            print(f"{col}: property {prop['property']['iri']} of {domains} ({prop['score']:.2f})")
```

## Annotating cell values

```python
result = rag.annotate_rows(
    "patients.xlsx",
    column_name="diagnosis",
    ontology_ids="clinic",
    include_individuals=True,
)
```

The result has the same shape, with the unique cell values as `mapping`
keys. With `include_individuals=True`, each match lists the individuals of
the matched class ranked by similarity to the value. This is how a value
like `"Hypertension"` can be mapped both to the class *Diagnosis* and to the
individual *Hypertension*.

```json
"mapping": {
  "Hypertension": [
    {
      "score": 0.86,
      "class": {"iri": "http://example.org/clinic#Diagnosis", "label": ["Diagnosis"], "comment": "..."},
      "individuals": [
        {"iri": "http://example.org/clinic#HTN", "label": "Hypertension", "score": 1.0}
      ]
    }
  ]
}
```

- A missing column raises `ColumnNotFoundError`; its `available` attribute
  lists the real columns.
- A column with more distinct values than `max_entities` (default 200)
  raises `LimitExceededError`. Raise the limit when creating `Map2Onto`,
  or annotate a subset.
- The ontology recommendation samples values at random. Pass
  `random_state=<int>` for reproducible results.

## Results as a DataFrame

```python
import pandas as pd

def mapping_to_frame(result: dict) -> pd.DataFrame:
    rows = []
    for onto in result["ontologies"]:
        for term, matches in onto["mapping"].items():
            for rank, m in enumerate(matches, start=1):
                rows.append({
                    "ontology": onto["ontology_id"],
                    "term": term,
                    "rank": rank,
                    "class_iri": m["class"]["iri"],
                    "class_label": ", ".join(m["class"]["label"]),
                    "score": m["score"],
                })
    return pd.DataFrame(rows)

mapping_to_frame(rag.annotate_columns("patients.csv", top_class_per_entity=3)).to_csv("annotations.csv", index=False)
```
