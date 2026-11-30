# Command line

Installing the package adds an `map2onto` command for the most common tasks.

## Storage

Options go **before** the sub-command. Use a local index folder with
`--path` (or the `MAP2ONTO_PATH` variable), or Neo4j with the `--uri`,
`--user`, `--password`, `--database` options (or the `NEO4J_*` variables):

```bash
map2onto --path my_index list                 # local folder
export MAP2ONTO_PATH=my_index; map2onto list   # same, via the environment

export NEO4J_PASSWORD=change-this-password   # Neo4j
map2onto --database andrea list
```

With neither, the local folder `./map2onto_index` is used. The rules are
the same as in the library, see
[Configuration › Choosing automatically](configuration.md#choosing-automatically).
With Neo4j, if no password is set, the command asks for it.

| Option | Description |
|---|---|
| `--path` | Local index folder |
| `--uri`, `--user`, `--password`, `--database` | Neo4j connection |
| `--model {minilm,biolord}` | Model to enable; repeat for several (default: `minilm`) |
| `-v`, `--verbose` | Show progress logs |

## `load`

Parse, embed and store ontology files or folders.

```bash
map2onto --path my_index load ontologies/
map2onto --path my_index load clinic.ttl billing.owl
map2onto --path my_index --model minilm --model biolord load ontologies/ --recursive
```

```
CREATED    billing                        3 classes, 1 object / 1 data properties
UNCHANGED  clinic                         5 classes, 3 object / 3 data properties
FAILED     broken                         Could not parse 'broken.ttl' as RDF/OWL...
```

| Option | Description |
|---|---|
| `-r`, `--recursive` | Also search sub-folders |
| `--force` | Recompute even unchanged ontologies |
| `--no-content` | Do not store the raw file text |
| `--config parser.json` | [Parser configuration](configuration.md#rdf-predicates) |

The exit code is 1 if any file failed.

## `list`

```bash
map2onto list
```

```
billing                              3 classes   models: minilm   (billing.ttl)
clinic                               5 classes   models: minilm   (clinic.ttl)
```

## `entities`

A quick [`similar_entities`](querying.md#mapping-entities-to-classes) search.

```bash
map2onto entities "Patient, Doctor"
map2onto entities @diagram.puml --ontologies clinic --top 1 --threshold 0.8
map2onto entities "Patient" --json > result.json
```

```
== clinic
  Patient -> Patient  [1.000]  http://example.org/clinic#Patient
  Doctor -> Physician  [0.931]  http://example.org/clinic#Physician
```

`@file` reads the text from a file, for example a PlantUML diagram.

## `delete` and `reset`

```bash
map2onto delete clinic billing
map2onto reset            # asks for confirmation
map2onto reset --yes      # no confirmation, for scripts
```
