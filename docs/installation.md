# Installation

## Requirements

- **Python 3.9** or later.
- About **1 GB of disk** for PyTorch and the embedding model. The default
  model is downloaded from Hugging Face the first time it is used (about
  90 MB) and cached afterwards.
- **Optional:** Neo4j 5.26 or later, only if you choose the Neo4j storage
  backend. By default map2onto stores everything in a local folder and needs
  no server.

## 1. Install the package

From a Git repository:

```bash
pip install "git+https://github.com/andreargr/map2onto.git"
```

From a wheel:

```bash
pip install map2onto-0.1.0-py3-none-any.whl
```

This installs `rdflib`, `sentence-transformers` (with PyTorch), `numpy`,
`pandas` and `openpyxl`. To use Neo4j as well, add the `neo4j` extra:

```bash
pip install "map2onto-0.1.0-py3-none-any.whl[neo4j]"
```

!!! tip "CPU-only machines"
    `pip` may install a large CUDA build of PyTorch. On machines without a
    GPU, install the CPU build first to save several GB:

    ```bash
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install map2onto-0.1.0-py3-none-any.whl
    ```

## 2. Choose where to store your ontologies

### Local folder (default, nothing else to install)

```python
from map2onto import Map2Onto

rag = Map2Onto.local("my_index/")   # created if it does not exist
```

The index is a normal folder: copy it to another computer or share it, and
`Map2Onto.local()` on that folder sees the same ontologies. See
[Configuration › Storage backends](configuration.md#storage-backends) for
details and limits.

### Neo4j (optional)

Use Neo4j if you already have one or want several applications to share the
same database. Install the extra (see above) and start Neo4j 5.26+, for
example with the compose file in `examples/`:

```yaml
services:
  neo4j:
    image: neo4j:5.26
    ports:
      - "7474:7474"   # browser
      - "7687:7687"   # bolt
    environment:
      NEO4J_AUTH: neo4j/change-this-password
    volumes:
      - map2onto-neo4j-data:/data
volumes:
  map2onto-neo4j-data:
```

```bash
docker compose -f examples/docker-compose.yml up -d
```

Then connect with arguments or environment variables:

| Variable | Default |
|---|---|
| `NEO4J_URI` | `bolt://localhost:7687` |
| `NEO4J_USER` | `neo4j` |
| `NEO4J_PASSWORD` | *(required)* |

```python
rag = Map2Onto.neo4j("bolt://localhost:7687", "neo4j", "change-this-password")
```

On start-up, `Map2Onto` checks the connection and creates the indexes and
constraints it needs. Running it again is safe: nothing is recreated.

## 3. Check the installation

The repository includes a script that loads two small example ontologies,
runs every query with the real model, and deletes what it loaded:

```bash
python examples/smoke_test.py            # local backend, in a temporary folder
python examples/smoke_test.py --neo4j    # your Neo4j (reads NEO4J_* variables)
```

```
Backend: local
Loading example ontologies (first run downloads the model)...
  OK    load smoke-clinic
  OK    load smoke-billing
  ...
All checks passed in ...s.
```

With Neo4j, the script only touches the ontologies it creates
(`smoke-clinic` and `smoke-billing`).

## Development install

```bash
git clone https://github.com/andreargr/map2onto.git && cd map2onto
pip install -e ".[dev,docs]"
pytest                 # unit and end-to-end tests (no Neo4j or model needed)
mkdocs serve           # this documentation at http://127.0.0.1:8000
```

The test suite runs without Neo4j or the real model: it uses the local
backend, an in-memory store that reproduces Neo4j's behaviour, and a
deterministic encoder.

## Troubleshooting

### `WinError 1114 ... c10.dll` on Windows

PyTorch, which runs the embedding model, failed to start. map2onto reports
it as `ModelLoadError`. Check PyTorch on its own:

```powershell
python -c "import torch; print(torch.__version__)"
```

- **If that works**, the error only appears when PyTorch is loaded after
  other libraries. map2onto already imports PyTorch first on Windows, so
  make sure `import map2onto` comes **before** `import pandas`, `numpy` or
  GUI libraries in your own scripts.
- **If that fails too**, the PyTorch installation is the problem:
    1. Install the latest *Microsoft Visual C++ Redistributable* (x64).
    2. Reinstall the CPU build of PyTorch:
       ```powershell
       python -m pip uninstall -y torch
       python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
       ```
    3. Restart the terminal (or PyCharm) and test again.

Using a dedicated virtual environment (`python -m venv .venv`) instead of
the global Python also avoids clashes with other installed packages.

### `ModelLoadError: Could not load the embedding model`

The first use downloads the model from Hugging Face, so the machine needs
internet access. Without it, download the model elsewhere and pass it with
`encoders={"minilm": SentenceTransformer("/path/to/model")}`.

### `ImportError: cannot import name 'Map2Onto' from 'map2onto' (unknown location)`

The Python running your script does not have map2onto installed, and it
found a *folder* called `map2onto` instead (for example the unzipped
source code). Install the wheel into that same interpreter with
`python -m pip install map2onto-0.1.0-py3-none-any.whl`. In PyCharm, check
*Settings › Project › Python Interpreter*.
