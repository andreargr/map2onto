# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrea Riquelme
"""
map2onto: map your data to existing ontologies.

Load your own OWL/RDF ontologies into a local index or Neo4j and search them
semantically: ontology recommendation, entity and relation mapping, and table
annotation.
"""

import sys as _sys

if _sys.platform == "win32":  # pragma: no cover - Windows only
    # On Windows, PyTorch can fail with "WinError 1114 ... c10.dll" when it is
    # imported after other libraries that load conflicting DLLs. Importing it
    # first avoids that. Any real installation problem is reported later, when
    # the model is loaded.
    try:
        import torch as _torch  # noqa: F401
    except Exception:
        pass

from .config import AVAILABLE_MODELS, DEFAULT_MODEL_KEY, ModelConfig, ParserConfig
from .exceptions import (
    ColumnNotFoundError,
    DatabaseConnectionError,
    InvalidInputError,
    LimitExceededError,
    ModelLoadError,
    NoOntologiesError,
    OntologyNotFoundError,
    OntologyParseError,
    Map2OntoError,
    UnknownModelError,
)
from .rag import Map2Onto

__version__ = "0.1.0"

__all__ = [
    "Map2Onto",
    "ParserConfig",
    "ModelConfig",
    "AVAILABLE_MODELS",
    "DEFAULT_MODEL_KEY",
    "Map2OntoError",
    "InvalidInputError",
    "LimitExceededError",
    "UnknownModelError",
    "ColumnNotFoundError",
    "NoOntologiesError",
    "OntologyNotFoundError",
    "OntologyParseError",
    "DatabaseConnectionError",
    "ModelLoadError",
    "__version__",
]
