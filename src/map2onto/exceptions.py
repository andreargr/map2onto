# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrea Riquelme
"""Exceptions raised by map2onto."""

from __future__ import annotations

from typing import List, Optional


class Map2OntoError(Exception):
    """Base class for every error raised by this package."""


class InvalidInputError(Map2OntoError, ValueError):
    """An argument is empty, malformed or out of its allowed range."""


class LimitExceededError(InvalidInputError):
    """Too many entities, relations, ontology IDs or distinct values in one call."""


class UnknownModelError(InvalidInputError):
    """The requested ``model_key`` is not enabled in this ``Map2Onto`` instance."""


class ColumnNotFoundError(InvalidInputError):
    """
    The requested column does not exist in the table.

    Attributes:
        column: The column that was requested.
        available: The columns that exist in the table.
    """

    def __init__(self, column: str, available: List[str]) -> None:
        self.column = column
        self.available = list(available)
        super().__init__(f"Column '{column}' not found. Available columns: {self.available}")


class NoOntologiesError(Map2OntoError):
    """No ontologies have been loaded yet, so there is nothing to search."""


class OntologyNotFoundError(Map2OntoError):
    """
    One or more ontology IDs do not exist in the database.

    Attributes:
        missing: The IDs that were not found.
        available: The IDs that are loaded.
    """

    def __init__(self, missing: List[str], available: Optional[List[str]] = None) -> None:
        self.missing = list(missing)
        self.available = list(available or [])
        msg = f"Ontology not found: {', '.join(self.missing)}."
        if available is not None:
            msg += f" Loaded ontologies: {self.available or 'none'}."
        super().__init__(msg)


class OntologyParseError(Map2OntoError):
    """An ontology file could not be parsed as RDF/OWL in any supported format."""


class ModelLoadError(Map2OntoError):
    """The embedding model or its dependencies (PyTorch, sentence-transformers) could not be loaded."""


class DatabaseConnectionError(Map2OntoError):
    """Neo4j could not be reached or rejected the credentials."""
