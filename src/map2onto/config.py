# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrea Riquelme
"""Embedding model registry and RDF parsing configuration."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Union


@dataclass(frozen=True)
class ModelConfig:
    """
    Settings of one embedding model and the Neo4j labels/indexes it uses.

    Attributes:
        model_name: Hugging Face / sentence-transformers model name or local path.
        dimensions: Size of the embedding vectors.
        ontology_label: Extra label of the ontology-level embedding nodes.
        index_name: Name of the Neo4j vector index over ontology embeddings.
        class_label: Extra label of the class-level embedding nodes.
    """

    model_name: str
    dimensions: int
    ontology_label: str
    index_name: str
    class_label: str


AVAILABLE_MODELS: Dict[str, ModelConfig] = {
    "minilm": ModelConfig(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        dimensions=384,
        ontology_label="OntologyEmbeddingMiniLM",
        index_name="idx-embedding-minilm",
        class_label="ClassMiniLM",
    ),
    "biolord": ModelConfig(
        model_name="FremyCompany/BioLORD-2023",
        dimensions=768,
        ontology_label="OntologyEmbeddingBioLORD",
        index_name="idx-embedding-biolord",
        class_label="ClassBioLORD",
    ),
}
"""Built-in models. ``minilm`` is general-purpose and fast; ``biolord`` is tuned for biomedical text."""

DEFAULT_MODEL_KEY = "minilm"


def _default_labels() -> List[str]:
    return [
        "http://www.w3.org/2004/02/skos/core#prefLabel",
        "http://www.w3.org/2000/01/rdf-schema#label",
        "http://schema.org/name",
        "http://ncicb.nci.nih.gov/xml/owl/EVS/Thesaurus.owl#P108",
    ]


def _default_synonyms() -> List[str]:
    return [
        "http://www.w3.org/2004/02/skos/core#altLabel",
        "http://www.geneontology.org/formats/oboInOwl#hasExactSynonym",
        "http://www.geneontology.org/formats/oboInOwl#hasRelatedSynonym",
        "http://www.geneontology.org/formats/oboInOwl#hasBroadSynonym",
        "http://www.geneontology.org/formats/oboInOwl#hasNarrowSynonym",
        "http://ncicb.nci.nih.gov/xml/owl/EVS/Thesaurus.owl#P90",
        "http://purl.obolibrary.org/obo/IAO_0000118",
    ]


def _default_descriptions() -> List[str]:
    return [
        "http://www.w3.org/2004/02/skos/core#definition",
        "http://www.w3.org/2000/01/rdf-schema#comment",
        "http://purl.obolibrary.org/obo/IAO_0000115",
        "http://purl.org/dc/elements/1.1/description",
        "http://ncicb.nci.nih.gov/xml/owl/EVS/Thesaurus.owl#P97",
    ]


@dataclass
class ParserConfig:
    """
    RDF predicates used to read labels, synonyms and descriptions.

    For each class, every predicate in ``labels`` contributes labels and
    every predicate in ``synonyms`` contributes synonyms. For descriptions,
    the first predicate in ``descriptions`` that has a value wins.

    The defaults cover SKOS, RDFS, schema.org, OBO (oboInOwl, IAO) and the
    NCI Thesaurus.

    Attributes:
        labels: Predicate IRIs for labels.
        synonyms: Predicate IRIs for synonyms.
        descriptions: Predicate IRIs for descriptions, in priority order.
    """

    labels: List[str] = field(default_factory=_default_labels)
    synonyms: List[str] = field(default_factory=_default_synonyms)
    descriptions: List[str] = field(default_factory=_default_descriptions)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ParserConfig":
        """
        Build a config from a dict with the keys ``labels``, ``synonyms`` and
        ``descriptions``. Missing or empty keys keep their defaults.
        """
        default = cls()
        return cls(
            labels=list(data.get("labels") or default.labels),
            synonyms=list(data.get("synonyms") or default.synonyms),
            descriptions=list(data.get("descriptions") or default.descriptions),
        )

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "ParserConfig":
        """Load a JSON file with the same keys as [`from_dict`][map2onto.ParserConfig.from_dict]."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> Dict[str, List[str]]:
        """Return the config as a plain dict (the format accepted by ``from_dict``)."""
        return asdict(self)
