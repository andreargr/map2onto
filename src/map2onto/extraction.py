# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrea Riquelme
"""Reading OWL/RDF files and extracting classes, properties and individuals."""

from __future__ import annotations

import hashlib
import json
import logging
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from rdflib import BNode, Graph, OWL, RDF, RDFS, URIRef

from .config import ParserConfig
from .exceptions import OntologyParseError
from .text import iri_suffix

logger = logging.getLogger(__name__)
logging.getLogger("rdflib").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=UserWarning, module="rdflib")

ONTOLOGY_EXTENSIONS = (".ttl", ".owl", ".rdf", ".xml", ".n3", ".nt", ".jsonld")
"""File extensions picked up when loading a directory."""

PARSE_FORMATS = (None, "xml", "turtle", "n3", "nt", "json-ld")  # None = guess from extension

NO_DOMAIN_ID = ""
"""ID of the synthetic summary entry holding properties without a usable ``rdfs:domain``."""


@dataclass
class ClassRecord:
    """One OWL class with the metadata used for embeddings and results."""

    id: str
    label: List[str]
    comment: str
    synonyms: List[str]
    individuals: List[Dict[str, str]]
    object_properties: List[Dict[str, Any]] = field(default_factory=list)
    data_properties: List[Dict[str, Any]] = field(default_factory=list)

    def to_text_chunks(self) -> List[str]:
        """
        Texts that represent this class for embedding: labels, synonyms,
        comment and individual labels. A class with none of them falls back to
        its humanised IRI local name, so it can still be matched.
        """
        chunks: List[str] = [lbl for lbl in self.label if lbl]
        chunks.extend(syn for syn in self.synonyms if syn)
        if self.comment:
            chunks.append(self.comment)
        chunks.extend(ind["label"] for ind in self.individuals if ind.get("label"))
        if not chunks and self.id:
            fallback = iri_suffix(self.id)
            if fallback:
                chunks.append(fallback)
        return chunks

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "comment": self.comment,
            "synonyms": self.synonyms,
            "individuals": self.individuals,
            "objectProperties": self.object_properties,
            "dataProperties": self.data_properties,
        }


@dataclass
class ExtractedOntology:
    """Everything extracted from one ontology file."""

    classes: List[ClassRecord]
    no_domain_entry: Optional[ClassRecord]
    object_property_count: int
    data_property_count: int

    def summary_records(self) -> List[Dict[str, Any]]:
        """The stored summary: real classes plus the synthetic no-domain entry, if any."""
        records = [c.to_dict() for c in self.classes]
        if self.no_domain_entry is not None:
            records.append(self.no_domain_entry.to_dict())
        return records

    def summary_json(self) -> str:
        return json.dumps(self.summary_records(), ensure_ascii=False)

    def summary_hash(self) -> str:
        return hashlib.sha256(self.summary_json().encode("utf-8")).hexdigest()

    def summary_text(self) -> str:
        """One text describing all classes, used for the ontology-level embedding."""
        lines: List[str] = []
        for cls in self.classes:
            line = f"Class {', '.join(cls.label) or iri_suffix(cls.id)}. {cls.comment}"
            for op in cls.object_properties:
                line += f" ObjectProperty: {', '.join(op.get('label', [])) or op.get('iri', '')}."
            for dp in cls.data_properties:
                line += f" DataProperty: {', '.join(dp.get('label', [])) or dp.get('iri', '')}."
            lines.append(line)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def load_graph(path: Path) -> Graph:
    """
    Parse an RDF file, trying several serialisations.

    Raises:
        OntologyParseError: If no format can parse the file.
    """
    errors = []
    for fmt in PARSE_FORMATS:
        try:
            g = Graph()
            g.parse(str(path), format=fmt)
            return g
        except Exception as exc:
            errors.append(f"{fmt or 'auto'}: {exc}")
    raise OntologyParseError(f"Could not parse '{path.name}' as RDF/OWL. Tried: " + " | ".join(errors)[:1000])


def _uris(values: List[str]) -> List[URIRef]:
    return [URIRef(v) for v in values]


def _all_values(g: Graph, uri: URIRef, predicates: List[URIRef]) -> List[str]:
    values: List[str] = []
    for pred in predicates:
        for obj in g.objects(uri, pred):
            s = str(obj)
            if s not in values:
                values.append(s)
    return values


def _first_value(g: Graph, uri: URIRef, predicates: List[URIRef]) -> str:
    for pred in predicates:
        for obj in g.objects(uri, pred):
            return str(obj)
    return ""


def _preferred_label(g: Graph, uri: URIRef, label_preds: List[URIRef]) -> str:
    label = _first_value(g, uri, label_preds)
    if label:
        return label
    try:
        return g.qname(uri)
    except Exception:
        return str(uri)


def _union_member_iris(g: Graph, node: BNode) -> List[str]:
    members: List[str] = []
    for lst in g.objects(node, OWL.unionOf):
        for member in g.items(lst):
            if isinstance(member, URIRef):
                members.append(str(member))
    return members


def resolve_domain_iris(g: Graph, prop: URIRef) -> List[str]:
    """
    Named classes of a property's ``rdfs:domain``. ``owl:unionOf`` domains
    resolve to their named members; other anonymous domains are ignored.
    """
    iris: List[str] = []
    for d in g.objects(prop, RDFS.domain):
        if isinstance(d, URIRef):
            iris.append(str(d))
        elif isinstance(d, BNode):
            iris.extend(_union_member_iris(g, d))
    return list(dict.fromkeys(iris))


def _extract_properties(g: Graph, prop_type: URIRef, cfg: ParserConfig) -> List[Dict[str, Any]]:
    labels, descriptions = _uris(cfg.labels), _uris(cfg.descriptions)
    result = []
    for prop in g.subjects(RDF.type, prop_type):
        if not isinstance(prop, URIRef):
            continue
        result.append({
            "iri": str(prop),
            "label": _all_values(g, prop, labels),
            "domain": resolve_domain_iris(g, prop),
            "range": [str(r) for r in g.objects(prop, RDFS.range)],
            "definition": _first_value(g, prop, descriptions),
        })
    return result


def extract_classes(g: Graph, cfg: ParserConfig) -> List[ClassRecord]:
    """Every named ``owl:Class`` with its labels, synonyms, comment and individuals."""
    labels, synonyms, descriptions = _uris(cfg.labels), _uris(cfg.synonyms), _uris(cfg.descriptions)
    classes: List[ClassRecord] = []
    seen = set()
    for cls_uri in g.subjects(RDF.type, OWL.Class):
        if not isinstance(cls_uri, URIRef) or cls_uri in seen:
            continue
        seen.add(cls_uri)
        individuals = [
            {"iri": str(ind), "label": _preferred_label(g, ind, labels)}
            for ind in g.subjects(RDF.type, cls_uri)
            if isinstance(ind, URIRef)
        ]
        classes.append(ClassRecord(
            id=str(cls_uri),
            label=_all_values(g, cls_uri, labels),
            comment=_first_value(g, cls_uri, descriptions),
            synonyms=_all_values(g, cls_uri, synonyms),
            individuals=individuals,
        ))
    return classes


def attach_properties(
    classes: List[ClassRecord],
    object_props: List[Dict[str, Any]],
    data_props: List[Dict[str, Any]],
) -> Optional[ClassRecord]:
    """
    Attach each property to the classes of its domain. Properties without a
    usable domain are returned in one synthetic entry (``id == ""``), or
    ``None`` when there are none.
    """
    obj_by_domain: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    data_by_domain: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    no_domain_obj: List[Dict[str, Any]] = []
    no_domain_data: List[Dict[str, Any]] = []

    for op in object_props:
        if op["domain"]:
            for d in op["domain"]:
                obj_by_domain[d].append(op)
        else:
            no_domain_obj.append(op)
    for dp in data_props:
        if dp["domain"]:
            for d in dp["domain"]:
                data_by_domain[d].append(dp)
        else:
            no_domain_data.append(dp)

    for cls in classes:
        cls.object_properties = obj_by_domain.get(cls.id, [])
        cls.data_properties = data_by_domain.get(cls.id, [])

    if not no_domain_obj and not no_domain_data:
        return None
    return ClassRecord(
        id=NO_DOMAIN_ID, label=[], comment="", synonyms=[], individuals=[],
        object_properties=no_domain_obj, data_properties=no_domain_data,
    )


def extract_ontology(path: Path, cfg: ParserConfig) -> ExtractedOntology:
    """Parse ``path`` and extract its classes and properties."""
    g = load_graph(path)
    classes = extract_classes(g, cfg)
    object_props = _extract_properties(g, OWL.ObjectProperty, cfg)
    data_props = _extract_properties(g, OWL.DatatypeProperty, cfg)
    no_domain = attach_properties(classes, object_props, data_props)
    return ExtractedOntology(
        classes=classes,
        no_domain_entry=no_domain,
        object_property_count=len(object_props),
        data_property_count=len(data_props),
    )
