# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrea Riquelme
"""Text helpers: identifier normalisation, PlantUML/free-text parsing, query texts."""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from .exceptions import InvalidInputError

# ---------------------------------------------------------------------------
# Identifiers and datatypes
# ---------------------------------------------------------------------------

XSD_TYPES = {
    "string", "integer", "int", "float", "double", "decimal", "boolean",
    "datetime", "date", "time", "anyuri", "hexbinary", "long", "short",
    "gyear", "duration",
}


def camel_to_words(s: str) -> str:
    """Convert CamelCase or snake_case identifiers to lower-case words."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s or "")
    s = re.sub(r"[_\-]+", " ", s)
    return " ".join(s.lower().split())


def iri_suffix(iri: object) -> str:
    """Extract and humanise the local name of an IRI (``.../hasVisit`` -> ``has visit``)."""
    if not iri:
        return ""
    if isinstance(iri, dict):
        iri = iri.get("iri", "")
    if not isinstance(iri, str):
        iri = str(iri)
    part = iri.rsplit("#", 1)[-1]
    part = part.rsplit("/", 1)[-1]
    return camel_to_words(part)


def local_name(s: str) -> str:
    """Local name of a full IRI (``#`` or ``/``) or of a prefixed name like ``xsd:string``."""
    if not s:
        return ""
    s = s.strip()
    for sep in ("#", "/"):
        if sep in s:
            return s.rsplit(sep, 1)[-1].lower()
    return s.split(":")[-1].strip().lower()


def is_datatype(r: str) -> bool:
    """True when ``r`` names an XSD/RDF datatype rather than a class."""
    if not r:
        return True
    rl = r.strip().lower()
    return rl.startswith(("xsd:", "xs:", "rdf:", "rdfs:")) or local_name(r) in XSD_TYPES


def norm_dtype(s: str) -> str:
    """Collapse datatypes into broad families: ``number``, ``temporal`` or ``string``."""
    if not s:
        return ""
    s = local_name(s)
    if s in {"int", "integer", "long", "short", "byte", "float", "double", "decimal",
             "nonnegativeinteger", "positiveinteger", "unsignedint", "unsignedlong"}:
        return "number"
    if s in {"datetime", "date", "time", "gyear", "gyearmonth"}:
        return "temporal"
    if s in {"anyuri", "hexbinary", "base64binary", "qname", "string",
             "normalizedstring", "token"}:
        return "string"
    return s


# ---------------------------------------------------------------------------
# Argument helpers
# ---------------------------------------------------------------------------

def parse_id_list(value: Union[None, str, Iterable[str]]) -> List[str]:
    """Turn ``"a, b"`` or ``["a", " b "]`` into ``["a", "b"]``, dropping empty items."""
    if value is None:
        return []
    items = value.split(",") if isinstance(value, str) else list(value)
    out: List[str] = []
    for item in items:
        s = str(item).strip()
        if s and s not in out:
            out.append(s)
    return out


def normalize_multiline(text: str) -> str:
    """Unify line breaks and turn escaped ``\\n``/``\\t`` sequences into real ones."""
    if not text:
        return text
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")
    return text


# ---------------------------------------------------------------------------
# PlantUML parsing
# ---------------------------------------------------------------------------

ENTITY_RE = re.compile(
    r'(?:entity\s+"([^"]+)"|class\s+(\w+))\s*\{([^}]*)\}',
    re.MULTILINE,
)

REL_ENTITY_ATTR_RE = re.compile(
    r'("?[^"]+"?|\w+)\s*::\s*("?[^"]+"?|\w+)\s*[-\.]{2,}\s*("?[^"]+"?|\w+)\s*::\s*("?[^"]+"?|\w+)\s*'
)

REL_CLASS_ASSOC_RE = re.compile(
    r'(\w+)\s*(?:"[^"]*")?\s*[-\.]{2,}\s*(?:"[^"]*")?\s*(\w+)'
    r'(?:\s*:\s*([^\n]+?))?'
    r'(?=\s+\w+\s*(?:"[^"]*")?\s*[-\.]{2,}|\s*@enduml|\s*$)'
)

MULTIPLICITY_TOKEN_RE = re.compile(r'^\s*"\s*[\w\.\*\+]*\s*"\s*$')

_ATTR_RE = re.compile(r"[\+\-#]?\s*([A-Za-z_]\w*)\s*:\s*([^\s{}<]+)")


def _unquote(x: str) -> str:
    x = x.strip()
    if len(x) >= 2 and x[0] == '"' and x[-1] == '"':
        return x[1:-1]
    return x


def parse_plantuml_entities(text: str) -> Dict[str, Dict[str, Optional[str]]]:
    """Entities from ``class X { ... }`` and ``entity "X" { ... }`` blocks."""
    entities: Dict[str, Dict[str, Optional[str]]] = {}
    for m in ENTITY_RE.finditer(text):
        name = m.group(1) or m.group(2)
        body = m.group(3)
        iri = typ = None
        for line in body.splitlines():
            line = line.strip()
            if re.match(r"^IRI\s*:", line, re.IGNORECASE):
                iri = line.split(":", 1)[1].strip()
            elif re.match(r"^type\s*:", line, re.IGNORECASE):
                typ = line.split(":", 1)[1].strip()
        entities[name] = {"iri_hint": iri, "type_hint": typ}
    return entities


def parse_plantuml_relations(text: str) -> List[Dict[str, str]]:
    """Relations from ``A::f -- B::g`` links and ``A -- B : label`` associations."""
    relations: List[Dict[str, str]] = []
    for m1 in REL_ENTITY_ATTR_RE.finditer(text):
        src, src_field, dst, dst_field = map(_unquote, m1.groups())
        relations.append({
            "type": "attr_link", "src": src, "dst": dst,
            "src_field": src_field, "dst_field": dst_field,
            "label": "", "raw": text[m1.start():m1.end()],
        })
    for m2 in REL_CLASS_ASSOC_RE.finditer(text):
        a, b, label = m2.groups()
        if MULTIPLICITY_TOKEN_RE.match(a) or MULTIPLICITY_TOKEN_RE.match(b):
            continue
        relations.append({
            "type": "class_assoc", "src": a, "dst": b,
            "src_field": "", "dst_field": "",
            "label": (label or "").strip(),
            "raw": text[m2.start():m2.end()],
        })
    return relations


def parse_plantuml_class_attributes(text: str) -> Dict[str, List[Dict[str, str]]]:
    """Attributes (``name : type``) declared inside class/entity bodies."""
    attrs_by_class: Dict[str, List[Dict[str, str]]] = {}
    for m in ENTITY_RE.finditer(text):
        class_name = m.group(1) or m.group(2)
        body = re.sub(r"<<[^>]*>>", " ", m.group(3))  # drop stereotypes like <<PK>>
        for am in _ATTR_RE.finditer(body):
            attr_name, attr_type = am.group(1), am.group(2)
            if attr_name.lower() in ("iri", "type"):
                continue
            attrs_by_class.setdefault(class_name, []).append({
                "name": attr_name, "type": attr_type, "raw": am.group(0).strip(),
            })
    return attrs_by_class


def _split_free_text(text: str) -> List[str]:
    for sep in (",", ";"):
        text = text.replace(sep, "\n")
    return [line.strip() for line in text.splitlines() if line.strip()]


def parse_free_text_entities(text: str) -> Dict[str, Dict[str, Optional[str]]]:
    """Entities from free text separated by commas, semicolons or new lines."""
    return {name: {"iri_hint": None, "type_hint": None} for name in _split_free_text(text)}


def parse_free_text_relations(text: str) -> List[Dict[str, str]]:
    """Relations from free text: each item is one relation (``"Person works at Company"``)."""
    return [
        {"type": "free_text", "src": "", "dst": "", "src_field": "",
         "dst_field": "", "label": line, "raw": line}
        for line in _split_free_text(text)
    ]


def entities_from_terms(terms: Iterable[Any]) -> Dict[str, Dict[str, Optional[str]]]:
    """
    Entities from an already-split list of terms (column names, cell values).
    Unlike free-text parsing, terms that contain commas are kept whole.
    """
    entities: Dict[str, Dict[str, Optional[str]]] = {}
    for term in terms:
        name = str(term).strip()
        if name:
            entities.setdefault(name, {"iri_hint": None, "type_hint": None})
    return entities


def analyze_input_text(text: Optional[str]) -> Tuple[str, Dict[str, Any]]:
    """
    Normalise the input and detect whether it is PlantUML.

    Returns:
        The normalised text and ``{"is_plantuml", "entities_count",
        "relations_count", "warnings"}``.

    Raises:
        InvalidInputError: If the text is empty.
    """
    if not text or not str(text).strip():
        raise InvalidInputError("The input text is empty.")
    text = normalize_multiline(str(text).strip())
    looks_like_plantuml = any(
        token in text for token in ("@startuml", "@enduml", "entity ", "class ", "::", "--", "..")
    )
    entities_count = relations_count = 0
    warnings: List[str] = []
    if looks_like_plantuml:
        try:
            entities_count = len(parse_plantuml_entities(text))
            relations_count = len(parse_plantuml_relations(text))
            if entities_count == 0:
                warnings.append("Input seems to be PlantUML, but no entities were detected.")
            if relations_count == 0:
                warnings.append("Input seems to be PlantUML, but no relations were detected.")
        except Exception as exc:  # pragma: no cover - defensive, regexes do not raise
            warnings.append(f"Input looks like PlantUML, but an error occurred while parsing: {exc}")
    return text, {
        "is_plantuml": looks_like_plantuml,
        "entities_count": entities_count,
        "relations_count": relations_count,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Query texts and property text variants
# ---------------------------------------------------------------------------

def query_text_for_relation(rel: Dict[str, str]) -> str:
    parts = [camel_to_words(rel.get("src", ""))]
    if rel.get("label"):
        parts.append(camel_to_words(rel["label"]))
    if rel.get("src_field"):
        parts.append(camel_to_words(rel["src_field"]))
    parts.append(camel_to_words(rel.get("dst", "")))
    if rel.get("dst_field"):
        parts.append(camel_to_words(rel["dst_field"]))
    return " ".join(p for p in parts if p).strip()


def lexical_query_for_relation(rel: Dict[str, str]) -> str:
    """The relation's explicit label, used for the lexical boost ('' = no boost)."""
    return rel.get("label", "").strip()


def query_text_for_attribute(class_name: str, attr_name: str) -> str:
    """Query text for an attribute. The datatype is left out on purpose: it carries no meaning."""
    return " ".join(p for p in (camel_to_words(class_name), camel_to_words(attr_name)) if p)


def _deduplicated(texts_and_tags: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    seen = set()
    out: List[Tuple[str, str]] = []
    for t, tag in texts_and_tags:
        key = (t.lower(), tag)
        if key not in seen:
            seen.add(key)
            out.append((t, tag))
    return out


def object_property_text_variants(
    domain_label: str, domain_iri: str, prop: Dict[str, Any], range_label: Optional[str] = None
) -> List[Tuple[str, str]]:
    """Texts that represent an object property in the in-memory index, tagged by kind."""
    prop_labels = prop.get("label", [])
    prop_label = prop_labels[0] if prop_labels else iri_suffix(prop.get("iri", ""))
    ranges = prop.get("range", [])
    if range_label is None:
        range_label = iri_suffix(ranges[0]) if ranges else ""
    definition = prop.get("definition", "")
    dom_label = domain_label or iri_suffix(domain_iri)

    texts: List[Tuple[str, str]] = []
    for t in (prop_label, range_label, dom_label):
        if t:
            texts.append((t, "token"))
    for c in (
        f"{dom_label} {prop_label} {range_label}",
        f"{prop_label} {range_label}",
        f"{dom_label} {prop_label}",
        prop_label,
    ):
        c = " ".join(c.split())
        if c:
            texts.append((c, "composite"))
    if definition:
        texts.append((f"{prop_label}. {definition}", "definition"))
    if dom_label and range_label:
        texts.append((f"{prop_label} relates {dom_label} to {range_label}", "semantic"))
    return _deduplicated(texts)


def data_property_text_variants(
    domain_label: str, domain_iri: str, prop: Dict[str, Any]
) -> List[Tuple[str, str]]:
    """Texts that represent a data property in the in-memory index, tagged by kind."""
    prop_labels = prop.get("label", [])
    prop_label = prop_labels[0] if prop_labels else iri_suffix(prop.get("iri", ""))
    ranges = prop.get("range", [])
    range_label = ranges[0] if ranges else ""
    range_text = "" if is_datatype(range_label) else range_label
    definition = prop.get("definition", "")
    dom_label = domain_label or iri_suffix(domain_iri)

    texts: List[Tuple[str, str]] = []
    for t in (prop_label, range_text, dom_label):
        if t:
            texts.append((t, "token"))
    for c in (f"{dom_label} {prop_label}", f"{prop_label} {range_text}", prop_label):
        c = " ".join(c.split())
        if c:
            texts.append((c, "composite"))
    if definition:
        texts.append((f"{prop_label}. {definition}", "definition"))
    if dom_label:
        tail = f" is {range_text}" if range_text else ""
        texts.append((f"{prop_label} of {dom_label}{tail}", "semantic"))
    return _deduplicated(texts)
