# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrea Riquelme
"""Scoring helpers: lexical boost, in-memory property indices and result aggregation."""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any, Dict, List, Tuple

import numpy as np

from .text import (
    camel_to_words,
    data_property_text_variants,
    iri_suffix,
    object_property_text_variants,
)

LEXICAL_BOOST_WEIGHT = 0.15
"""Maximum score added when a candidate label matches the query exactly."""

LEXICAL_BOOST_MIN_SIMILARITY = 0.85
"""Minimum string similarity (0-1) for the lexical boost to apply."""


def lexical_similarity(a: str, b: str) -> float:
    """String similarity in [0, 1] after CamelCase/snake_case normalisation."""
    a_norm, b_norm = camel_to_words(a), camel_to_words(b)
    if not a_norm or not b_norm:
        return 0.0
    if a_norm == b_norm:
        return 1.0
    return SequenceMatcher(None, a_norm, b_norm).ratio()


def apply_lexical_boost(query_text: str, score: float, candidate_text: str) -> float:
    """Raise ``score`` when ``candidate_text`` is an (almost) exact match for ``query_text``."""
    lex_sim = lexical_similarity(query_text, candidate_text)
    if lex_sim < LEXICAL_BOOST_MIN_SIMILARITY:
        return score
    return min(1.0, score + LEXICAL_BOOST_WEIGHT * lex_sim)


def boost_class_matches(query_text: str, matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Apply the lexical boost to class matches (best label wins) and re-sort."""
    if not query_text:
        return matches
    boosted: List[Dict[str, Any]] = []
    for m in matches:
        labels = m.get("labels") or []
        best = max((lexical_similarity(query_text, lbl) for lbl in labels), default=0.0)
        score = m["score"]
        if best >= LEXICAL_BOOST_MIN_SIMILARITY:
            score = min(1.0, score + LEXICAL_BOOST_WEIGHT * best)
        boosted.append({**m, "score": round(score, 4)})
    boosted.sort(key=lambda x: -x["score"])
    return boosted


def boost_property_hits(
    query_text: str, top_hits: List[Tuple[int, float]], meta: List[tuple]
) -> List[Tuple[int, float]]:
    """Apply the lexical boost to property hits, comparing with each property's label."""
    if not query_text:
        return top_hits
    boosted: List[Tuple[int, float]] = []
    for row_idx, score in top_hits:
        prop_iri, prop_labels = meta[row_idx][4], meta[row_idx][5]
        primary = prop_labels[0] if prop_labels else iri_suffix(prop_iri)
        boosted.append((row_idx, apply_lexical_boost(query_text, score, primary)))
    boosted.sort(key=lambda x: -x[1])
    return boosted


def cosine_topk(query_emb: np.ndarray, index_emb: np.ndarray, k: int = 5) -> List[Tuple[int, float]]:
    """Top-``k`` rows of a normalised index by cosine similarity with ``query_emb``."""
    sims = np.dot(index_emb, query_emb)
    k = max(1, min(k, len(sims)))
    idx = np.argpartition(-sims, kth=k - 1)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return [(int(i), float(sims[i])) for i in idx]


# ---------------------------------------------------------------------------
# In-memory property indices
# ---------------------------------------------------------------------------

def _encode(encoder: Any, texts: List[str]) -> np.ndarray:
    return np.asarray(encoder.encode(texts, convert_to_numpy=True, normalize_embeddings=True,
                                     show_progress_bar=False))


def build_objectprop_index(
    summary: List[Dict[str, Any]], encoder: Any, dimensions: int
) -> Tuple[np.ndarray, List[tuple]]:
    """Embed every text variant of every object property of an ontology summary."""
    texts: List[str] = []
    meta: List[tuple] = []
    labels_by_id = {c.get("id"): (c.get("label") or []) for c in summary if c.get("id")}
    for i, cls in enumerate(summary):
        domain_label = ", ".join(cls.get("label", []) or [])
        domain_iri = cls.get("id", "")
        for j, prop in enumerate(cls.get("objectProperties", []) or []):
            ranges = prop.get("range", []) or []
            range_iri = ranges[0] if ranges else ""
            if range_iri:
                range_labels = labels_by_id.get(range_iri)
                range_label = range_labels[0] if range_labels else iri_suffix(range_iri)
            else:
                range_label = ""
            range_obj = {"iri": range_iri, "label": range_label}
            for t, tag in object_property_text_variants(domain_label, domain_iri, prop, range_label):
                texts.append(t)
                meta.append((i, j, domain_label, domain_iri, prop.get("iri", ""),
                             prop.get("label", []), range_obj, tag, t, prop.get("definition", "")))
    if not texts:
        return np.zeros((0, dimensions), dtype=np.float32), []
    return _encode(encoder, texts), meta


def build_dataprop_index(
    summary: List[Dict[str, Any]], encoder: Any, dimensions: int
) -> Tuple[np.ndarray, List[tuple]]:
    """Embed every text variant of every data property of an ontology summary."""
    texts: List[str] = []
    meta: List[tuple] = []
    for i, cls in enumerate(summary):
        domain_label = ", ".join(cls.get("label", []) or [])
        domain_iri = cls.get("id", "")
        for j, dp in enumerate(cls.get("dataProperties", []) or []):
            for t, tag in data_property_text_variants(domain_label, domain_iri, dp):
                texts.append(t)
                meta.append((i, j, domain_label, domain_iri, dp.get("iri", ""),
                             dp.get("label", []), dp.get("range", []), tag, t, dp.get("definition", "")))
    if not texts:
        return np.zeros((0, dimensions), dtype=np.float32), []
    return _encode(encoder, texts), meta


# ---------------------------------------------------------------------------
# Aggregation of property hits
# ---------------------------------------------------------------------------

def _property_label(labels: List[str], iri: str) -> str:
    return ", ".join(labels) if labels else iri_suffix(iri)


def aggregate_by_object_property(
    top_hits: List[Tuple[int, float]], meta: List[tuple], limit: int = 3
) -> List[Dict[str, Any]]:
    """Keep the best-scoring text variant per object property and format the result."""
    best: Dict[tuple, Dict[str, Any]] = {}
    for row_idx, score in top_hits:
        ont_idx, prop_idx, dom_label, dom_iri, prop_iri, prop_labels, range_obj, tag, text, definition = meta[row_idx]
        key = (ont_idx, prop_idx)
        if key not in best or score > best[key]["score"]:
            best[key] = {
                "score": score, "domain_label": dom_label, "domain_iri": dom_iri,
                "property_iri": prop_iri, "property_labels": prop_labels or [],
                "range": range_obj or {"iri": "", "label": ""},
                "matched_field": tag, "matched_text": text, "definition": definition or "",
            }
    ranked = sorted(best.values(), key=lambda info: -info["score"])[:limit]
    return [
        {
            "domain": {"iri": info["domain_iri"], "label": info["domain_label"]},
            "property": {
                "iri": info["property_iri"],
                "label": _property_label(info["property_labels"], info["property_iri"]),
                "definition": info["definition"],
            },
            "range": {"iri": info["range"].get("iri", ""), "label": info["range"].get("label", "")},
            "score": round(float(info["score"]), 4),
            "matched_field": info["matched_field"],
            "matched_text": info["matched_text"],
        }
        for info in ranked
    ]


def aggregate_by_data_property(
    top_hits: List[Tuple[int, float]], meta: List[tuple], limit: int = 3
) -> List[Dict[str, Any]]:
    """Keep the best-scoring text variant per data property and format the result."""
    best: Dict[tuple, Dict[str, Any]] = {}
    for row_idx, score in top_hits:
        ont_idx, dp_idx, dom_label, dom_iri, prop_iri, prop_labels, range_labels, tag, text, definition = meta[row_idx]
        key = (ont_idx, dp_idx)
        if key not in best or score > best[key]["score"]:
            best[key] = {
                "score": score, "domain_label": dom_label, "domain_iri": dom_iri,
                "property_iri": prop_iri, "property_labels": prop_labels or [],
                "range_labels": range_labels or [], "matched_field": tag,
                "matched_text": text, "definition": definition or "",
            }
    ranked = sorted(best.values(), key=lambda info: -info["score"])[:limit]
    return [
        {
            "domain_label": info["domain_label"],
            "domain_iri": info["domain_iri"],
            "property": {
                "iri": info["property_iri"],
                "label": _property_label(info["property_labels"], info["property_iri"]),
                "definition": info["definition"],
            },
            "range_label": ", ".join(info["range_labels"]) if info["range_labels"] else "",
            "score": round(float(info["score"]), 4),
            "matched_field": info["matched_field"],
            "matched_text": info["matched_text"],
        }
        for info in ranked
    ]


def rank_individuals_by_similarity(
    entity_text: str,
    individuals: List[Dict[str, Any]],
    encoder: Any,
    top_k: int = 3,
    score_threshold: float = 0.0,
) -> List[Dict[str, Any]]:
    """Rank a class's individuals by cosine similarity of their label to ``entity_text``."""
    labeled = [ind for ind in individuals if ind.get("label")]
    if not labeled:
        return []
    query = _encode(encoder, [entity_text])[0]
    embs = _encode(encoder, [ind["label"] for ind in labeled])
    sims = np.dot(embs, query)
    ranked = sorted(zip(sims, labeled), key=lambda x: x[0], reverse=True)
    return [
        {"iri": ind.get("iri"), "label": ind.get("label"), "score": round(float(score), 4)}
        for score, ind in ranked
        if score >= score_threshold
    ][:top_k]
