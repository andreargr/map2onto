"""Test doubles: an in-memory replacement for Neo4jStore and a deterministic encoder."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np


class FakeEncoder:
    """
    Deterministic bag-of-words encoder: texts sharing words get similar
    vectors. Mimics the parts of SentenceTransformer.encode that map2onto uses.
    """

    dims = 256

    def get_sentence_embedding_dimension(self) -> int:
        return self.dims

    def _vec(self, text: str) -> np.ndarray:
        text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
        words = re.findall(r"[a-z0-9]+", text.lower())
        v = np.zeros(self.dims, dtype=np.float32)
        for w in words:
            h = int(hashlib.md5(w.encode()).hexdigest(), 16)
            v[h % self.dims] += 1.0
        v[0] += 0.05  # avoid zero vectors
        return v / np.linalg.norm(v)

    def encode(self, texts, **kwargs):
        single = isinstance(texts, str)
        arr = np.array([self._vec(t) for t in ([texts] if single else texts)])
        return arr[0] if single else arr


def _neo4j_cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Neo4j's vector.similarity.cosine, which is normalised to [0, 1]."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return (1.0 + cos) / 2.0


class FakeStore:
    """In-memory store with the same public interface and semantics as Neo4jStore."""

    def __init__(self, models=None) -> None:
        self.models = dict(models or {})
        self.ontologies: Dict[str, Dict[str, Any]] = {}
        self.ontology_embeddings: Dict[tuple, List[float]] = {}
        self.class_embeddings: Dict[tuple, Dict[str, Any]] = {}
        self.schema_calls = 0
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def verify_connectivity(self) -> None:
        pass

    def setup_schema(self, force_rebuild: bool = False) -> None:
        self.schema_calls += 1

    # writes
    def upsert_ontology(self, ontology_id, filename, content, summary, summary_hash, class_count) -> None:
        self.ontologies[ontology_id] = dict(filename=filename, content=content, summary=summary,
                                            summary_hash=summary_hash, class_count=class_count)

    def upsert_ontology_embedding(self, ontology_id, model_key, embedding) -> None:
        assert ontology_id in self.ontologies
        self.ontology_embeddings[(ontology_id, model_key)] = list(embedding)

    def upsert_class_embeddings(self, ontology_id, model_key, records, batch_size: int = 5000) -> None:
        assert ontology_id in self.ontologies
        for rec in records:
            self.class_embeddings[(ontology_id, model_key, rec["class_id"])] = {
                "vector": list(rec["embedding"]), "labels": rec["labels"],
                "comment": rec["comment"], "synonyms": rec["synonyms"],
            }

    def delete_class_embeddings(self, ontology_id) -> None:
        for key in [k for k in self.class_embeddings if k[0] == ontology_id]:
            del self.class_embeddings[key]

    def delete_ontology(self, ontology_id) -> bool:
        if ontology_id not in self.ontologies:
            return False
        self.delete_class_embeddings(ontology_id)
        for key in [k for k in self.ontology_embeddings if k[0] == ontology_id]:
            del self.ontology_embeddings[key]
        del self.ontologies[ontology_id]
        return True

    def wipe_ontology_data(self) -> None:
        self.ontologies.clear()
        self.ontology_embeddings.clear()
        self.class_embeddings.clear()

    # reads
    def get_ontology_hash(self, ontology_id) -> Optional[str]:
        o = self.ontologies.get(ontology_id)
        return o["summary_hash"] if o else None

    def get_ontology_embedded_models(self, ontology_id) -> Set[str]:
        return {mk for (oid, mk) in self.ontology_embeddings if oid == ontology_id}

    def get_ontology_summary(self, ontology_id):
        o = self.ontologies.get(ontology_id)
        return None if o is None else json.loads(o["summary"])

    def list_ontologies(self):
        return [
            {"ontologyId": oid, "filename": o["filename"], "classCount": o["class_count"],
             "models": sorted(self.get_ontology_embedded_models(oid))}
            for oid, o in sorted(self.ontologies.items())
        ]

    # search
    def query_ontology_index(self, model_key, embedding, top_k):
        scored = [
            {"ontologyId": oid, "filename": self.ontologies[oid]["filename"], "score": _neo4j_cosine(vec, embedding)}
            for (oid, mk), vec in self.ontology_embeddings.items() if mk == model_key
        ]
        return sorted(scored, key=lambda r: -r["score"])[:top_k]

    def _class_hits(self, model_key, embedding, ontology_ids, score_threshold):
        hits = []
        for (oid, mk, cid), ce in self.class_embeddings.items():
            if mk != model_key or (ontology_ids is not None and oid not in ontology_ids):
                continue
            score = _neo4j_cosine(ce["vector"], embedding)
            if score >= score_threshold:
                hits.append({"ontology_id": oid, "class_id": cid, "labels": ce["labels"],
                             "comment": ce["comment"], "score": score})
        return sorted(hits, key=lambda r: -r["score"])

    def find_similar_classes(self, model_key, embedding, ontology_ids, top_k, score_threshold):
        return self._class_hits(model_key, embedding, list(ontology_ids), score_threshold)[:top_k]

    def find_classes_all_ontologies(self, model_key, embedding, top_k, score_threshold):
        return [{k: h[k] for k in ("ontology_id", "class_id", "labels", "score")}
                for h in self._class_hits(model_key, embedding, None, score_threshold)[:top_k]]

    def find_classes_covering(self, model_key, rows, score_threshold, top_k_per_class):
        out = {}
        for row in rows:
            hits = self._class_hits(model_key, row["embedding"], None, score_threshold)[:top_k_per_class]
            out[row["name"]] = [{"ontology_id": h["ontology_id"], "class_id": h["class_id"],
                                 "labels": h["labels"], "score": round(h["score"], 4)} for h in hits]
        return out
