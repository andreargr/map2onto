# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrea Riquelme
"""
Local storage backend: ontologies and embeddings in a folder, searched with NumPy.

No server is needed. Scores use the same scale as Neo4j's
``vector.similarity.cosine`` (``0.5 * (1 + cosine)``), so thresholds behave
identically with both backends.

Folder layout::

    <index>/
      map2onto-index.json                marks the folder as a map2onto index
      ontologies/
        <safe-id>/
          meta.json                      id, filename, summary_hash, class_count
          summary.json                   extracted classes and properties
          content.txt                    raw file text (optional)
          <model_key>/
            ontology_vector.npy          ontology-level embedding
            class_vectors.npy            one row per class (float32)
            classes.json                 class_id, labels, comment, synonyms per row
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .config import ModelConfig
from .exceptions import InvalidInputError

FORMAT_VERSION = 1
MARKER = "map2onto-index.json"


def _atomic_write(path: Path, data: bytes) -> None:
    """Write a file atomically: a crash never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _write_json(path: Path, obj: Any) -> None:
    _atomic_write(path, json.dumps(obj, ensure_ascii=False).encode("utf-8"))


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_npy(path: Path, array: np.ndarray) -> None:
    buf = io.BytesIO()
    np.save(buf, np.asarray(array, dtype=np.float32), allow_pickle=False)
    _atomic_write(path, buf.getvalue())


def _normalise_rows(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


def _neo4j_scores(normalised_rows: np.ndarray, query: Sequence[float]) -> np.ndarray:
    """Cosine on Neo4j's scale: 0.5 * (1 + cosine), in [0, 1]."""
    q = np.asarray(query, dtype=np.float32)
    n = float(np.linalg.norm(q))
    if n == 0 or normalised_rows.shape[0] == 0:
        return np.zeros(normalised_rows.shape[0], dtype=np.float32)
    return 0.5 * (1.0 + normalised_rows @ (q / n))


class LocalStore:
    """
    Stores ontologies and embeddings in a local folder and searches them in memory.

    Args:
        path: Folder of the index. It is created if needed. An existing
            non-empty folder must already be a map2onto index.
        models: Enabled embedding models (key -> config).
    """

    def __init__(self, path: Union[str, "os.PathLike[str]"], models: Dict[str, ModelConfig]) -> None:
        self.path = Path(path).expanduser().resolve()
        self.models = dict(models)
        self._lock = threading.RLock()
        # oid -> model_key -> (normalised class matrix, class metadata list)
        self._class_cache: Dict[str, Dict[str, Tuple[np.ndarray, List[Dict[str, Any]]]]] = {}
        # (oid, model_key) -> normalised ontology vector or None
        self._onto_cache: Dict[Tuple[str, str], Optional[np.ndarray]] = {}

    # ── Plumbing ────────────────────────────────────────────────────────────

    @property
    def _ontologies_dir(self) -> Path:
        return self.path / "ontologies"

    @staticmethod
    def _dir_name(ontology_id: str) -> str:
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", ontology_id)[:80].strip(".") or "ontology"
        digest = hashlib.sha1(ontology_id.encode("utf-8")).hexdigest()[:8]
        return f"{safe}-{digest}"

    def _odir(self, ontology_id: str) -> Path:
        return self._ontologies_dir / self._dir_name(ontology_id)

    def close(self) -> None:
        with self._lock:
            self._class_cache.clear()
            self._onto_cache.clear()

    def verify_connectivity(self) -> None:
        """Check that the folder can be used as an index (and create it if needed)."""
        if self.path.exists() and not self.path.is_dir():
            raise InvalidInputError(f"Index path {self.path} exists and is not a folder.")
        marker = self._marker()
        if self.path.is_dir() and any(self.path.iterdir()) and marker is None:
            raise InvalidInputError(
                f"{self.path} is not empty and is not a map2onto index. "
                "Choose an empty or new folder for the index."
            )
        if marker is not None:
            fmt = _read_json(marker).get("format")
            if fmt != FORMAT_VERSION:
                raise InvalidInputError(
                    f"Index {self.path} uses format {fmt}, this version of map2onto reads format {FORMAT_VERSION}."
                )

    def _marker(self) -> Optional[Path]:
        """The index marker file, or None."""
        marker = self.path / MARKER
        return marker if marker.exists() else None

    def setup_schema(self, force_rebuild: bool = False) -> None:
        self.verify_connectivity()
        self._ontologies_dir.mkdir(parents=True, exist_ok=True)
        if self._marker() is None:
            _write_json(self.path / MARKER, {"format": FORMAT_VERSION, "description": "map2onto local index"})

    def _invalidate(self, ontology_id: Optional[str]) -> None:
        with self._lock:
            if ontology_id is None:
                self._class_cache.clear()
                self._onto_cache.clear()
                return
            self._class_cache.pop(ontology_id, None)
            for key in [k for k in self._onto_cache if k[0] == ontology_id]:
                del self._onto_cache[key]

    # ── Writes ──────────────────────────────────────────────────────────────

    def upsert_ontology(
        self, ontology_id: str, filename: str, content: str,
        summary: str, summary_hash: str, class_count: int,
    ) -> None:
        d = self._odir(ontology_id)
        _atomic_write(d / "summary.json", summary.encode("utf-8"))
        if content:
            _atomic_write(d / "content.txt", content.encode("utf-8"))
        elif (d / "content.txt").exists():
            (d / "content.txt").unlink()
        # meta.json last: an ontology "exists" only once its meta is written.
        _write_json(d / "meta.json", {
            "id": ontology_id, "filename": filename,
            "summary_hash": summary_hash, "class_count": class_count,
        })
        self._invalidate(ontology_id)

    def _require(self, ontology_id: str) -> Path:
        d = self._odir(ontology_id)
        if not (d / "meta.json").exists():
            raise InvalidInputError(f"Ontology '{ontology_id}' does not exist in the index.")
        return d

    def upsert_ontology_embedding(self, ontology_id: str, model_key: str, embedding: List[float]) -> None:
        d = self._require(ontology_id)
        _write_npy(d / model_key / "ontology_vector.npy", np.asarray(embedding))
        self._invalidate(ontology_id)

    def upsert_class_embeddings(
        self, ontology_id: str, model_key: str, records: List[Dict[str, Any]], batch_size: int = 5000,
    ) -> None:
        """Insert or update class embeddings (matched by ``class_id``)."""
        d = self._require(ontology_id) / model_key
        existing: Dict[str, Tuple[Dict[str, Any], np.ndarray]] = {}
        if (d / "classes.json").exists():
            metas = _read_json(d / "classes.json")
            vectors = np.load(d / "class_vectors.npy", allow_pickle=False)
            existing = {m["class_id"]: (m, vectors[i]) for i, m in enumerate(metas)}
        for rec in records:
            meta = {"class_id": rec["class_id"], "labels": rec.get("labels") or [],
                    "comment": rec.get("comment") or "", "synonyms": rec.get("synonyms") or []}
            existing[rec["class_id"]] = (meta, np.asarray(rec["embedding"], dtype=np.float32))
        metas = [m for m, _ in existing.values()]
        vectors = np.vstack([v for _, v in existing.values()]) if existing else np.zeros((0, 0), np.float32)
        _write_npy(d / "class_vectors.npy", vectors)
        _write_json(d / "classes.json", metas)
        self._invalidate(ontology_id)

    def delete_class_embeddings(self, ontology_id: str) -> None:
        d = self._odir(ontology_id)
        for model_dir in [p for p in d.iterdir() if p.is_dir()] if d.exists() else []:
            for name in ("class_vectors.npy", "classes.json"):
                f = model_dir / name
                if f.exists():
                    f.unlink()
        self._invalidate(ontology_id)

    def delete_ontology(self, ontology_id: str) -> bool:
        d = self._odir(ontology_id)
        if not (d / "meta.json").exists():
            return False
        (d / "meta.json").unlink()           # first: the ontology stops existing
        shutil.rmtree(d, ignore_errors=True)
        self._invalidate(ontology_id)
        return True

    def wipe_ontology_data(self) -> None:
        if self._ontologies_dir.exists():
            shutil.rmtree(self._ontologies_dir)
        self._ontologies_dir.mkdir(parents=True, exist_ok=True)
        self._invalidate(None)

    # ── Reads ───────────────────────────────────────────────────────────────

    def _meta(self, ontology_id: str) -> Optional[Dict[str, Any]]:
        f = self._odir(ontology_id) / "meta.json"
        return _read_json(f) if f.exists() else None

    def get_ontology_hash(self, ontology_id: str) -> Optional[str]:
        meta = self._meta(ontology_id)
        return meta["summary_hash"] if meta else None

    def get_ontology_embedded_models(self, ontology_id: str) -> Set[str]:
        d = self._odir(ontology_id)
        if not (d / "meta.json").exists():
            return set()
        return {p.name for p in d.iterdir() if p.is_dir() and (p / "ontology_vector.npy").exists()}

    def get_ontology_summary(self, ontology_id: str) -> Optional[List[Dict[str, Any]]]:
        d = self._odir(ontology_id)
        if not (d / "meta.json").exists():
            return None
        try:
            return _read_json(d / "summary.json")
        except (FileNotFoundError, json.JSONDecodeError):
            return []

    def _all_ids(self) -> List[str]:
        if not self._ontologies_dir.exists():
            return []
        ids = []
        for d in self._ontologies_dir.iterdir():
            meta = d / "meta.json"
            if meta.exists():
                ids.append(_read_json(meta)["id"])
        return sorted(ids)

    def list_ontologies(self) -> List[Dict[str, Any]]:
        out = []
        for oid in self._all_ids():
            meta = self._meta(oid) or {}
            out.append({
                "ontologyId": oid,
                "filename": meta.get("filename"),
                "classCount": meta.get("class_count", 0),
                "models": sorted(self.get_ontology_embedded_models(oid)),
            })
        return out

    # ── Cached matrices ─────────────────────────────────────────────────────

    def _classes(self, ontology_id: str, model_key: str) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        with self._lock:
            per_model = self._class_cache.setdefault(ontology_id, {})
            if model_key not in per_model:
                d = self._odir(ontology_id) / model_key
                if (d / "classes.json").exists():
                    metas = _read_json(d / "classes.json")
                    matrix = _normalise_rows(np.load(d / "class_vectors.npy", allow_pickle=False))
                else:
                    metas, matrix = [], np.zeros((0, self.models[model_key].dimensions), np.float32)
                per_model[model_key] = (matrix, metas)
            return per_model[model_key]

    def _onto_vector(self, ontology_id: str, model_key: str) -> Optional[np.ndarray]:
        key = (ontology_id, model_key)
        with self._lock:
            if key not in self._onto_cache:
                f = self._odir(ontology_id) / model_key / "ontology_vector.npy"
                if f.exists():
                    v = np.load(f, allow_pickle=False).astype(np.float32)
                    n = float(np.linalg.norm(v))
                    self._onto_cache[key] = v / n if n else v
                else:
                    self._onto_cache[key] = None
            return self._onto_cache[key]

    def _class_hits(
        self, model_key: str, embedding: Sequence[float], ontology_ids: Optional[List[str]],
        score_threshold: float,
    ) -> List[Dict[str, Any]]:
        hits: List[Dict[str, Any]] = []
        ids = self._all_ids() if ontology_ids is None else [i for i in ontology_ids if self._meta(i)]
        for oid in ids:
            matrix, metas = self._classes(oid, model_key)
            if not metas:
                continue
            scores = _neo4j_scores(matrix, embedding)
            for i in np.nonzero(scores >= score_threshold)[0]:
                m = metas[int(i)]
                hits.append({"ontology_id": oid, "class_id": m["class_id"], "labels": m["labels"],
                             "comment": m["comment"], "score": float(scores[i])})
        hits.sort(key=lambda h: -h["score"])
        return hits

    # ── Similarity search ───────────────────────────────────────────────────

    def query_ontology_index(self, model_key: str, embedding: Sequence[float], top_k: int) -> List[Dict[str, Any]]:
        q = np.asarray(embedding, dtype=np.float32)
        n = float(np.linalg.norm(q))
        results = []
        for oid in self._all_ids():
            v = self._onto_vector(oid, model_key)
            if v is None or n == 0:
                continue
            results.append({
                "ontologyId": oid,
                "filename": (self._meta(oid) or {}).get("filename"),
                "score": float(0.5 * (1.0 + np.dot(v, q / n))),
            })
        results.sort(key=lambda r: -r["score"])
        return results[:top_k]

    def find_similar_classes(
        self, model_key: str, embedding: Sequence[float], ontology_ids: List[str],
        top_k: int, score_threshold: float,
    ) -> List[Dict[str, Any]]:
        return self._class_hits(model_key, embedding, list(ontology_ids), score_threshold)[:top_k]

    def find_classes_all_ontologies(
        self, model_key: str, embedding: Sequence[float], top_k: int, score_threshold: float,
    ) -> List[Dict[str, Any]]:
        return [
            {k: h[k] for k in ("ontology_id", "class_id", "labels", "score")}
            for h in self._class_hits(model_key, embedding, None, score_threshold)[:top_k]
        ]

    def find_classes_covering(
        self, model_key: str, rows: List[Dict[str, Any]], score_threshold: float, top_k_per_class: int,
    ) -> Dict[str, List[Dict[str, Any]]]:
        out: Dict[str, List[Dict[str, Any]]] = {}
        for row in rows:
            hits = self._class_hits(model_key, row["embedding"], None, score_threshold)[:top_k_per_class]
            out[row["name"]] = [
                {"ontology_id": h["ontology_id"], "class_id": h["class_id"],
                 "labels": h["labels"], "score": round(h["score"], 4)}
                for h in hits
            ]
        return out
