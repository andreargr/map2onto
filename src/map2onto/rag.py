# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrea Riquelme
"""The ``Map2Onto`` class: load your ontologies into Neo4j and query them."""

from __future__ import annotations

import io
import logging
import os
import random
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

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
    UnknownModelError,
)
from .extraction import ONTOLOGY_EXTENSIONS, extract_ontology
from .matching import (
    aggregate_by_data_property,
    aggregate_by_object_property,
    LEXICAL_BOOST_WEIGHT,
    boost_class_matches,
    boost_property_hits,
    build_dataprop_index,
    build_objectprop_index,
    cosine_topk,
    rank_individuals_by_similarity,
)
from .text import (
    analyze_input_text,
    camel_to_words,
    entities_from_terms,
    lexical_query_for_relation,
    norm_dtype,
    parse_free_text_entities,
    parse_free_text_relations,
    parse_id_list,
    parse_plantuml_class_attributes,
    parse_plantuml_entities,
    parse_plantuml_relations,
    query_text_for_attribute,
    query_text_for_relation,
)

logger = logging.getLogger(__name__)

PathLike = Union[str, "os.PathLike[str]"]
IdList = Union[str, Iterable[str]]
TableInput = Union[PathLike, Any]  # path, pandas DataFrame or binary file object


DEFAULT_INDEX_PATH = "map2onto_index"
"""Folder used by the local backend when no path or Neo4j settings are given."""


def choose_backend(
    path: Optional[PathLike] = None,
    uri: Optional[str] = None,
    user: Optional[str] = None,
    password: Optional[str] = None,
    database: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    """
    Decide which storage backend to use.

    Precedence: an explicit ``path`` selects the local backend; explicit
    Neo4j settings (``uri``, ``user``, ``password``, ``database``) select
    Neo4j; then the ``MAP2ONTO_PATH`` environment variable (local); then
    ``NEO4J_URI`` / ``NEO4J_PASSWORD`` (Neo4j); otherwise the local backend
    in ``./map2onto_index``.

    Returns:
        ``("local", path)`` or ``("neo4j", None)``.
    """
    neo4j_args = any(v is not None for v in (uri, user, password, database))
    if path is not None and neo4j_args:
        raise InvalidInputError("Pass either path=... (local index) or Neo4j settings, not both.")
    if path is not None:
        return "local", str(path)
    if neo4j_args:
        return "neo4j", None
    if os.environ.get("MAP2ONTO_PATH"):
        return "local", os.environ["MAP2ONTO_PATH"]
    if os.environ.get("NEO4J_URI") or os.environ.get("NEO4J_PASSWORD"):
        return "neo4j", None
    return "local", DEFAULT_INDEX_PATH


def _prefilter(threshold: float) -> float:
    """
    Threshold sent to Neo4j. The lexical boost can add up to
    LEXICAL_BOOST_WEIGHT afterwards, so candidates that only reach the
    threshold thanks to the boost must not be discarded by the database.
    """
    return max(0.0, threshold - LEXICAL_BOOST_WEIGHT)


def _boost_and_filter(query: str, matches: List[Dict[str, Any]], threshold: float) -> List[Dict[str, Any]]:
    """Apply the lexical boost, then keep matches whose final score reaches the threshold."""
    return [m for m in boost_class_matches(query, matches) if m["score"] >= threshold]


_GENERIC_LITERALS = {"literal", "plainliteral", "xmlliteral"}
_STRING_LIKE = {"string", "langstring", "normalizedstring", "token", "anyuri"}


def infer_column_type(values: Any) -> str:
    """
    Infer the datatype family of a table column from its values.

    Args:
        values: A pandas Series (or anything pandas can turn into one).

    Returns:
        ``"number"`` if every non-empty value is numeric, ``"temporal"`` if
        every value reads as a date or time, ``"boolean"`` for boolean
        columns, ``"string"`` otherwise, and ``""`` for an empty column
        (no type filter is applied then).
    """
    import re
    import warnings

    import pandas as pd

    series = pd.Series(values).dropna()
    if isinstance(series.dtype, pd.CategoricalDtype):
        series = series.astype(object)
    series = series[series.astype(str).str.strip() != ""]
    if series.empty:
        return ""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "number"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "temporal"
    text = series.astype(str).str.strip()
    if pd.to_numeric(text, errors="coerce").notna().all():
        return "number"
    if text.map(lambda v: bool(re.search(r"\d", v))).all():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                parsed = pd.to_datetime(text, errors="coerce", format="mixed")
            except (TypeError, ValueError):  # pandas < 2 has no format="mixed"
                parsed = pd.to_datetime(text, errors="coerce")
        if parsed.notna().all():
            return "temporal"
    return "string"


def range_is_compatible(range_label: str, column_type: str) -> bool:
    """
    Whether a data property's range accepts values of ``column_type``.

    Unknown column types, properties without a range and generic ranges
    (``rdfs:Literal``) are always compatible.
    """
    if not column_type or not range_label:
        return True
    family = norm_dtype(range_label.split(",")[0].strip())
    if family in _GENERIC_LITERALS:
        return True
    if family in _STRING_LIKE:
        family = "string"
    return family == column_type


def _merge_property_domains(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Merge matches of the same data property attached to several classes
    (e.g. an ``owl:unionOf`` domain) into one match listing all its domains.

    Each merged match keeps the best score and replaces ``domain_label`` /
    ``domain_iri`` with ``domains``: ``[{"iri", "label"}, ...]``, best first
    (empty for properties without a domain).
    """
    merged: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for m in sorted(candidates, key=lambda c: -c["score"]):
        iri = m["property"]["iri"]
        domain = {"iri": m.get("domain_iri", ""), "label": m.get("domain_label", "")}
        if iri not in merged:
            entry = {k: v for k, v in m.items() if k not in ("domain_iri", "domain_label")}
            entry["domains"] = []
            merged[iri] = entry
            order.append(iri)
        if domain["iri"] and domain not in merged[iri]["domains"]:
            merged[iri]["domains"].append(domain)
    return [merged[i] for i in order]


def _check_range(name: str, value: Any, low: Optional[float], high: Optional[float]) -> None:
    if value is None:
        raise InvalidInputError(f"'{name}' must not be None.")
    if (low is not None and value < low) or (high is not None and value > high):
        bounds = f"between {low} and {high}" if high is not None else f">= {low}"
        raise InvalidInputError(f"'{name}' must be {bounds} (got {value}).")


class _Timer:
    def __init__(self) -> None:
        self.seconds = 0.0

    def __enter__(self) -> "_Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *_: Any) -> None:
        self.seconds += time.perf_counter() - self._t0


class Map2Onto:
    """
    Load your own ontologies and search them semantically.

    Ontologies and embeddings are stored either in a **local folder**
    (default, no server needed) or in **Neo4j**. Use the explicit
    constructors [`Map2Onto.local`][map2onto.Map2Onto.local] and
    [`Map2Onto.neo4j`][map2onto.Map2Onto.neo4j], or let the arguments
    decide (see [`choose_backend`][map2onto.rag.choose_backend]):
    ``path=...`` selects the local backend, Neo4j settings select Neo4j, and
    with neither the environment variables ``MAP2ONTO_PATH`` or
    ``NEO4J_URI``/``NEO4J_PASSWORD`` decide, falling back to a local index
    in ``./map2onto_index``.

    Args:
        uri: Bolt URI of your Neo4j server. Defaults to ``$NEO4J_URI`` or
            ``bolt://localhost:7687``.
        user: Neo4j user. Defaults to ``$NEO4J_USER`` or ``neo4j``.
        password: Neo4j password. Defaults to ``$NEO4J_PASSWORD``.
        path: Folder of a local index. Created if it does not exist.
        database: Neo4j database to use. ``None`` uses the server default.
            Separate databases (Neo4j Enterprise) keep different users'
            ontologies apart on a shared server.
        models: Embedding models to enable, as keys of
            [`AVAILABLE_MODELS`][map2onto.AVAILABLE_MODELS] (``"minilm"``,
            ``"biolord"``) or a ``{key: ModelConfig}`` mapping for custom
            models. Every loaded ontology is embedded with all enabled models.
        default_model: Model used by queries when no ``model_key`` is given.
            Defaults to the first enabled model.
        parser_config: Which RDF predicates hold labels, synonyms and
            descriptions. Defaults to [`ParserConfig()`][map2onto.ParserConfig].
        encoders: Pre-built encoders by model key, e.g. a
            ``SentenceTransformer`` loaded from a local path. Any object with
            an ``encode(texts, normalize_embeddings=True, ...)`` method works.
        verify_connectivity: Check the Neo4j connection on start-up.
        setup_schema: Create the required indexes and constraints on start-up.
        max_entities: Maximum entities / distinct values per query.
        max_relations: Maximum relations per query.
        max_ontology_ids: Maximum ontology IDs per query.
        store: Advanced: a custom storage backend (used in tests).

    Attributes:
        backend: ``"local"``, ``"neo4j"`` or ``"custom"``.

    Raises:
        DatabaseConnectionError: Neo4j is unreachable, rejects the
            credentials, or the ``neo4j`` package is not installed.
        InvalidInputError: The local index folder cannot be used.
        UnknownModelError: A model key in ``models`` is not available.

    Example:
        ```python
        from map2onto import Map2Onto

        with Map2Onto.local("my_index/") as rag:
            rag.load_ontologies("my_ontologies/")
            rag.similar_entities("Patient, Visit")
        ```
    """

    def __init__(
        self,
        uri: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        *,
        path: Optional[PathLike] = None,
        database: Optional[str] = None,
        models: Union[Sequence[str], Mapping[str, ModelConfig]] = (DEFAULT_MODEL_KEY,),
        default_model: Optional[str] = None,
        parser_config: Optional[ParserConfig] = None,
        encoders: Optional[Mapping[str, Any]] = None,
        verify_connectivity: bool = True,
        setup_schema: bool = True,
        max_entities: int = 200,
        max_relations: int = 200,
        max_ontology_ids: int = 50,
        store: Any = None,
    ) -> None:
        self.models = self._resolve_models(models)
        self.default_model = default_model or next(iter(self.models))
        if self.default_model not in self.models:
            raise UnknownModelError(
                f"default_model '{self.default_model}' is not enabled. Enabled: {list(self.models)}"
            )
        self.parser_config = parser_config or ParserConfig()
        self.max_entities = max_entities
        self.max_relations = max_relations
        self.max_ontology_ids = max_ontology_ids

        self._encoders: Dict[str, Any] = dict(encoders or {})
        self._encoder_lock = threading.Lock()
        self._relation_cache: Dict[Tuple[str, str, str], Tuple[Optional[str], np.ndarray, List[tuple]]] = {}
        self._relation_lock = threading.Lock()

        if store is not None:
            self.backend = "custom"
        else:
            self.backend, local_path = choose_backend(path, uri, user, password, database)
        if store is None and self.backend == "local":
            from .local_store import LocalStore

            store = LocalStore(local_path, models=self.models)
            if verify_connectivity:
                store.verify_connectivity()
        elif store is None:
            try:
                from .store import Neo4jStore
                import neo4j  # noqa: F401
            except ImportError as exc:
                raise DatabaseConnectionError(
                    "The Neo4j backend needs the neo4j package: pip install 'map2onto[neo4j]'. "
                    "Or use a local index: Map2Onto.local('my_index/')."
                ) from exc

            uri = uri or os.environ.get("NEO4J_URI", "bolt://localhost:7687")
            user = user or os.environ.get("NEO4J_USER", "neo4j")
            password = password if password is not None else os.environ.get("NEO4J_PASSWORD")
            if password is None:
                raise InvalidInputError(
                    "A Neo4j password is required: pass password=... or set NEO4J_PASSWORD."
                )
            store = Neo4jStore(uri, user, password, models=self.models, database=database)
            if verify_connectivity:
                try:
                    store.verify_connectivity()
                except Exception as exc:
                    store.close()
                    raise DatabaseConnectionError(
                        f"Could not connect to Neo4j at {uri} as '{user}': {exc}"
                    ) from exc
        self.store = store
        if setup_schema:
            self.store.setup_schema()

    @classmethod
    def local(cls, path: PathLike = DEFAULT_INDEX_PATH, **kwargs: Any) -> "Map2Onto":
        """
        Use a local index folder: no server needed.

        Args:
            path: Folder of the index. Created if it does not exist; an
                existing non-empty folder must already be a map2onto index.
            **kwargs: Any other ``Map2Onto`` option (``models``,
                ``parser_config``, ``encoders``, limits...).

        Example:
            ```python
            rag = Map2Onto.local("my_index/")
            ```
        """
        return cls(path=path, **kwargs)

    @classmethod
    def neo4j(
        cls,
        uri: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        *,
        database: Optional[str] = None,
        **kwargs: Any,
    ) -> "Map2Onto":
        """
        Use a Neo4j server (requires ``pip install 'map2onto[neo4j]'``).

        Missing settings are read from ``NEO4J_URI``, ``NEO4J_USER`` and
        ``NEO4J_PASSWORD``.

        Example:
            ```python
            rag = Map2Onto.neo4j("bolt://localhost:7687", "neo4j", "my-password")
            ```
        """
        uri = uri or os.environ.get("NEO4J_URI", "bolt://localhost:7687")
        return cls(uri, user, password, database=database, **kwargs)

    def __repr__(self) -> str:
        where = getattr(self.store, "path", None) or getattr(self.store, "database", None) or ""
        return f"Map2Onto(backend={self.backend!r}{', ' + repr(str(where)) if where else ''})"

    @staticmethod
    def _resolve_models(models: Union[Sequence[str], Mapping[str, ModelConfig]]) -> Dict[str, ModelConfig]:
        if isinstance(models, Mapping):
            resolved = dict(models)
        else:
            if isinstance(models, str):
                models = [models]
            unknown = [k for k in models if k not in AVAILABLE_MODELS]
            if unknown:
                raise UnknownModelError(
                    f"Unknown model(s) {unknown}. Available: {list(AVAILABLE_MODELS)}, "
                    "or pass a {key: ModelConfig} mapping for a custom model."
                )
            resolved = {k: AVAILABLE_MODELS[k] for k in models}
        if not resolved:
            raise InvalidInputError("At least one embedding model must be enabled.")
        return resolved

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the Neo4j connection."""
        self.store.close()

    def __enter__(self) -> "Map2Onto":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Embedding models
    # ------------------------------------------------------------------

    def _model_key(self, model_key: Optional[str]) -> str:
        key = model_key or self.default_model
        if key not in self.models:
            raise UnknownModelError(f"Unknown model_key '{key}'. Enabled models: {list(self.models)}")
        return key

    def get_encoder(self, model_key: Optional[str] = None) -> Any:
        """
        The encoder of a model, loading it on first use.

        Returns:
            A ``SentenceTransformer`` (or the custom encoder passed in ``encoders``).
        """
        key = self._model_key(model_key)
        if key not in self._encoders:
            with self._encoder_lock:
                if key not in self._encoders:
                    name = self.models[key].model_name
                    try:
                        from sentence_transformers import SentenceTransformer
                    except (ImportError, OSError) as exc:
                        raise ModelLoadError(
                            f"Could not import sentence-transformers / PyTorch: {exc}\n"
                            "Check that PyTorch works on its own with: "
                            "python -c \"import torch; print(torch.__version__)\". "
                            "See Installation > Troubleshooting in the documentation."
                        ) from exc
                    logger.info("Loading embedding model '%s' (%s)…", key, name)
                    try:
                        self._encoders[key] = SentenceTransformer(name)
                    except Exception as exc:
                        raise ModelLoadError(
                            f"Could not load the embedding model '{name}': {exc}\n"
                            "The first use downloads it from Hugging Face, so an internet "
                            "connection is needed (or pass a local model via encoders=...)."
                        ) from exc
        return self._encoders[key]

    def _encode(self, model_key: str, texts: Union[str, List[str]]) -> np.ndarray:
        single = isinstance(texts, str)
        batch = [texts] if single else list(texts)
        out = np.asarray(self.get_encoder(model_key).encode(
            batch, batch_size=512, show_progress_bar=False,
            normalize_embeddings=True, convert_to_numpy=True,
        ))
        return out[0] if single else out

    # ------------------------------------------------------------------
    # Loading and managing ontologies
    # ------------------------------------------------------------------

    def load_ontology(
        self,
        path: PathLike,
        ontology_id: Optional[str] = None,
        *,
        store_content: bool = True,
        force: bool = False,
    ) -> Dict[str, Any]:
        """
        Parse one ontology file, embed it and store it in Neo4j.

        Loading is incremental: an unchanged file is skipped, and when a new
        model has been enabled only the missing embeddings are computed.

        Args:
            path: OWL/RDF file (``.ttl``, ``.owl``, ``.rdf``, ``.xml``, ``.n3``,
                ``.nt``, ``.jsonld``).
            ontology_id: ID to store it under. Defaults to the file name
                without extension. Loading a file with an existing ID replaces it.
            store_content: Also store the raw file text in Neo4j.
            force: Recompute everything even if the file is unchanged.

        Returns:
            A dict with ``ontology_id``, ``filename``, ``status`` (``"created"``,
            ``"updated"``, ``"models_added"`` or ``"unchanged"``),
            ``class_count``, ``object_property_count``,
            ``data_property_count`` and ``models`` (models embedded in this call).

        Raises:
            FileNotFoundError: The file does not exist.
            OntologyParseError: The file is not valid RDF/OWL.
            ModelLoadError: The embedding model or PyTorch could not be loaded.
        """
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Ontology file not found: {path}")
        oid = (ontology_id or path.stem).strip()
        if not oid:
            raise InvalidInputError("ontology_id must not be empty.")

        extracted = extract_ontology(path, self.parser_config)
        summary_json = extracted.summary_json()
        summary_hash = extracted.summary_hash()

        existing_hash = self.store.get_ontology_hash(oid)
        content_changed = force or existing_hash != summary_hash

        if content_changed:
            models_to_process = list(self.models)
            status = "created" if existing_hash is None else "updated"
        else:
            embedded = self.store.get_ontology_embedded_models(oid)
            models_to_process = [k for k in self.models if k not in embedded]
            status = "models_added" if models_to_process else "unchanged"

        result = {
            "ontology_id": oid,
            "filename": path.name,
            "status": status,
            "class_count": len(extracted.classes),
            "object_property_count": extracted.object_property_count,
            "data_property_count": extracted.data_property_count,
            "models": models_to_process,
        }
        if status == "unchanged":
            logger.info("'%s' is unchanged and fully embedded: skipped.", oid)
            return result

        # 1) Compute every embedding first, so that a model failure leaves
        #    Neo4j untouched instead of storing a half-loaded ontology.
        summary_text = extracted.summary_text()
        chunks_per_class = [cls.to_text_chunks() for cls in extracted.classes]
        all_texts = [t for chunks in chunks_per_class for t in chunks]

        computed: Dict[str, Tuple[Optional[List[float]], List[Dict[str, Any]]]] = {}
        for mk in models_to_process:
            logger.info("Embedding '%s' with model '%s'…", oid, mk)
            onto_vec = self._encode(mk, summary_text).tolist() if summary_text else None
            records: List[Dict[str, Any]] = []
            if all_texts:
                embeddings = self._encode(mk, all_texts)
                cursor = 0
                for cls, chunks in zip(extracted.classes, chunks_per_class):
                    if not chunks:
                        continue
                    vec = embeddings[cursor:cursor + len(chunks)].mean(axis=0)
                    cursor += len(chunks)
                    records.append({
                        "class_id": cls.id, "embedding": vec.tolist(), "labels": cls.label,
                        "comment": cls.comment, "synonyms": cls.synonyms,
                    })
            computed[mk] = (onto_vec, records)

        # 2) Write to Neo4j.
        if content_changed:
            content = path.read_text(encoding="utf-8", errors="ignore") if store_content else ""
            self.store.upsert_ontology(
                ontology_id=oid, filename=path.name, content=content, summary=summary_json,
                summary_hash=summary_hash, class_count=len(extracted.classes),
            )
            if existing_hash is not None:
                # Drop embeddings of classes that may no longer exist.
                self.store.delete_class_embeddings(oid)
        for mk, (onto_vec, records) in computed.items():
            if onto_vec is not None:
                self.store.upsert_ontology_embedding(oid, mk, onto_vec)
            if records:
                self.store.upsert_class_embeddings(oid, mk, records)

        self._invalidate_relation_cache(oid)
        logger.info("Loaded '%s' (%s): %d classes.", oid, status, len(extracted.classes))
        return result

    def load_ontologies(
        self,
        sources: Union[PathLike, Iterable[PathLike]],
        *,
        recursive: bool = False,
        store_content: bool = True,
        force: bool = False,
        raise_on_error: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Load several ontology files, or every ontology file in a directory.

        Args:
            sources: A file, a directory, or a list of files/directories.
            recursive: Also search sub-directories.
            store_content: See [`load_ontology`][map2onto.Map2Onto.load_ontology].
            force: See [`load_ontology`][map2onto.Map2Onto.load_ontology].
            raise_on_error: Stop at the first file that fails. By default,
                failures are reported with ``status="failed"`` and an
                ``error`` message, and the remaining files are still loaded.

        Returns:
            One result per file, as returned by
            [`load_ontology`][map2onto.Map2Onto.load_ontology].
        """
        if isinstance(sources, (str, os.PathLike)):
            sources = [sources]
        files: List[Path] = []
        for src in sources:
            p = Path(src)
            if p.is_dir():
                pattern = "**/*" if recursive else "*"
                files.extend(sorted(f for f in p.glob(pattern)
                                    if f.is_file() and f.suffix.lower() in ONTOLOGY_EXTENSIONS))
            elif p.is_file():
                files.append(p)
            else:
                raise FileNotFoundError(f"Not a file or directory: {p}")

        seen: Dict[str, Path] = {}
        for f in files:
            if f.stem in seen:
                logger.warning("Duplicate ontology id '%s': '%s' will replace '%s'.", f.stem, f, seen[f.stem])
            seen[f.stem] = f

        results: List[Dict[str, Any]] = []
        for f in files:
            try:
                results.append(self.load_ontology(f, store_content=store_content, force=force))
            except (OntologyParseError, FileNotFoundError, PermissionError, UnicodeDecodeError) as exc:
                # Problems with one file are reported and the batch goes on. Problems
                # with the environment (model, PyTorch, Neo4j) stop the whole batch.
                if raise_on_error:
                    raise
                logger.error("Failed to load '%s': %s", f, exc)
                results.append({"ontology_id": f.stem, "filename": f.name, "status": "failed", "error": str(exc)})
        return results

    def list_ontologies(self) -> List[Dict[str, Any]]:
        """
        The ontologies stored in the database.

        Returns:
            A list of ``{"ontologyId", "filename", "classCount", "models"}``,
            where ``models`` lists the embedding models available for it.
        """
        return self.store.list_ontologies()

    def ontology_ids(self) -> List[str]:
        """Only the IDs of the stored ontologies."""
        return [o["ontologyId"] for o in self.store.list_ontologies()]

    def get_ontology_summary(self, ontology_id: str) -> List[Dict[str, Any]]:
        """
        The extracted content of an ontology: one dict per class with ``id``,
        ``label``, ``comment``, ``synonyms``, ``individuals``,
        ``objectProperties`` and ``dataProperties``.

        Raises:
            OntologyNotFoundError: The ontology does not exist.
        """
        summary = self.store.get_ontology_summary(ontology_id)
        if summary is None:
            raise OntologyNotFoundError([ontology_id], self.ontology_ids())
        return summary

    def delete_ontology(self, ontology_id: str) -> bool:
        """Delete an ontology and its embeddings. Returns ``False`` if it did not exist."""
        deleted = self.store.delete_ontology(ontology_id)
        self._invalidate_relation_cache(ontology_id)
        return deleted

    def reset(self) -> None:
        """Delete **all** ontologies and embeddings stored by this package."""
        self.store.wipe_ontology_data()
        self._invalidate_relation_cache(None)

    # ------------------------------------------------------------------
    # Ontology ID helpers
    # ------------------------------------------------------------------

    def _resolve_ontology_ids(self, ontology_ids: Optional[IdList], default_all: bool = True) -> List[str]:
        loaded = self.ontology_ids()
        if not loaded:
            raise NoOntologiesError("No ontologies are loaded yet. Call load_ontology() or load_ontologies() first.")
        ids = parse_id_list(ontology_ids)
        if not ids:
            if not default_all:
                return []
            ids = loaded
        missing = [i for i in ids if i not in loaded]
        if missing:
            raise OntologyNotFoundError(missing, loaded)
        if len(ids) > self.max_ontology_ids:
            raise LimitExceededError(
                f"Too many ontology ids ({len(ids)}). Maximum allowed is {self.max_ontology_ids}."
            )
        return ids

    def _check_limit(self, count: int, limit: int, what: str) -> None:
        if count > limit:
            raise LimitExceededError(f"Too many {what} ({count}). Maximum allowed is {limit}.")

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def similar_ontologies(
        self,
        text: str,
        *,
        search_mode: str = "per_class",
        minimum_class_coverage: int = 1,
        top_k: Optional[int] = None,
        blacklist: Optional[IdList] = None,
        class_score_threshold: float = 0.8,
        include_class_matches: bool = False,
        timing: bool = False,
        model_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Recommend loaded ontologies for a PlantUML diagram or a list of terms.

        Args:
            text: PlantUML (``@startuml ... @enduml``) or free text with terms
                separated by commas, semicolons or new lines.
            search_mode: ``"per_class"`` ranks ontologies by how many input
                classes they cover; ``"ontology"`` compares the whole text with
                each ontology's summary embedding.
            minimum_class_coverage: (``per_class``) Minimum number of input
                classes an ontology must cover.
            top_k: Maximum ontologies returned (1-100). ``None`` returns all in
                ``per_class`` mode and 10 in ``ontology`` mode.
            blacklist: Ontology IDs to exclude (list or comma-separated string).
            class_score_threshold: (``per_class``) Minimum cosine similarity
                for an input class to count as covered (0-1).
            include_class_matches: (``per_class``) Include the matching classes.
            timing: Add a ``timing`` breakdown.
            model_key: Embedding model; defaults to ``default_model``.

        Returns:
            ``{"search_mode_used", "is_plantuml", "entities_count",
            "relations_count", "warnings", "results"}`` (plus ``timing``).
            See [Querying](querying.md#recommending-ontologies) for the shape of ``results``.
        """
        mk = self._model_key(model_key)
        if search_mode not in ("per_class", "ontology"):
            raise InvalidInputError("search_mode must be 'per_class' or 'ontology'.")
        _check_range("minimum_class_coverage", minimum_class_coverage, 1, None)
        if top_k is not None:
            _check_range("top_k", top_k, 1, 100)
        _check_range("class_score_threshold", class_score_threshold, 0.0, 1.0)

        query_text, analysis = analyze_input_text(text)
        blacklist_ids = set(parse_id_list(blacklist))
        enc_t, search_t = _Timer(), _Timer()

        if search_mode == "ontology":
            lines = [line.strip() for line in query_text.splitlines() if line.strip()] or [query_text]
            with enc_t:
                avg = self._encode(mk, lines).mean(axis=0)
            with search_t:
                records = self.store.query_ontology_index(mk, avg.tolist(), top_k if top_k is not None else 10)
            results = [r for r in records if r["ontologyId"] not in blacklist_ids]
            result: Dict[str, Any] = {
                "search_mode_used": "ontology",
                "is_plantuml": analysis["is_plantuml"],
                "entities_count": analysis["entities_count"],
                "relations_count": analysis["relations_count"],
                "warnings": analysis["warnings"],
                "results": results,
            }
            if timing:
                result["timing"] = self._timing(enc_t, search_t)
            return result

        if analysis["is_plantuml"]:
            if analysis["entities_count"] == 0:
                raise InvalidInputError("Input looks like PlantUML, but no entities were detected.")
            entities = parse_plantuml_entities(query_text)
        else:
            entities = parse_free_text_entities(query_text)
            if not entities:
                raise InvalidInputError("No entities could be derived from the free-text input.")
        class_names = list(entities)
        self._check_limit(len(class_names), self.max_entities, "entities")

        with enc_t:
            embeddings = self._encode(mk, class_names)
        with search_t:
            matches_by_class = self.store.find_classes_covering(
                mk, [{"name": n, "embedding": e.tolist()} for n, e in zip(class_names, embeddings)],
                score_threshold=_prefilter(class_score_threshold), top_k_per_class=20,
            )
        matches_by_class = {
            name: _boost_and_filter(name, matches, class_score_threshold)
            for name, matches in matches_by_class.items()
        }

        per_ontology: Dict[str, Dict[str, Any]] = {}
        for input_class, matches in matches_by_class.items():
            for m in matches:
                bucket = per_ontology.setdefault(m["ontology_id"], {"covered": {}, "best_score": 0.0})
                bucket["covered"].setdefault(input_class, []).append(
                    {"class_id": m["class_id"], "labels": m["labels"], "score": m["score"]}
                )
                bucket["best_score"] = max(bucket["best_score"], m["score"])
        ranked = sorted(per_ontology.items(), key=lambda kv: (-len(kv[1]["covered"]), -kv[1]["best_score"]))

        top: List[Dict[str, Any]] = []
        for oid, data in ranked:
            if len(data["covered"]) < minimum_class_coverage or oid in blacklist_ids:
                continue
            entry: Dict[str, Any] = {"ontologyId": oid, "covered_classes_count": len(data["covered"])}
            if include_class_matches:
                entry["class_matches"] = [
                    {"input_class": ic, "matches": ms} for ic, ms in data["covered"].items()
                ]
            top.append(entry)
        if top_k is not None:
            top = top[:top_k]

        result = {
            "search_mode_used": "per_class",
            "is_plantuml": analysis["is_plantuml"],
            "entities_count": len(class_names),
            "relations_count": analysis["relations_count"],
            "warnings": analysis["warnings"],
            "results": top,
        }
        if timing:
            result["timing"] = self._timing(enc_t, search_t)
        return result

    def similar_entities(
        self,
        text: str,
        ontology_ids: Optional[IdList] = None,
        *,
        top_class_per_entity: int = 1,
        score_threshold: float = 0.5,
        include_individuals: bool = False,
        context: bool = False,
        timing: bool = False,
        model_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Map each input entity to the most similar classes of your ontologies.

        Matching is semantic (cosine similarity), with a small boost for
        exact or near-exact label matches.

        Args:
            text: PlantUML (entities from ``class``/``entity`` blocks) or free
                text (terms separated by commas, semicolons or new lines).
            ontology_ids: Ontologies to search (list or comma-separated string).
                ``None`` searches every loaded ontology.
            top_class_per_entity: Maximum class candidates per entity (1-10).
            score_threshold: Minimum cosine similarity (0.1-1.0).
            include_individuals: Also return each matched class's individuals,
                ranked by similarity to the entity.
            context: Add a ``context`` list with the full metadata of every
                matched class.
            timing: Add a per-ontology ``timing`` breakdown.
            model_key: Embedding model; defaults to ``default_model``.

        Returns:
            ``{"is_plantuml", "warnings", "ontologies": [{"ontology_id",
            "score_threshold", "mapping": {entity: [match, ...]}}]}``
            (plus ``context`` and ``timing``).

        Raises:
            NoOntologiesError: Nothing has been loaded yet.
            OntologyNotFoundError: An ID in ``ontology_ids`` does not exist.
        """
        mk = self._model_key(model_key)
        _check_range("top_class_per_entity", top_class_per_entity, 1, 10)
        _check_range("score_threshold", score_threshold, 0.1, 1.0)
        query_text, analysis = analyze_input_text(text)
        ids = self._resolve_ontology_ids(ontology_ids)

        if analysis["is_plantuml"]:
            if analysis["entities_count"] == 0:
                raise InvalidInputError("Input looks like PlantUML, but no entities were detected.")
            entities = parse_plantuml_entities(query_text)
        else:
            entities = parse_free_text_entities(query_text)
            if not entities:
                raise InvalidInputError("No entities could be derived from the free-text input.")
        self._check_limit(len(entities), self.max_entities, "entities")

        encoder = self.get_encoder(mk) if include_individuals else None
        fetch_k = min(max(top_class_per_entity * 3, top_class_per_entity), 20)
        embedding_cache: Dict[str, List[float]] = {}

        results, timings, context_items, seen_iris = [], [], [], set()
        for oid in ids:
            enc_t, search_t = _Timer(), _Timer()
            raw_mapping: Dict[str, List[Dict[str, Any]]] = {}
            for entity in entities:
                if entity not in embedding_cache:
                    with enc_t:
                        embedding_cache[entity] = self._encode(mk, entity).tolist()
                with search_t:
                    matches = self.store.find_similar_classes(
                        mk, embedding_cache[entity], [oid], fetch_k, _prefilter(score_threshold)
                    )
                raw_mapping[entity] = _boost_and_filter(entity, matches, score_threshold)[:top_class_per_entity]
            timings.append({"ontology_id": oid, **self._timing(enc_t, search_t)})

            classes_by_id: Dict[str, Dict[str, Any]] = {}
            if include_individuals or context:
                summary = self.store.get_ontology_summary(oid) or []
                classes_by_id = {c["id"]: c for c in summary if c.get("id")}

            mapping: Dict[str, List[Dict[str, Any]]] = {}
            for entity, matches in raw_mapping.items():
                entries = []
                for m in matches:
                    entry: Dict[str, Any] = {
                        "score": m["score"],
                        "class": {"iri": m["class_id"], "label": m.get("labels") or [],
                                  "comment": m.get("comment") or ""},
                    }
                    if include_individuals:
                        cls = classes_by_id.get(m["class_id"]) or {}
                        entry["individuals"] = rank_individuals_by_similarity(
                            entity, cls.get("individuals", []), encoder,
                            top_k=top_class_per_entity, score_threshold=score_threshold,
                        )
                    entries.append(entry)
                    iri = m["class_id"]
                    if context and iri not in seen_iris and iri in classes_by_id:
                        seen_iris.add(iri)
                        context_items.append(classes_by_id[iri])
                mapping[entity] = entries
            results.append({"ontology_id": oid, "mapping": mapping, "score_threshold": score_threshold})

        result: Dict[str, Any] = {
            "is_plantuml": analysis["is_plantuml"],
            "warnings": analysis["warnings"],
            "ontologies": results,
        }
        if context:
            result["context"] = context_items
        if timing:
            result["timing"] = timings
        return result

    def similar_relations(
        self,
        text: str,
        ontology_ids: Optional[IdList] = None,
        *,
        top_property_per_relation: int = 1,
        topk_index: int = 30,
        score_threshold: float = 0.0,
        timing: bool = False,
        model_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Match relations and attributes to object and data properties.

        - PlantUML associations (``A -- B : label``) are matched against object
          properties, and class attributes (``name : type``) against data
          properties with a compatible datatype.
        - Free-text items (``"Person works at Company"``) are matched against
          object properties only.

        Args:
            text: PlantUML or free-text relations.
            ontology_ids: Ontologies to search. ``None`` searches all.
            top_property_per_relation: Maximum matches per relation/attribute (1-10).
            topk_index: Candidates considered before aggregation (5-200).
            score_threshold: Minimum cosine similarity (0-1).
            timing: Add a per-ontology ``timing`` breakdown.
            model_key: Embedding model; defaults to ``default_model``.

        Returns:
            ``{"is_plantuml", "warnings", "ontologies": [{"ontology_id",
            "relations", "properties"}]}`` (plus ``timing``).
        """
        mk = self._model_key(model_key)
        _check_range("top_property_per_relation", top_property_per_relation, 1, 10)
        _check_range("topk_index", topk_index, 5, 200)
        _check_range("score_threshold", score_threshold, 0.0, 1.0)
        query_text, analysis = analyze_input_text(text)
        ids = self._resolve_ontology_ids(ontology_ids)

        attributes = parse_plantuml_class_attributes(query_text) if analysis["is_plantuml"] else {}
        if analysis["is_plantuml"]:
            if analysis["relations_count"] == 0 and not attributes:
                raise InvalidInputError("Input looks like PlantUML, but no relations or attributes were detected.")
            relations = parse_plantuml_relations(query_text)
        else:
            relations = parse_free_text_relations(query_text)
            if not relations:
                raise InvalidInputError(
                    "No relations could be derived from the free-text input. Provide something like "
                    "'Person works at Workplace', separated by commas, semicolons or new lines."
                )
        self._check_limit(len(relations), self.max_relations, "relations")

        encoder = self.get_encoder(mk)
        dims = self.models[mk].dimensions
        query_cache: Dict[str, np.ndarray] = {}

        def encode_query(t: str) -> np.ndarray:
            if t not in query_cache:
                query_cache[t] = self._encode(mk, t)
            return query_cache[t]

        all_results, timings = [], []
        for oid in ids:
            t0 = time.perf_counter()
            index_emb, meta = self._relation_index(oid, mk, "object", encoder, dims)
            index_time = time.perf_counter() - t0
            query_time = 0.0

            mapping = []
            for rel in relations:
                qtext = query_text_for_relation(rel)
                if not qtext or index_emb.shape[0] == 0:
                    mapping.append({"raw_relation": rel["raw"], "query_text": qtext, "matches": []})
                    continue
                tq = time.perf_counter()
                hits = cosine_topk(encode_query(qtext), index_emb, k=topk_index)
                hits = boost_property_hits(lexical_query_for_relation(rel), hits, meta)
                query_time += time.perf_counter() - tq
                matches = aggregate_by_object_property(hits, meta, limit=top_property_per_relation)
                if score_threshold > 0:
                    matches = [m for m in matches if m["score"] >= score_threshold]
                if matches:
                    mapping.append({"raw_relation": rel["raw"], "query_text": qtext, "matches": matches})

            properties = []
            dp_time = 0.0
            if attributes:
                t1 = time.perf_counter()
                dp_emb, dp_meta = self._relation_index(oid, mk, "data", encoder, dims)
                dp_time = time.perf_counter() - t1
                if dp_emb.shape[0] > 0:
                    for class_name, attrs in attributes.items():
                        for attr in attrs:
                            qtext = query_text_for_attribute(class_name, attr["name"])
                            if not qtext:
                                continue
                            tq = time.perf_counter()
                            hits = cosine_topk(encode_query(qtext), dp_emb, k=topk_index)
                            hits = boost_property_hits(attr["name"], hits, dp_meta)
                            query_time += time.perf_counter() - tq
                            matches = aggregate_by_data_property(
                                hits, dp_meta, limit=max(top_property_per_relation * 5, 15)
                            )
                            if attr["type"]:
                                wanted = norm_dtype(attr["type"])
                                matches = [
                                    m for m in matches
                                    if not m.get("range_label")
                                    or norm_dtype(m["range_label"].split(",")[0].strip()) == wanted
                                ]
                            matches = matches[:top_property_per_relation]
                            if score_threshold > 0:
                                matches = [m for m in matches if m["score"] >= score_threshold]
                            if matches:
                                properties.append({
                                    "class_name": class_name, "attribute_name": attr["name"],
                                    "attribute_type": attr["type"], "matches": matches,
                                })

            timings.append({
                "ontology_id": oid,
                "index_build_seconds": round(index_time, 4),
                "dp_index_build_seconds": round(dp_time, 4),
                "query_seconds": round(query_time, 4),
                "total_seconds": round(index_time + dp_time + query_time, 4),
            })
            all_results.append({"ontology_id": oid, "relations": mapping, "properties": properties})

        result: Dict[str, Any] = {
            "is_plantuml": analysis["is_plantuml"],
            "warnings": analysis["warnings"],
            "ontologies": all_results,
        }
        if timing:
            result["timing"] = timings
        return result

    def _relation_index(
        self, ontology_id: str, model_key: str, kind: str, encoder: Any, dims: int
    ) -> Tuple[np.ndarray, List[tuple]]:
        current_hash = self.store.get_ontology_hash(ontology_id)
        key = (ontology_id, model_key, kind)
        with self._relation_lock:
            cached = self._relation_cache.get(key)
            if cached is not None and cached[0] == current_hash:
                return cached[1], cached[2]
            summary = self.store.get_ontology_summary(ontology_id) or []
            build = build_objectprop_index if kind == "object" else build_dataprop_index
            emb, meta = build(summary, encoder, dims)
            self._relation_cache[key] = (current_hash, emb, meta)
            return emb, meta

    def _invalidate_relation_cache(self, ontology_id: Optional[str]) -> None:
        with self._relation_lock:
            for key in list(self._relation_cache):
                if ontology_id is None or key[0] == ontology_id:
                    del self._relation_cache[key]

    # ------------------------------------------------------------------
    # Table annotation
    # ------------------------------------------------------------------

    def annotate_columns(
        self,
        data: TableInput,
        *,
        ontology_ids: Optional[IdList] = None,
        top_class_per_entity: int = 1,
        top_n: int = 2,
        score_threshold: float = 0.5,
        context: bool = False,
        show_all: bool = False,
        timing: bool = False,
        model_key: Optional[str] = None,
        include_properties: bool = False,
        sep: str = ",",
        sheet_name: Union[int, str] = 0,
    ) -> Dict[str, Any]:
        """
        Annotate the column headers of a table with ontology classes and,
        optionally, data properties.

        Args:
            data: A pandas ``DataFrame``, a path to a ``.csv``/``.tsv``/``.xls``/
                ``.xlsx`` file, or a binary file object.
            ontology_ids: Ontologies to annotate against. ``None`` lets the
                library recommend them from the column names.
            top_class_per_entity: Maximum class candidates per column (1-10).
            top_n: When recommending, how many ontologies to use (ties
                included); ``0`` keeps all that received a vote.
            score_threshold: Minimum cosine similarity (0.1-1.0).
            context: Add a ``context`` field with the candidates per column.
            show_all: Include columns without matches as empty lists.
            timing: Add a ``timing`` breakdown.
            model_key: Embedding model; defaults to ``default_model``.
            include_properties: Also match each column against the data
                properties of the ontologies (e.g. ``credits`` -> a
                ``credits`` property with an ``xsd:integer`` range). Only
                properties whose datatype fits the column's values are
                kept. Scores use the same scale and threshold as classes.
            sep: Field separator for CSV files.
            sheet_name: Sheet to read from Excel files.

        Returns:
            ``{"model_key", "ontologies": [{"ontology_id", "score_threshold",
            "mapping"}]}`` (plus ``timing`` and ``context``). With
            ``include_properties=True``, each ontology also has a
            ``property_mapping`` (column -> data property matches) and the
            result has ``column_types`` (column -> inferred datatype family).
            A property attached to several classes appears once, with all
            of them in ``domains``.
        """
        mk = self._model_key(model_key)
        self._check_annotation_args(top_class_per_entity, top_n, score_threshold)
        df = self._read_table(data, sep=sep, sheet_name=sheet_name)
        entities = entities_from_terms(df.columns)
        if not entities:
            raise InvalidInputError("No valid entities found in the column headers.")
        self._check_limit(len(entities), self.max_entities, "column headers")
        target = self._annotation_targets(ontology_ids, list(entities), mk, top_n)
        result = {"model_key": mk, **self._annotate(
            entities, target, mk, top_class_per_entity, score_threshold,
            include_individuals=False, include_context=context, show_unmatched=show_all, include_timing=timing,
        )}
        if include_properties:
            t0 = time.perf_counter()
            column_types = {name: infer_column_type(df[col]) for col in df.columns
                            if (name := str(col).strip()) in entities}
            by_onto = self._annotate_properties(
                list(entities), column_types, target, mk, top_class_per_entity, score_threshold, show_all,
            )
            for onto in result["ontologies"]:
                onto["property_mapping"] = by_onto.get(onto["ontology_id"], {})
            result["column_types"] = column_types
            if timing:
                result["timing"][0]["property_search_seconds"] = round(time.perf_counter() - t0, 4)
        return result

    def _annotate_properties(
        self,
        columns: List[str],
        column_types: Dict[str, str],
        ontology_ids: List[str],
        model_key: str,
        top_k: int,
        score_threshold: float,
        show_unmatched: bool,
    ) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
        """Match column names against data properties (scores on the class scale)."""
        encoder = self.get_encoder(model_key)
        dims = self.models[model_key].dimensions
        queries = {c: camel_to_words(c) or c for c in columns}
        query_embs = dict(zip(columns, self._encode(model_key, [queries[c] for c in columns]))) if columns else {}
        out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for oid in ontology_ids:
            index_emb, meta = self._relation_index(oid, model_key, "data", encoder, dims)
            mapping: Dict[str, List[Dict[str, Any]]] = {}
            for col in columns:
                matches: List[Dict[str, Any]] = []
                if index_emb.shape[0] > 0:
                    # Ignore the variant that is only the domain class label: a column
                    # named like a class ("student") must not match every property
                    # of that class ("student id", "birth date"...).
                    hits = [
                        (i, s) for i, s in cosine_topk(query_embs[col], index_emb, k=index_emb.shape[0])
                        if not (meta[i][7] == "token" and meta[i][8] == meta[i][2])
                    ][:30]
                    # Same scale as class scores (Neo4j's 0.5 * (1 + cosine)), then the same boost.
                    hits = [(i, 0.5 * (1.0 + s)) for i, s in hits]
                    hits = boost_property_hits(col, hits, meta)
                    candidates = aggregate_by_data_property(hits, meta, limit=len(hits))
                    matches = [
                        m for m in _merge_property_domains(candidates)
                        if m["score"] >= score_threshold
                        and range_is_compatible(m.get("range_label", ""), column_types.get(col, ""))
                    ][:top_k]
                if matches or show_unmatched:
                    mapping[col] = matches
            out[oid] = mapping
        return out

    def annotate_rows(
        self,
        data: TableInput,
        column_name: str,
        *,
        ontology_ids: Optional[IdList] = None,
        top_class_per_entity: int = 1,
        top_n: int = 2,
        score_threshold: float = 0.5,
        include_individuals: bool = False,
        context: bool = False,
        show_all: bool = False,
        timing: bool = False,
        model_key: Optional[str] = None,
        sample_size: int = 50,
        random_state: Optional[int] = None,
        sep: str = ",",
        sheet_name: Union[int, str] = 0,
    ) -> Dict[str, Any]:
        """
        Annotate the unique values of one column with ontology classes.

        Args:
            data: A pandas ``DataFrame``, a table file path, or a binary file object.
            column_name: Column whose values are annotated.
            ontology_ids: Ontologies to annotate against. ``None`` recommends
                them from a random sample of the values.
            top_class_per_entity: Maximum class candidates per value (1-10).
            top_n: When recommending, how many ontologies to use.
            score_threshold: Minimum cosine similarity (0.1-1.0).
            include_individuals: Also return each matched class's individuals,
                ranked by similarity to the value.
            context: Add a ``context`` field with the candidates per value.
            show_all: Include values without matches as empty lists.
            timing: Add a ``timing`` breakdown.
            model_key: Embedding model; defaults to ``default_model``.
            sample_size: Values sampled to recommend ontologies.
            random_state: Seed for that sample, for reproducible recommendations.
            sep: Field separator for CSV files.
            sheet_name: Sheet to read from Excel files.

        Returns:
            Same shape as [`annotate_columns`][map2onto.Map2Onto.annotate_columns],
            with cell values as ``mapping`` keys.

        Raises:
            ColumnNotFoundError: The column does not exist (``available`` lists the columns).
            LimitExceededError: The column has more than ``max_entities`` distinct values.
        """
        mk = self._model_key(model_key)
        self._check_annotation_args(top_class_per_entity, top_n, score_threshold)
        df = self._read_table(data, sep=sep, sheet_name=sheet_name)
        col = (column_name or "").strip()
        if not col:
            raise InvalidInputError("column_name must not be empty.")
        if col not in df.columns:
            raise ColumnNotFoundError(col, [str(c) for c in df.columns])

        values = [str(v) for v in df[col].dropna().unique()]
        entities = entities_from_terms(values)
        if not entities:
            raise InvalidInputError(f"Column '{col}' has no non-empty values.")
        self._check_limit(len(entities), self.max_entities, f"distinct values in column '{col}'")

        names = list(entities)
        sample = random.Random(random_state).sample(names, min(sample_size, len(names)))
        target = self._annotation_targets(ontology_ids, sample, mk, top_n)
        return {"model_key": mk, **self._annotate(
            entities, target, mk, top_class_per_entity, score_threshold,
            include_individuals=include_individuals, include_context=context,
            show_unmatched=show_all, include_timing=timing,
        )}

    @staticmethod
    def _check_annotation_args(top_class_per_entity: int, top_n: int, score_threshold: float) -> None:
        _check_range("top_class_per_entity", top_class_per_entity, 1, 10)
        _check_range("top_n", top_n, 0, None)
        _check_range("score_threshold", score_threshold, 0.1, 1.0)

    @staticmethod
    def _read_table(data: TableInput, *, sep: str, sheet_name: Union[int, str]):
        import pandas as pd

        if isinstance(data, pd.DataFrame):
            return data
        if isinstance(data, (str, os.PathLike)):
            path = Path(data)
            if not path.is_file():
                raise FileNotFoundError(f"Table file not found: {path}")
            ext = path.suffix.lower()
            if ext in (".xls", ".xlsx", ".xlsm"):
                return pd.read_excel(path, sheet_name=sheet_name)
            if ext == ".tsv":
                return pd.read_csv(path, sep="\t")
            if ext in (".csv", ".txt"):
                return pd.read_csv(path, sep=sep)
            raise InvalidInputError(f"Unsupported table extension '{ext}'. Use .csv, .tsv, .xls or .xlsx.")
        if hasattr(data, "read"):
            name = str(getattr(data, "name", "")).lower()
            content = data.read()
            if isinstance(content, str):
                content = content.encode("utf-8")
            if name.endswith((".xls", ".xlsx", ".xlsm")):
                return pd.read_excel(io.BytesIO(content), sheet_name=sheet_name)
            return pd.read_csv(io.BytesIO(content), sep=sep)
        raise InvalidInputError(
            f"data must be a pandas DataFrame, a file path or a binary file object, not {type(data).__name__}."
        )

    def _annotation_targets(
        self, ontology_ids: Optional[IdList], texts: List[str], model_key: str, top_n: int
    ) -> List[str]:
        ids = self._resolve_ontology_ids(ontology_ids, default_all=False)
        if ids:
            return ids
        return self.recommend_ontologies(texts, top_n=top_n, model_key=model_key)

    def recommend_ontologies(
        self,
        texts: Sequence[str],
        *,
        top_n: int = 2,
        class_score_threshold: float = 0.8,
        model_key: Optional[str] = None,
    ) -> List[str]:
        """
        Vote for the best ontology of each text and return the most voted.

        Each text votes for the ontology of its best class match above
        ``class_score_threshold``; texts without such a match vote for the
        closest ontology summary instead.

        Args:
            texts: Terms such as column names or cell values.
            top_n: Number of ontologies to return, ties included; ``0`` returns all.
            class_score_threshold: Minimum similarity for a class-level vote.
            model_key: Embedding model; defaults to ``default_model``.

        Returns:
            Ontology IDs, most voted first.
        """
        mk = self._model_key(model_key)
        if not self.ontology_ids():
            raise NoOntologiesError("No ontologies are loaded yet.")
        votes: Counter = Counter()
        texts = [t for t in texts if str(t).strip()]
        if not texts:
            return []
        texts = [str(t) for t in texts]
        embeddings = self._encode(mk, texts)
        for text, emb in zip(texts, embeddings):
            matches = self.store.find_classes_all_ontologies(
                mk, emb.tolist(), 50, _prefilter(class_score_threshold)
            )
            matches = _boost_and_filter(text, matches, class_score_threshold)
            if matches:
                best = max(matches, key=lambda m: m["score"])
                votes[best["ontology_id"]] += 1
                continue
            records = self.store.query_ontology_index(mk, emb.tolist(), 1)
            if records:
                votes[records[0]["ontologyId"]] += 1
        ranked = votes.most_common()
        if top_n > 0 and len(ranked) > top_n:
            threshold = ranked[top_n - 1][1]
            return [oid for oid, count in ranked if count >= threshold]
        return [oid for oid, _ in ranked]

    def _annotate(
        self,
        entities: Dict[str, Any],
        ontology_ids: List[str],
        model_key: str,
        top_class_per_entity: int,
        score_threshold: float,
        *,
        include_individuals: bool,
        include_context: bool,
        show_unmatched: bool,
        include_timing: bool,
    ) -> Dict[str, Any]:
        enc_t, search_t = _Timer(), _Timer()
        encoder = self.get_encoder(model_key) if include_individuals else None
        summaries: Dict[str, Dict[str, Dict[str, Any]]] = {}
        grouped: Dict[str, Dict[str, List[Dict[str, Any]]]] = {oid: {} for oid in ontology_ids}
        candidates: Dict[str, List[Dict[str, Any]]] = {}
        fetch_k = min(max(top_class_per_entity * 3, top_class_per_entity), 20)

        names = list(entities)
        if names and ontology_ids:
            with enc_t:
                embeddings = self._encode(model_key, names)
        else:
            embeddings = []

        for name, emb in zip(names, embeddings):
            with search_t:
                raw = self.store.find_similar_classes(
                    model_key, emb.tolist(), ontology_ids, fetch_k, _prefilter(score_threshold)
                )
            matches = _boost_and_filter(name, raw, score_threshold)[:top_class_per_entity]

            if include_context:
                candidates[name] = [
                    {"ontology_id": m["ontology_id"], "iri": m["class_id"], "label": m.get("labels") or [],
                     "comment": m.get("comment") or "", "score": round(m["score"], 4)}
                    for m in matches
                ]
            if not matches and show_unmatched:
                for oid in ontology_ids:
                    grouped[oid][name] = []
                continue
            for m in matches:
                oid = m["ontology_id"]
                if oid not in grouped:
                    continue
                entry: Dict[str, Any] = {
                    "score": round(m["score"], 4),
                    "class": {"iri": m["class_id"], "label": m.get("labels") or [],
                              "comment": m.get("comment") or ""},
                }
                if include_individuals:
                    if oid not in summaries:
                        summary = self.store.get_ontology_summary(oid) or []
                        summaries[oid] = {c["id"]: c for c in summary if c.get("id")}
                    cls = summaries[oid].get(m["class_id"]) or {}
                    entry["individuals"] = rank_individuals_by_similarity(
                        name, cls.get("individuals", []), encoder,
                        top_k=top_class_per_entity, score_threshold=score_threshold,
                    )
                grouped[oid].setdefault(name, []).append(entry)

        result: Dict[str, Any] = {
            "ontologies": [
                {"ontology_id": oid, "score_threshold": score_threshold, "mapping": grouped[oid]}
                for oid in ontology_ids
            ]
        }
        if include_timing:
            result["timing"] = [self._timing(enc_t, search_t)]
        if include_context:
            result["context"] = {
                "description": f"Top {top_class_per_entity} candidates per entity",
                "entities": candidates,
            }
        return result

    @staticmethod
    def _timing(enc_t: _Timer, search_t: _Timer) -> Dict[str, float]:
        return {
            "encoding_seconds": round(enc_t.seconds, 4),
            "search_seconds": round(search_t.seconds, 4),
            "total_seconds": round(enc_t.seconds + search_t.seconds, 4),
        }
