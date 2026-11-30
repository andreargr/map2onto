# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrea Riquelme
"""
Neo4j persistence layer.

Graph schema (compatible with the original Ontology RAG API):

- ``(:Ontology {id, filename, content, summary, summary_hash, class_count})``
- ``(:OntologyEmbedding:<ontology_label> {ontology_id, vector, model_key, updated_at})``,
  linked with ``HAS_EMBEDDING`` and covered by a vector index.
- ``(:ClassEmbedding:<class_label> {class_id, ontology_id, vector, model_key,
  labels, comment, synonyms, updated_at})``, linked with ``HAS_CLASS_EMBEDDING``.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional, Sequence, Set

from .config import ModelConfig

logger = logging.getLogger(__name__)
logging.getLogger("neo4j").setLevel(logging.ERROR)


def _transient_errors():
    from neo4j.exceptions import ServiceUnavailable, TransientError

    return (ServiceUnavailable, TransientError)


class Neo4jStore:
    """
    Reads and writes ontologies and embeddings in Neo4j.

    Args:
        uri: Bolt URI, e.g. ``bolt://localhost:7687``.
        user: Neo4j user.
        password: Neo4j password.
        models: Enabled embedding models (key -> config).
        database: Neo4j database name; ``None`` uses the server default.
    """

    def __init__(
        self,
        uri: str,
        user: str,
        password: str,
        models: Dict[str, ModelConfig],
        database: Optional[str] = None,
    ) -> None:
        from neo4j import GraphDatabase

        self.models = dict(models)
        self.database = database
        self._driver = GraphDatabase.driver(uri, auth=(user, password))

    # ── Plumbing ────────────────────────────────────────────────────────────

    def close(self) -> None:
        self._driver.close()

    def verify_connectivity(self) -> None:
        self._driver.verify_connectivity()

    def _run(self, query: str, retries: int = 3, **params: Any):
        """Execute a query, retrying transient failures with exponential backoff."""
        transient = _transient_errors()
        for attempt in range(1, retries + 1):
            try:
                return self._driver.execute_query(query, database_=self.database, **params)
            except transient as exc:
                if attempt == retries:
                    raise
                wait = 1.6 ** attempt
                logger.warning("Transient Neo4j error (attempt %d/%d): %s. Retrying in %.1fs.",
                               attempt, retries, exc, wait)
                time.sleep(wait)

    def _run_schema(self, query: str, **params: Any) -> List[Any]:
        """Run a schema/administration statement in an auto-commit session."""
        with self._driver.session(database=self.database) as session:
            return list(session.run(query, **params))

    # ── Schema ──────────────────────────────────────────────────────────────

    def setup_schema(self, force_rebuild: bool = False) -> None:
        """Create constraints, vector indexes and range indexes (idempotent)."""
        try:
            self._run_schema(
                "CREATE CONSTRAINT ontology_id_unique IF NOT EXISTS "
                "FOR (o:Ontology) REQUIRE o.id IS UNIQUE"
            )
        except Exception as exc:
            logger.warning("Could not create the Ontology.id constraint: %s", exc)

        for cfg in self.models.values():
            constraint = f"{cfg.class_label.lower()}_class_unique"
            try:
                self._run_schema(
                    f"CREATE CONSTRAINT {constraint} IF NOT EXISTS "
                    f"FOR (c:{cfg.class_label}) REQUIRE (c.class_id, c.ontology_id) IS UNIQUE"
                )
            except Exception as exc:
                logger.warning("Could not create composite constraint for :%s: %s", cfg.class_label, exc)

            exists = bool(self._run_schema(
                "SHOW INDEXES YIELD name WHERE name = $name RETURN name", name=cfg.index_name
            ))
            if force_rebuild or not exists:
                if force_rebuild:
                    self._run_schema(f"DROP INDEX `{cfg.index_name}` IF EXISTS")
                self._run_schema(
                    f"CREATE VECTOR INDEX `{cfg.index_name}` IF NOT EXISTS "
                    f"FOR (e:{cfg.ontology_label}) ON (e.vector) "
                    f"OPTIONS {{indexConfig: {{`vector.dimensions`: {cfg.dimensions}, "
                    f"`vector.similarity_function`: 'cosine'}}}}"
                )
            self._run_schema(
                f"CREATE INDEX idx_{cfg.class_label}_ontology_id_filter IF NOT EXISTS "
                f"FOR (n:{cfg.class_label}) ON (n.ontology_id)"
            )

    # ── Writes ──────────────────────────────────────────────────────────────

    def upsert_ontology(
        self, ontology_id: str, filename: str, content: str,
        summary: str, summary_hash: str, class_count: int,
    ) -> None:
        self._run(
            """
            MERGE (o:Ontology {id: $id})
            SET o.filename     = $filename,
                o.content      = $content,
                o.summary      = $summary,
                o.summary_hash = $summary_hash,
                o.class_count  = $class_count
            """,
            id=ontology_id, filename=filename, content=content,
            summary=summary, summary_hash=summary_hash, class_count=class_count,
        )

    def upsert_ontology_embedding(self, ontology_id: str, model_key: str, embedding: List[float]) -> None:
        label = self.models[model_key].ontology_label
        self._run(
            f"""
            MATCH (o:Ontology {{id: $ontology_id}})
            MERGE (e:OntologyEmbedding:{label} {{ontology_id: $ontology_id}})
            SET e.vector     = $embedding,
                e.model_key  = $model_key,
                e.updated_at = datetime()
            MERGE (o)-[:HAS_EMBEDDING]->(e)
            """,
            ontology_id=ontology_id, model_key=model_key, embedding=embedding,
        )

    def upsert_class_embeddings(
        self, ontology_id: str, model_key: str, records: List[Dict[str, Any]], batch_size: int = 5000,
    ) -> None:
        """Write class embeddings in batches. Each record has class_id, embedding, labels, comment, synonyms."""
        label = self.models[model_key].class_label
        for i in range(0, len(records), batch_size):
            self._run(
                f"""
                MATCH (o:Ontology {{id: $ontology_id}})
                UNWIND $records AS rec
                MERGE (ce:ClassEmbedding:{label} {{class_id: rec.class_id, ontology_id: $ontology_id}})
                SET ce.vector     = rec.embedding,
                    ce.model_key  = $model_key,
                    ce.labels     = rec.labels,
                    ce.comment    = rec.comment,
                    ce.synonyms   = rec.synonyms,
                    ce.updated_at = datetime()
                MERGE (o)-[:HAS_CLASS_EMBEDDING]->(ce)
                """,
                ontology_id=ontology_id, model_key=model_key, records=records[i:i + batch_size],
            )

    def delete_class_embeddings(self, ontology_id: str) -> None:
        """Remove every class embedding of an ontology (before re-embedding changed content)."""
        self._run("MATCH (ce:ClassEmbedding {ontology_id: $id}) DETACH DELETE ce", id=ontology_id)

    def delete_ontology(self, ontology_id: str) -> bool:
        """Delete an ontology and all its embeddings. Returns False if it did not exist."""
        if not self._exists(ontology_id):
            return False
        self._run("MATCH (ce:ClassEmbedding {ontology_id: $id}) DETACH DELETE ce", id=ontology_id)
        self._run("MATCH (e:OntologyEmbedding {ontology_id: $id}) DETACH DELETE e", id=ontology_id)
        self._run("MATCH (o:Ontology {id: $id}) DETACH DELETE o", id=ontology_id)
        return True

    def wipe_ontology_data(self) -> None:
        """Delete every Ontology, OntologyEmbedding and ClassEmbedding node."""
        for label in ("ClassEmbedding", "OntologyEmbedding", "Ontology"):
            self._run(f"MATCH (n:{label}) DETACH DELETE n")

    # ── Reads ───────────────────────────────────────────────────────────────

    def _exists(self, ontology_id: str) -> bool:
        records = self._run("MATCH (o:Ontology {id: $id}) RETURN o.id AS id", id=ontology_id).records
        return bool(records)

    def get_ontology_hash(self, ontology_id: str) -> Optional[str]:
        records = self._run(
            "MATCH (o:Ontology {id: $id}) RETURN o.summary_hash AS hash", id=ontology_id
        ).records
        return records[0]["hash"] if records else None

    def get_ontology_embedded_models(self, ontology_id: str) -> Set[str]:
        records = self._run(
            """
            MATCH (o:Ontology {id: $id})-[:HAS_EMBEDDING]->(e:OntologyEmbedding)
            RETURN DISTINCT e.model_key AS model_key
            """,
            id=ontology_id,
        ).records
        return {r["model_key"] for r in records}

    def get_ontology_summary(self, ontology_id: str) -> Optional[List[Dict[str, Any]]]:
        """The stored class summary, or None if the ontology does not exist."""
        records = self._run(
            "MATCH (o:Ontology {id: $id}) RETURN o.summary AS summary", id=ontology_id
        ).records
        if not records:
            return None
        try:
            return json.loads(records[0]["summary"] or "[]")
        except (json.JSONDecodeError, TypeError):
            logger.warning("Could not parse the summary of ontology '%s'.", ontology_id)
            return []

    def list_ontologies(self) -> List[Dict[str, Any]]:
        records = self._run(
            """
            MATCH (o:Ontology)
            OPTIONAL MATCH (o)-[:HAS_EMBEDDING]->(e:OntologyEmbedding)
            RETURN o.id AS ontologyId, o.filename AS filename, o.class_count AS classCount,
                   o.summary AS summary, collect(DISTINCT e.model_key) AS models
            ORDER BY o.id
            """
        ).records
        result = []
        for r in records:
            class_count = r["classCount"]
            if class_count is None:  # ontologies stored by older loaders
                try:
                    class_count = len([c for c in json.loads(r["summary"] or "[]") if c.get("id")])
                except (json.JSONDecodeError, TypeError):
                    class_count = 0
            result.append({
                "ontologyId": r["ontologyId"],
                "filename": r["filename"],
                "classCount": class_count,
                "models": sorted(m for m in r["models"] if m),
            })
        return result

    # ── Similarity search ───────────────────────────────────────────────────

    def query_ontology_index(self, model_key: str, embedding: Sequence[float], top_k: int) -> List[Dict[str, Any]]:
        """Nearest ontologies by their summary embedding (vector index)."""
        records = self._run(
            """
            CALL db.index.vector.queryNodes($index_name, $top_k, $embedding)
            YIELD node AS emb, score
            MATCH (o:Ontology)-[:HAS_EMBEDDING]->(emb)
            RETURN o.id AS ontologyId, o.filename AS filename, score
            ORDER BY score DESC
            """,
            index_name=self.models[model_key].index_name, top_k=top_k, embedding=list(embedding),
        ).records
        return [dict(r) for r in records]

    def find_similar_classes(
        self, model_key: str, embedding: Sequence[float], ontology_ids: List[str],
        top_k: int, score_threshold: float,
    ) -> List[Dict[str, Any]]:
        """Classes of the given ontologies with cosine >= threshold, best first."""
        label = self.models[model_key].class_label
        records = self._run(
            f"""
            MATCH (ce:{label})
            WHERE ce.ontology_id IN $ontology_ids
              AND vector.similarity.cosine(ce.vector, $embedding) >= $score_threshold
            RETURN ce.ontology_id AS ontology_id,
                   ce.class_id    AS class_id,
                   ce.labels      AS labels,
                   ce.comment     AS comment,
                   vector.similarity.cosine(ce.vector, $embedding) AS score
            ORDER BY score DESC
            LIMIT $top_k
            """,
            embedding=list(embedding), ontology_ids=list(ontology_ids),
            score_threshold=score_threshold, top_k=top_k,
        ).records
        return [dict(r) for r in records]

    def find_classes_all_ontologies(
        self, model_key: str, embedding: Sequence[float], top_k: int, score_threshold: float,
    ) -> List[Dict[str, Any]]:
        """Classes of every ontology with cosine >= threshold, best first."""
        label = self.models[model_key].class_label
        records = self._run(
            f"""
            MATCH (ce:{label})
            WHERE vector.similarity.cosine(ce.vector, $embedding) >= $score_threshold
            WITH ce, vector.similarity.cosine(ce.vector, $embedding) AS score
            ORDER BY score DESC
            LIMIT $top_k
            RETURN ce.ontology_id AS ontology_id, ce.class_id AS class_id,
                   ce.labels AS labels, score
            """,
            embedding=list(embedding), score_threshold=score_threshold, top_k=top_k,
        ).records
        return [dict(r) for r in records]

    def find_classes_covering(
        self, model_key: str, rows: List[Dict[str, Any]], score_threshold: float, top_k_per_class: int,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """For each ``{"name", "embedding"}`` row, every class with cosine >= threshold."""
        label = self.models[model_key].class_label
        records = self._run(
            f"""
            UNWIND $rows AS row
            MATCH (ce:{label})
            WITH row, ce, vector.similarity.cosine(ce.vector, row.embedding) AS score
            WHERE score >= $score_threshold
            WITH row.name AS input_class, ce, score
            ORDER BY input_class, score DESC
            WITH input_class, collect({{
                ontology_id: ce.ontology_id,
                class_id: ce.class_id,
                labels: ce.labels,
                score: score
            }})[0..$top_k] AS matches
            RETURN input_class, matches
            """,
            rows=[{"name": r["name"], "embedding": list(r["embedding"])} for r in rows],
            score_threshold=score_threshold, top_k=top_k_per_class,
        ).records
        out = {
            r["input_class"]: [
                {"ontology_id": m["ontology_id"], "class_id": m["class_id"],
                 "labels": m.get("labels") or [], "score": round(m["score"], 4)}
                for m in r["matches"]
            ]
            for r in records
        }
        for row in rows:
            out.setdefault(row["name"], [])
        return out
