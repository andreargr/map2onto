"""
Checks of the Neo4j layer without a database: every ``$parameter`` used in a
Cypher query must be passed to the driver, and FakeStore must expose exactly
the same interface as Neo4jStore (so the end-to-end tests stay meaningful).
Also exercises the CLI against the fake store.
"""

import inspect
import re
from unittest.mock import MagicMock, patch

import pytest

from fakes import FakeEncoder, FakeStore
from map2onto import cli
from map2onto.config import AVAILABLE_MODELS
from map2onto.rag import Map2Onto
from map2onto.store import Neo4jStore


def _public_methods(cls):
    return {
        name: list(inspect.signature(fn).parameters)
        for name, fn in inspect.getmembers(cls, inspect.isfunction)
        if not name.startswith("_")
    }


def test_fake_store_matches_neo4j_store_interface():
    assert _public_methods(FakeStore) == _public_methods(Neo4jStore)


@pytest.fixture
def neo4j_store():
    with patch("neo4j.GraphDatabase.driver") as driver_factory:
        driver = MagicMock()
        driver.execute_query.return_value = MagicMock(records=[])
        session = MagicMock()
        session.run.return_value = []
        driver.session.return_value.__enter__.return_value = session
        driver_factory.return_value = driver
        store = Neo4jStore("bolt://x", "u", "p", models=AVAILABLE_MODELS, database="mydb")
        yield store, driver, session


def _check_params(query, kwargs):
    used = set(re.findall(r"\$(\w+)", query))
    missing = used - set(kwargs)
    assert not missing, f"query uses {missing} but they are not passed:\n{query}"


CALLS = [
    ("upsert_ontology", dict(ontology_id="o", filename="f", content="c", summary="[]",
                             summary_hash="h", class_count=1)),
    ("upsert_ontology_embedding", dict(ontology_id="o", model_key="minilm", embedding=[0.1])),
    ("upsert_class_embeddings", dict(ontology_id="o", model_key="biolord",
                                     records=[{"class_id": "c", "embedding": [0.1], "labels": [],
                                               "comment": "", "synonyms": []}])),
    ("delete_class_embeddings", dict(ontology_id="o")),
    ("wipe_ontology_data", {}),
    ("get_ontology_hash", dict(ontology_id="o")),
    ("get_ontology_embedded_models", dict(ontology_id="o")),
    ("get_ontology_summary", dict(ontology_id="o")),
    ("list_ontologies", {}),
    ("query_ontology_index", dict(model_key="minilm", embedding=[0.1], top_k=3)),
    ("find_similar_classes", dict(model_key="minilm", embedding=[0.1], ontology_ids=["o"],
                                  top_k=3, score_threshold=0.5)),
    ("find_classes_all_ontologies", dict(model_key="minilm", embedding=[0.1], top_k=3, score_threshold=0.5)),
    ("find_classes_covering", dict(model_key="minilm", rows=[{"name": "A", "embedding": [0.1]}],
                                   score_threshold=0.5, top_k_per_class=5)),
]


@pytest.mark.parametrize("method,kwargs", CALLS, ids=[c[0] for c in CALLS])
def test_cypher_parameters_are_passed(neo4j_store, method, kwargs):
    store, driver, _ = neo4j_store
    getattr(store, method)(**kwargs)
    assert driver.execute_query.called
    for call in driver.execute_query.call_args_list:
        query, params = call.args[0], call.kwargs
        assert params["database_"] == "mydb"
        _check_params(query, params)


def test_model_labels_are_used(neo4j_store):
    store, driver, _ = neo4j_store
    store.find_similar_classes("biolord", [0.1], ["o"], 3, 0.5)
    assert ":ClassBioLORD" in driver.execute_query.call_args.args[0]


def test_delete_ontology(neo4j_store):
    store, driver, _ = neo4j_store
    assert store.delete_ontology("o") is False          # not found: nothing deleted
    assert driver.execute_query.call_count == 1
    driver.execute_query.return_value = MagicMock(records=[{"id": "o"}])
    assert store.delete_ontology("o") is True
    queries = [c.args[0] for c in driver.execute_query.call_args_list[1:]]
    assert any("ClassEmbedding" in q for q in queries) and any("OntologyEmbedding" in q for q in queries)


def test_setup_schema_creates_indexes(neo4j_store):
    store, _, session = neo4j_store
    store.setup_schema()
    statements = [c.args[0] for c in session.run.call_args_list]
    assert any("CREATE VECTOR INDEX `idx-embedding-minilm`" in s for s in statements)
    assert any("`vector.dimensions`: 768" in s for s in statements)
    for c in session.run.call_args_list:
        _check_params(c.args[0], c.kwargs)


# ----------------------------------------------------------------- CLI

@pytest.fixture
def cli_rag(monkeypatch):
    store = FakeStore()
    monkeypatch.setattr(cli, "_connect", lambda args, cfg=None: Map2Onto(
        store=store, encoders={"minilm": FakeEncoder()}, parser_config=cfg))
    return store


def test_cli_load_list_entities_delete(cli_rag, data_dir, capsys):
    assert cli.main(["load", str(data_dir)]) == 0
    out = capsys.readouterr().out
    assert "CREATED" in out and "clinic" in out
    assert cli.main(["list"]) == 0
    assert "billing" in capsys.readouterr().out
    assert cli.main(["entities", "Patient", "--ontologies", "clinic", "--top", "1"]) == 0
    assert "Patient ->" in capsys.readouterr().out
    assert cli.main(["delete", "clinic", "ghost"]) == 1
    assert cli.main(["reset", "--yes"]) == 0
    assert cli_rag.ontologies == {}


def test_cli_reports_errors(cli_rag, capsys):
    assert cli.main(["entities", "Patient"]) == 2
    assert "No ontologies are loaded" in capsys.readouterr().err
