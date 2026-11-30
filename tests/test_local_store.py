"""
Tests of the local (folder + NumPy) backend.

The key check is equivalence: the same ontologies and queries give exactly
the same results with LocalStore as with FakeStore, which reproduces Neo4j's
semantics (cosine on the 0.5 * (1 + cos) scale, thresholds, ordering, limits).
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from fakes import FakeEncoder, FakeStore
from map2onto import InvalidInputError, Map2Onto, cli
from map2onto.local_store import LocalStore
from map2onto.rag import choose_backend
from map2onto.store import Neo4jStore
from test_store_and_cli import _public_methods

PUML = """@startuml
class Patient {
  birthDate : date
  name : string
}
class Visit {
}
class Physician {
}
Patient -- Visit : has visit
Visit -- Physician : attended by
@enduml"""

DF = pd.DataFrame({"patient": ["p1"], "visit date": ["x"], "diagnosis": ["Hypertension"],
                   "invoice": ["i"], "zzz": [1]})
ROWS = pd.DataFrame({"dx": ["Hypertension", "Type 2 diabetes mellitus", "Invoice", "Hypertension"]})


def local_rag(path, **kw):
    return Map2Onto.local(path, encoders={"minilm": FakeEncoder()}, **kw)


@pytest.fixture
def pair(tmp_path, data_dir):
    """The same ontologies loaded with the Neo4j-like FakeStore and with LocalStore."""
    neo = Map2Onto(store=FakeStore(), encoders={"minilm": FakeEncoder()})
    loc = local_rag(tmp_path / "index")
    neo.load_ontologies(data_dir)
    loc.load_ontologies(data_dir)
    return neo, loc


def test_interface_matches_neo4j_store():
    assert _public_methods(LocalStore) == _public_methods(Neo4jStore)


QUERIES = [
    ("list", lambda r: r.list_ontologies()),
    ("summary", lambda r: r.get_ontology_summary("clinic")),
    ("entities", lambda r: r.similar_entities("Patient, Doctor, Diagnosis, Invoice", top_class_per_entity=3,
                                              score_threshold=0.55)),
    ("entities+individuals+context", lambda r: r.similar_entities(PUML, "clinic", include_individuals=True,
                                                                  context=True, top_class_per_entity=2)),
    ("ontologies per_class", lambda r: r.similar_ontologies(PUML, include_class_matches=True,
                                                             class_score_threshold=0.7)),
    ("ontologies ontology mode", lambda r: r.similar_ontologies("invoice payment", search_mode="ontology")),
    ("relations", lambda r: r.similar_relations(PUML, top_property_per_relation=2)),
    ("relations free text", lambda r: r.similar_relations("Visit attended by Physician; Invoice paid by Customer",
                                                          score_threshold=0.2)),
    ("annotate columns", lambda r: r.annotate_columns(DF, top_n=0, show_all=True, context=True,
                                                      top_class_per_entity=2)),
    ("annotate rows", lambda r: r.annotate_rows(ROWS, "dx", include_individuals=True, random_state=0,
                                                top_class_per_entity=2)),
    ("recommend", lambda r: r.recommend_ontologies(["patient", "invoice", "visit"], top_n=0)),
]


def _strip(x):
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k != "timing"}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    if isinstance(x, float):
        return round(x, 4)
    return x


@pytest.mark.parametrize("name,query", QUERIES, ids=[q[0] for q in QUERIES])
def test_same_results_as_neo4j_semantics(pair, name, query):
    neo, loc = pair
    assert _strip(query(loc)) == _strip(query(neo))


def test_persists_across_instances(tmp_path, data_dir):
    a = local_rag(tmp_path / "idx")
    a.load_ontologies(data_dir)
    before = a.similar_entities("Patient, Invoice")
    a.close()

    b = local_rag(tmp_path / "idx")
    assert b.ontology_ids() == ["billing", "clinic"]
    assert b.similar_entities("Patient, Invoice")["ontologies"] == before["ontologies"]
    assert b.load_ontology(data_dir / "clinic.ttl")["status"] == "unchanged"


def test_incremental_statuses_and_stale_classes(tmp_path):
    f = tmp_path / "mini.ttl"
    head = ("@prefix : <http://x/#> . @prefix owl: <http://www.w3.org/2002/07/owl#> . "
            "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n")
    f.write_text(head + ':A a owl:Class ; rdfs:label "Alpha" . :B a owl:Class ; rdfs:label "Beta" .')
    rag = local_rag(tmp_path / "idx")
    assert rag.load_ontology(f)["status"] == "created"
    assert rag.load_ontology(f)["status"] == "unchanged"
    f.write_text(head + ':A a owl:Class ; rdfs:label "Alpha" .')
    assert rag.load_ontology(f)["status"] == "updated"
    classes = json.loads((rag.store._odir("mini") / "minilm" / "classes.json").read_text())
    assert [c["class_id"] for c in classes] == ["http://x/#A"]          # Beta removed

    rag2 = Map2Onto.local(tmp_path / "idx", models=["minilm", "biolord"],
                             encoders={"minilm": FakeEncoder(), "biolord": FakeEncoder()})
    r = rag2.load_ontology(f)
    assert r["status"] == "models_added" and r["models"] == ["biolord"]
    assert rag2.list_ontologies()[0]["models"] == ["biolord", "minilm"]


def test_delete_and_reset(tmp_path, data_dir):
    rag = local_rag(tmp_path / "idx")
    rag.load_ontologies(data_dir)
    assert rag.delete_ontology("clinic") is True
    assert rag.delete_ontology("clinic") is False
    assert rag.ontology_ids() == ["billing"]
    assert all(m["ontology_id"] == "billing"
               for m in rag.store.find_classes_all_ontologies("minilm", FakeEncoder().encode("Patient"), 50, 0.0))
    rag.reset()
    assert rag.ontology_ids() == []
    assert (tmp_path / "idx" / "map2onto-index.json").exists()        # the index itself survives


def test_odd_ontology_ids(tmp_path, data_dir):
    rag = local_rag(tmp_path / "idx")
    for oid in ("a/b:c", "../escape", "ÁÉÍ ñ", "x" * 300):
        rag.load_ontology(data_dir / "billing.ttl", ontology_id=oid)
    assert sorted(rag.ontology_ids()) == sorted(["a/b:c", "../escape", "ÁÉÍ ñ", "x" * 300])
    # every ontology lives inside the index, never outside it
    for d in (tmp_path / "idx" / "ontologies").iterdir():
        assert d.parent == tmp_path / "idx" / "ontologies"
    assert not (tmp_path / "escape").exists()
    assert rag.similar_entities("Invoice", "../escape")["ontologies"][0]["mapping"]["Invoice"]


def test_refuses_foreign_folder(tmp_path):
    foreign = tmp_path / "my_documents"
    foreign.mkdir()
    (foreign / "thesis.docx").write_text("important")
    with pytest.raises(InvalidInputError, match="not a map2onto index"):
        local_rag(foreign)
    assert (foreign / "thesis.docx").exists()

    a_file = tmp_path / "file.txt"
    a_file.write_text("x")
    with pytest.raises(InvalidInputError):
        local_rag(a_file)


def test_empty_existing_folder_is_accepted(tmp_path):
    (tmp_path / "empty").mkdir()
    assert local_rag(tmp_path / "empty").ontology_ids() == []


def test_atomic_writes_leave_no_temp_files(tmp_path, data_dir):
    rag = local_rag(tmp_path / "idx")
    rag.load_ontologies(data_dir)
    assert not list((tmp_path / "idx").rglob("*.tmp"))


def test_works_without_neo4j_package(tmp_path, monkeypatch, data_dir):
    import builtins
    real_import = builtins.__import__

    def no_neo4j(name, *args, **kwargs):
        if name == "neo4j" or name.startswith("neo4j."):
            raise ImportError("No module named 'neo4j'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_neo4j)
    rag = local_rag(tmp_path / "idx")
    rag.load_ontology(data_dir / "clinic.ttl")
    assert rag.similar_entities("Patient")["ontologies"]

    from map2onto import DatabaseConnectionError
    with pytest.raises(DatabaseConnectionError, match=r"map2onto\[neo4j\]"):
        Map2Onto.neo4j(password="x")


# ------------------------------------------------------- backend selection

@pytest.fixture
def clean_env(monkeypatch):
    for var in ("MAP2ONTO_PATH", "NEO4J_URI", "NEO4J_PASSWORD", "NEO4J_USER"):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def test_backend_rules(clean_env):
    assert choose_backend() == ("local", "map2onto_index")
    assert choose_backend(path="p") == ("local", "p")
    assert choose_backend(password="x") == ("neo4j", None)
    assert choose_backend(database="d") == ("neo4j", None)
    clean_env.setenv("NEO4J_PASSWORD", "x")
    assert choose_backend() == ("neo4j", None)
    clean_env.setenv("MAP2ONTO_PATH", "env_idx")
    assert choose_backend() == ("local", "env_idx")          # MAP2ONTO_PATH wins over NEO4J_*
    assert choose_backend(uri="bolt://x") == ("neo4j", None)  # explicit arguments win over env
    with pytest.raises(InvalidInputError):
        choose_backend(path="p", password="x")


def test_default_is_local_index_in_cwd(clean_env, tmp_path):
    clean_env.chdir(tmp_path)
    rag = Map2Onto(encoders={"minilm": FakeEncoder()})
    assert rag.backend == "local"
    assert (tmp_path / "map2onto_index" / "map2onto-index.json").exists()
    assert "local" in repr(rag)


def test_cli_with_local_index(clean_env, tmp_path, data_dir, capsys):
    clean_env.setattr(Map2Onto, "get_encoder", lambda self, key=None: FakeEncoder())
    idx = str(tmp_path / "cli_idx")
    assert cli.main(["--path", idx, "load", str(data_dir)]) == 0
    assert "CREATED" in capsys.readouterr().out
    assert cli.main(["--path", idx, "list"]) == 0
    assert "clinic" in capsys.readouterr().out
    assert cli.main(["--path", idx, "entities", "Patient", "--top", "1"]) == 0
    assert "Patient ->" in capsys.readouterr().out
    clean_env.setenv("MAP2ONTO_PATH", idx)
    assert cli.main(["delete", "clinic"]) == 0
    assert cli.main(["list"]) == 0
    assert "clinic" not in capsys.readouterr().out.split("Deleted clinic")[-1]

