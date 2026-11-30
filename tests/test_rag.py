"""End-to-end tests of Map2Onto with an in-memory store and a fake encoder."""

import io

import pandas as pd
import pytest

from fakes import FakeEncoder, FakeStore
from map2onto import (
    ColumnNotFoundError,
    InvalidInputError,
    LimitExceededError,
    NoOntologiesError,
    OntologyNotFoundError,
    Map2Onto,
    UnknownModelError,
)

EX = "http://example.org/clinic#"


# ------------------------------------------------------------- loading

def test_load_directory(rag, data_dir, store):
    results = rag.load_ontologies(data_dir)
    assert {r["ontology_id"]: r["status"] for r in results} == {"billing": "created", "clinic": "created"}
    clinic = next(r for r in results if r["ontology_id"] == "clinic")
    assert clinic["class_count"] == 5
    assert clinic["object_property_count"] == 3 and clinic["data_property_count"] == 3
    assert {o["ontologyId"] for o in rag.list_ontologies()} == {"billing", "clinic"}
    assert rag.list_ontologies()[1]["models"] == ["minilm"]
    assert store.schema_calls == 1


def test_reload_is_incremental(loaded, data_dir):
    assert loaded.load_ontology(data_dir / "clinic.ttl")["status"] == "unchanged"
    assert loaded.load_ontology(data_dir / "clinic.ttl", force=True)["status"] == "updated"


def test_new_model_only_adds_missing_embeddings(store, data_dir):
    rag1 = Map2Onto(store=store, encoders={"minilm": FakeEncoder()})
    rag1.load_ontology(data_dir / "clinic.ttl")
    rag2 = Map2Onto(store=store, models=["minilm", "biolord"],
                       encoders={"minilm": FakeEncoder(), "biolord": FakeEncoder()})
    r = rag2.load_ontology(data_dir / "clinic.ttl")
    assert r["status"] == "models_added" and r["models"] == ["biolord"]
    assert rag2.list_ontologies()[0]["models"] == ["biolord", "minilm"]


def test_changed_content_removes_stale_class_embeddings(rag, tmp_path, store):
    f = tmp_path / "mini.ttl"
    f.write_text("""@prefix : <http://x/#> . @prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
:A a owl:Class ; rdfs:label "Alpha" . :B a owl:Class ; rdfs:label "Beta" .""")
    rag.load_ontology(f)
    assert len(store.class_embeddings) == 2
    f.write_text("""@prefix : <http://x/#> . @prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
:A a owl:Class ; rdfs:label "Alpha" .""")
    assert rag.load_ontology(f)["status"] == "updated"
    assert [k[2] for k in store.class_embeddings] == ["http://x/#A"]


def test_failed_file_is_reported_not_raised(rag, tmp_path, data_dir):
    (tmp_path / "broken.ttl").write_text("not rdf {")
    (tmp_path / "clinic.ttl").write_text((data_dir / "clinic.ttl").read_text())
    results = {r["ontology_id"]: r for r in rag.load_ontologies(tmp_path)}
    assert results["broken"]["status"] == "failed" and "Could not parse" in results["broken"]["error"]
    assert results["clinic"]["status"] == "created"


def test_custom_ontology_id_summary_delete_reset(rag, data_dir):
    rag.load_ontology(data_dir / "clinic.ttl", ontology_id="my-clinic")
    assert rag.ontology_ids() == ["my-clinic"]
    assert len([c for c in rag.get_ontology_summary("my-clinic") if c["id"]]) == 5
    assert rag.delete_ontology("my-clinic") is True
    assert rag.delete_ontology("my-clinic") is False
    with pytest.raises(OntologyNotFoundError):
        rag.get_ontology_summary("my-clinic")
    rag.load_ontologies(data_dir)
    rag.reset()
    assert rag.ontology_ids() == []


def test_missing_file(rag, tmp_path):
    with pytest.raises(FileNotFoundError):
        rag.load_ontology(tmp_path / "nope.ttl")


# ------------------------------------------------------------- queries

def test_queries_need_loaded_ontologies(rag):
    with pytest.raises(NoOntologiesError):
        rag.similar_entities("Patient")


def test_similar_entities_all_ontologies(loaded):
    r = loaded.similar_entities("Patient, Invoice", top_class_per_entity=1, timing=True)
    by_onto = {o["ontology_id"]: o["mapping"] for o in r["ontologies"]}
    assert by_onto["clinic"]["Patient"][0]["class"]["iri"] == EX + "Patient"
    assert by_onto["billing"]["Invoice"][0]["class"]["iri"] == "http://example.org/billing#Invoice"
    assert len(r["timing"]) == 2


def test_similar_entities_synonym_and_individuals_and_context(loaded):
    r = loaded.similar_entities("Doctor, Diagnosis", "clinic", include_individuals=True,
                                context=True, score_threshold=0.5)
    mapping = r["ontologies"][0]["mapping"]
    assert mapping["Doctor"][0]["class"]["iri"] == EX + "Physician"     # via skos:altLabel
    assert "individuals" in mapping["Diagnosis"][0]
    assert {c["id"] for c in r["context"]} >= {EX + "Physician", EX + "Diagnosis"}


def test_similar_entities_unknown_ontology(loaded):
    with pytest.raises(OntologyNotFoundError) as e:
        loaded.similar_entities("Patient", ["clinic", "typo"])
    assert e.value.missing == ["typo"] and "clinic" in e.value.available


def test_similar_ontologies_both_modes(loaded):
    r = loaded.similar_ontologies("Patient, Visit, Physician", include_class_matches=True,
                                  class_score_threshold=0.7)
    assert r["results"][0]["ontologyId"] == "clinic"
    assert r["results"][0]["covered_classes_count"] == 3
    r = loaded.similar_ontologies("invoice payment customer", search_mode="ontology", top_k=1)
    assert [o["ontologyId"] for o in r["results"]] == ["billing"]
    r = loaded.similar_ontologies("Patient, Visit", blacklist=["clinic"], class_score_threshold=0.7)
    assert all(o["ontologyId"] != "clinic" for o in r["results"])


def test_similar_relations_plantuml(loaded):
    puml = """@startuml
class Patient {
  birthDate : date
  name : string
}
class Visit {
}
Patient -- Visit : has visit
@enduml"""
    r = loaded.similar_relations(puml, "clinic", top_property_per_relation=1)
    onto = r["ontologies"][0]
    assert onto["relations"][0]["matches"][0]["property"]["iri"] == EX + "hasVisit"
    assert onto["relations"][0]["matches"][0]["range"]["label"] == "Visit"
    props = {p["attribute_name"]: p["matches"][0] for p in onto["properties"]}
    assert props["birthDate"]["property"]["iri"] == EX + "birthDate"
    assert props["name"]["domain_iri"] == ""            # matched through the no-domain entry


def test_similar_relations_free_text(loaded):
    r = loaded.similar_relations("Visit attended by Physician", "clinic")
    assert r["ontologies"][0]["relations"][0]["matches"][0]["property"]["iri"] == EX + "attendedBy"


def test_relation_index_is_cached_and_invalidated(loaded, data_dir):
    loaded.similar_relations("has visit", "clinic")
    assert ("clinic", "minilm", "object") in loaded._relation_cache
    loaded.load_ontology(data_dir / "clinic.ttl", force=True)
    assert ("clinic", "minilm", "object") not in loaded._relation_cache


# ---------------------------------------------------------- annotation

DF = pd.DataFrame({
    "patient": ["p1", "p2"],
    "visit date": ["2026-01-01", "2026-02-01"],
    "diagnosis": ["Hypertension", "Type 2 diabetes mellitus"],
    "zzz_internal": [1, 2],
})


def test_annotate_columns_recommends_ontology(loaded):
    # Default top_n=2: every column votes (unmatched ones fall back to the
    # closest ontology summary), so both ontologies are used, clinic first.
    r = loaded.annotate_columns(DF, show_all=True)
    assert [o["ontology_id"] for o in r["ontologies"]][0] == "clinic"
    # Scores use Neo4j's scale, 0.5 * (1 + cosine): unrelated terms score ~0.5,
    # so a threshold above 0.5 is needed to leave a column unmatched.
    r = loaded.annotate_columns(DF, show_all=True, timing=True, top_n=1, score_threshold=0.6)
    assert r["model_key"] == "minilm"
    assert [o["ontology_id"] for o in r["ontologies"]] == ["clinic"]
    mapping = r["ontologies"][0]["mapping"]
    assert mapping["patient"][0]["class"]["iri"] == EX + "Patient"
    assert mapping["zzz_internal"] == []
    assert "timing" in r


def test_annotate_columns_from_csv_and_xlsx(loaded, tmp_path):
    csv = tmp_path / "t.csv"
    DF.to_csv(csv, index=False)
    xlsx = tmp_path / "t.xlsx"
    DF.to_excel(xlsx, index=False)
    a = loaded.annotate_columns(csv, ontology_ids="clinic")
    b = loaded.annotate_columns(xlsx, ontology_ids="clinic")
    c = loaded.annotate_columns(io.BytesIO(csv.read_bytes()), ontology_ids="clinic")
    assert a["ontologies"] == b["ontologies"] == c["ontologies"]


def test_annotate_rows_with_individuals(loaded):
    r = loaded.annotate_rows(DF, "diagnosis", ontology_ids=["clinic"], include_individuals=True,
                             top_class_per_entity=2, score_threshold=0.5, context=True)
    match = r["ontologies"][0]["mapping"]["Hypertension"][0]
    assert match["class"]["iri"] == EX + "Diagnosis"
    assert match["individuals"][0]["label"] == "Hypertension"
    assert set(r["context"]["entities"]) == {"Hypertension", "Type 2 diabetes mellitus"}


def test_annotate_rows_errors(loaded):
    with pytest.raises(ColumnNotFoundError) as e:
        loaded.annotate_rows(DF, "Diagnosis")
    assert "diagnosis" in e.value.available
    big = pd.DataFrame({"v": [f"value {i}" for i in range(201)]})
    with pytest.raises(LimitExceededError):
        loaded.annotate_rows(big, "v", ontology_ids="clinic")


def test_recommendation_is_reproducible_with_random_state(loaded):
    df = pd.DataFrame({"v": [f"Patient {i}" for i in range(80)]})
    a = loaded.annotate_rows(df, "v", random_state=1, top_n=1)
    b = loaded.annotate_rows(df, "v", random_state=1, top_n=1)
    assert a == b


# ------------------------------------------------------ argument checks

@pytest.mark.parametrize("kwargs", [
    {"top_class_per_entity": 0}, {"top_class_per_entity": 11},
    {"score_threshold": 0.05}, {"score_threshold": 1.5},
])
def test_out_of_range_arguments(loaded, kwargs):
    with pytest.raises(InvalidInputError):
        loaded.similar_entities("Patient", **kwargs)


def test_unknown_model(loaded):
    with pytest.raises(UnknownModelError):
        loaded.similar_entities("Patient", model_key="biolord")
    with pytest.raises(UnknownModelError):
        Map2Onto(store=FakeStore(), models=["nope"])


def test_entity_limit(store):
    rag = Map2Onto(store=store, encoders={"minilm": FakeEncoder()}, max_entities=2)
    rag.load_ontology(__import__("pathlib").Path(__file__).parent.parent / "examples/data/clinic.ttl")
    with pytest.raises(LimitExceededError):
        rag.similar_entities("a, b, c")


def test_neo4j_password_required(monkeypatch):
    monkeypatch.delenv("NEO4J_PASSWORD", raising=False)
    monkeypatch.delenv("MAP2ONTO_PATH", raising=False)
    monkeypatch.setenv("NEO4J_URI", "bolt://localhost:7687")   # selects Neo4j, but no password
    with pytest.raises(InvalidInputError):
        Map2Onto()


def test_context_manager_closes_store(store):
    with Map2Onto(store=store, encoders={"minilm": FakeEncoder()}):
        pass
    assert store.closed


# ------------------------------------------------- environment failures

class BrokenEncoder:
    def encode(self, *a, **k):
        raise OSError("[WinError 1114] Error loading c10.dll")


def test_model_failure_leaves_database_untouched_and_stops_batch(store, data_dir):
    rag = Map2Onto(store=store, encoders={"minilm": BrokenEncoder()})
    with pytest.raises(OSError):
        rag.load_ontologies(data_dir)
    assert store.ontologies == {}           # nothing half-written
    assert rag.ontology_ids() == []


def test_missing_dependency_raises_model_load_error(store, monkeypatch, data_dir):
    import builtins
    from map2onto import ModelLoadError

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise OSError("[WinError 1114] c10.dll")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    rag = Map2Onto(store=store)          # no encoder given: the real one is imported
    with pytest.raises(ModelLoadError) as e:
        rag.load_ontology(data_dir / "clinic.ttl")
    assert "import torch" in str(e.value)
    assert store.ontologies == {}


def test_recovery_after_failed_load(store, data_dir):
    Map2Onto(store=store, encoders={"minilm": BrokenEncoder()})
    rag = Map2Onto(store=store, encoders={"minilm": FakeEncoder()})
    assert rag.load_ontology(data_dir / "clinic.ttl")["status"] == "created"


# ------------------------------------- thresholds apply to the final score

DILUTED = """@prefix : <http://x/#> . @prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
:Course a owl:Class ; rdfs:label "Course" ; rdfs:comment "A unit of teaching" .
:A a :Course ; rdfs:label "Linear Algebra" .
:B a :Course ; rdfs:label "Databases" .
:C a :Course ; rdfs:label "Classical Mechanics" .
:Room a owl:Class ; rdfs:label "Room" ."""


@pytest.fixture
def diluted(rag, tmp_path):
    f = tmp_path / "uni.ttl"
    f.write_text(DILUTED)
    rag.load_ontology(f)
    return rag


def _raw_score(rag, text):
    emb = rag._encode("minilm", text).tolist()
    return rag.store.find_similar_classes("minilm", emb, ["uni"], 1, 0.0)[0]["score"]


def test_exact_label_reaches_threshold_through_boost(diluted):
    raw = _raw_score(diluted, "Course")
    threshold = round(raw + 0.05, 3)            # raw score alone is below the threshold...
    assert raw < threshold <= 1.0
    r = diluted.similar_entities("Course", "uni", score_threshold=threshold)
    match = r["ontologies"][0]["mapping"]["Course"]
    assert match and match[0]["class"]["label"] == ["Course"]   # ...but the boosted score reaches it
    assert match[0]["score"] >= threshold

    r = diluted.annotate_columns(pd.DataFrame({"course": [1]}), ontology_ids="uni", score_threshold=threshold)
    assert r["ontologies"][0]["mapping"]["course"][0]["class"]["label"] == ["Course"]

    r = diluted.similar_ontologies("Course", class_score_threshold=threshold)
    assert r["results"] and r["results"][0]["covered_classes_count"] == 1


@pytest.mark.parametrize("threshold", [0.55, 0.6, 0.7, 0.8, 0.9])
def test_no_returned_score_is_below_threshold(loaded, threshold):
    r = loaded.similar_entities("Patient, Doctor, Invoice, Visit date, Payment", top_class_per_entity=5,
                                score_threshold=threshold)
    scores = [m["score"] for o in r["ontologies"] for ms in o["mapping"].values() for m in ms]
    assert all(s >= threshold for s in scores)
    r = loaded.annotate_columns(DF, ontology_ids="clinic,billing", top_class_per_entity=5,
                                score_threshold=threshold)
    scores = [m["score"] for o in r["ontologies"] for ms in o["mapping"].values() for m in ms]
    assert all(s >= threshold for s in scores)
