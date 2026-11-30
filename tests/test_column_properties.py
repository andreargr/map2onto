"""annotate_columns(include_properties=True): matching columns to data properties."""

import pandas as pd
import pytest

from fakes import FakeEncoder, FakeStore
from map2onto import Map2Onto
from map2onto.rag import infer_column_type, range_is_compatible

C = "http://example.org/clinic#"
B = "http://example.org/billing#"

TABLE = pd.DataFrame({
    "patient": ["p1", "p2"],
    "birth date": ["2003-04-12", "1990-01-30"],   # temporal -> birthDate (xsd:date)
    "visitDate": ["2026-01-01 10:00", "2026-02-01 12:30"],   # camelCase header
    "amount": [10.5, 20],                           # number -> amount (xsd:decimal)
    "name": ["Ana", "Luis"],                        # string -> name (no domain)
    "zzz_internal": [1, 2],
})


def props(result, onto="clinic"):
    o = next(o for o in result["ontologies"] if o["ontology_id"] == onto)
    return o["property_mapping"]


# ------------------------------------------------------------- inference

@pytest.mark.parametrize("values,expected", [
    ([1, 2, 3], "number"), (["6", "4.5"], "number"), ([1.5, None], "number"),
    (["2003-04-12", "2002-11-02"], "temporal"), (pd.to_datetime(["2024-01-01"]), "temporal"),
    (["12/03/2024", "2024-03-12 10:00"], "temporal"),
    (["Ana", "Luis"], "string"), (["v1", "v2"], "string"), (["March", "April"], "string"),
    (["1.5", "x"], "string"), ([True, False], "boolean"),
    ([None, None], ""), (["", "  "], ""),
])
def test_infer_column_type(values, expected):
    assert infer_column_type(values) == expected


@pytest.mark.parametrize("range_label,col_type,ok", [
    ("http://www.w3.org/2001/XMLSchema#date", "temporal", True),
    ("http://www.w3.org/2001/XMLSchema#dateTime", "temporal", True),
    ("http://www.w3.org/2001/XMLSchema#date", "string", False),
    ("http://www.w3.org/2001/XMLSchema#integer", "number", True),
    ("http://www.w3.org/2001/XMLSchema#decimal", "string", False),
    ("http://www.w3.org/1999/02/22-rdf-syntax-ns#langString", "string", True),
    ("http://www.w3.org/2000/01/rdf-schema#Literal", "number", True),   # generic: anything goes
    ("", "number", True),                                              # no range declared
    ("http://www.w3.org/2001/XMLSchema#date", "", True),               # unknown column type
])
def test_range_compatibility(range_label, col_type, ok):
    assert range_is_compatible(range_label, col_type) is ok


# -------------------------------------------------------------- matching

def test_default_is_unchanged(loaded):
    r = loaded.annotate_columns(TABLE, ontology_ids="clinic")
    assert "property_mapping" not in r["ontologies"][0] and "column_types" not in r


def test_columns_matched_to_data_properties(loaded):
    r = loaded.annotate_columns(TABLE, ontology_ids="clinic,billing", include_properties=True,
                                score_threshold=0.8, show_all=True, timing=True)
    assert r["column_types"] == {"patient": "string", "birth date": "temporal", "visitDate": "temporal",
                                 "amount": "number", "name": "string", "zzz_internal": "number"}
    clinic, billing = props(r, "clinic"), props(r, "billing")
    assert clinic["birth date"][0]["property"]["iri"] == C + "birthDate"
    assert clinic["visitDate"][0]["property"]["iri"] == C + "visitDate"
    assert clinic["name"][0]["property"]["iri"] == C + "name"
    assert clinic["name"][0]["domains"] == []                       # property without domain
    assert "domain_iri" not in clinic["name"][0]
    assert billing["amount"][0]["property"]["iri"] == B + "amount"
    assert clinic["zzz_internal"] == [] and billing["zzz_internal"] == []   # show_all keeps them
    assert "property_search_seconds" in r["timing"][0]
    # class mapping still there and unchanged
    assert r["ontologies"][0]["mapping"]["patient"][0]["class"]["iri"] == C + "Patient"


def test_type_filter_drops_incompatible_properties(loaded):
    df = pd.DataFrame({"birth date": ["unknown", "n/a"], "amount": ["low", "high"]})
    r = loaded.annotate_columns(df, ontology_ids="clinic,billing", include_properties=True, show_all=True)
    assert r["column_types"] == {"birth date": "string", "amount": "string"}
    clinic_iris = [m["property"]["iri"] for m in props(r, "clinic")["birth date"]]
    billing_iris = [m["property"]["iri"] for m in props(r, "billing")["amount"]]
    assert C + "birthDate" not in clinic_iris            # xsd:date does not accept text
    assert B + "amount" not in billing_iris               # xsd:decimal does not accept text
    # with the same values as dates/numbers, they are found
    ok = loaded.annotate_columns(pd.DataFrame({"birth date": ["2001-01-01"], "amount": [3]}),
                                 ontology_ids="clinic,billing", include_properties=True)
    assert props(ok, "clinic")["birth date"][0]["property"]["iri"] == C + "birthDate"
    assert props(ok, "billing")["amount"][0]["property"]["iri"] == B + "amount"


def test_scores_on_class_scale_and_threshold(loaded):
    for threshold in (0.55, 0.7, 0.8, 0.95):
        r = loaded.annotate_columns(TABLE, ontology_ids="clinic,billing", include_properties=True,
                                    top_class_per_entity=5, score_threshold=threshold)
        scores = [m["score"] for o in r["ontologies"] for ms in o["property_mapping"].values() for m in ms]
        assert all(threshold <= s <= 1.0 for s in scores)
    r = loaded.annotate_columns(TABLE, ontology_ids="clinic", include_properties=True)
    assert props(r)["birth date"][0]["score"] == 1.0     # exact label: boosted to the top of the scale


def test_without_show_all_unmatched_columns_are_left_out(loaded):
    r = loaded.annotate_columns(TABLE, ontology_ids="clinic", include_properties=True, score_threshold=0.8)
    assert "zzz_internal" not in props(r) and "birth date" in props(r)


def test_ontology_without_data_properties(rag, tmp_path):
    f = tmp_path / "noprops.ttl"
    f.write_text("@prefix : <http://x/#> . @prefix owl: <http://www.w3.org/2002/07/owl#> . "
                 "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> . :A a owl:Class ; rdfs:label \"Alpha\" .")
    rag.load_ontology(f)
    r = rag.annotate_columns(TABLE, ontology_ids="noprops", include_properties=True, show_all=True)
    assert all(v == [] for v in props(r, "noprops").values())


def test_same_results_with_local_backend(tmp_path, data_dir):
    neo = Map2Onto(store=FakeStore(), encoders={"minilm": FakeEncoder()})
    loc = Map2Onto.local(tmp_path / "idx", encoders={"minilm": FakeEncoder()})
    for r in (neo, loc):
        r.load_ontologies(data_dir)
    kw = dict(include_properties=True, top_n=0, show_all=True, top_class_per_entity=3, score_threshold=0.6)
    assert neo.annotate_columns(TABLE, **kw) == loc.annotate_columns(TABLE, **kw)


def test_column_named_like_a_class_does_not_match_its_properties(loaded):
    """'patient' is a class name: it must not match birthDate just because its domain is Patient."""
    r = loaded.annotate_columns(pd.DataFrame({"patient": ["2001-01-01"]}), ontology_ids="clinic",
                                include_properties=True, top_class_per_entity=10, score_threshold=0.55)
    for m in props(r).get("patient", []):
        assert m["matched_text"].lower() != "patient"
        assert m["score"] < 0.9


def test_property_with_several_domains_appears_once(loaded):
    """birthDate has domain owl:unionOf(Patient, Physician): one match listing both classes."""
    r = loaded.annotate_columns(pd.DataFrame({"birth date": ["2001-01-01"]}), ontology_ids="clinic",
                                include_properties=True, top_class_per_entity=5, score_threshold=0.55)
    matches = props(r)["birth date"]
    iris = [m["property"]["iri"] for m in matches]
    assert len(iris) == len(set(iris))                                  # no duplicates
    birth = matches[0]
    assert birth["property"]["iri"] == C + "birthDate"
    assert sorted(d["label"] for d in birth["domains"]) == ["Patient", "Physician"]
    assert {d["iri"] for d in birth["domains"]} == {C + "Patient", C + "Physician"}


def test_merge_property_domains_unit():
    from map2onto.rag import _merge_property_domains
    p = {"iri": "x#p", "label": "p", "definition": ""}
    q = {"iri": "x#q", "label": "q", "definition": ""}
    cands = [
        {"domain_label": "B", "domain_iri": "x#B", "property": p, "range_label": "", "score": 0.9,
         "matched_field": "token", "matched_text": "p"},
        {"domain_label": "", "domain_iri": "", "property": q, "range_label": "", "score": 0.95,
         "matched_field": "token", "matched_text": "q"},
        {"domain_label": "A", "domain_iri": "x#A", "property": p, "range_label": "", "score": 0.92,
         "matched_field": "composite", "matched_text": "A p"},
    ]
    out = _merge_property_domains(cands)
    assert [m["property"]["iri"] for m in out] == ["x#q", "x#p"]
    assert out[0]["domains"] == []
    assert out[1]["score"] == 0.92 and out[1]["matched_text"] == "A p"      # best occurrence kept
    assert out[1]["domains"] == [{"iri": "x#A", "label": "A"}, {"iri": "x#B", "label": "B"}]
