"""Unit tests for RDF extraction and text parsing (no database, no encoder)."""

import pytest

from map2onto import OntologyParseError, ParserConfig
from map2onto.extraction import NO_DOMAIN_ID, extract_ontology
from map2onto.text import (
    analyze_input_text,
    camel_to_words,
    iri_suffix,
    norm_dtype,
    parse_free_text_entities,
    parse_id_list,
    parse_plantuml_class_attributes,
    parse_plantuml_entities,
    parse_plantuml_relations,
    query_text_for_relation,
)
from map2onto import InvalidInputError

EX = "http://example.org/clinic#"


@pytest.fixture
def clinic(data_dir):
    return extract_ontology(data_dir / "clinic.ttl", ParserConfig())


def by_id(extracted):
    return {c.id: c for c in extracted.classes}


def test_classes_labels_synonyms_descriptions(clinic):
    classes = by_id(clinic)
    assert len(classes) == 5
    patient = classes[EX + "Patient"]
    assert patient.label == ["Patient"]
    assert patient.synonyms == ["Client"]
    assert patient.comment == "A person who receives medical care"   # skos:definition wins over rdfs:comment


def test_individuals_attached_to_class(clinic):
    diag = by_id(clinic)[EX + "Diagnosis"]
    assert sorted(i["label"] for i in diag.individuals) == ["Hypertension", "Type 2 diabetes mellitus"]


def test_object_and_data_properties_by_domain(clinic):
    classes = by_id(clinic)
    assert [p["label"] for p in classes[EX + "Visit"].object_properties] in (
        [["attended by"], ["has diagnosis"]], [["has diagnosis"], ["attended by"]])
    # union domain is resolved to both named members
    assert any(p["iri"] == EX + "birthDate" for p in classes[EX + "Patient"].data_properties)
    assert any(p["iri"] == EX + "birthDate" for p in classes[EX + "Physician"].data_properties)


def test_property_without_domain_goes_to_synthetic_entry(clinic):
    assert clinic.no_domain_entry is not None
    assert clinic.no_domain_entry.id == NO_DOMAIN_ID
    assert [p["iri"] for p in clinic.no_domain_entry.data_properties] == [EX + "name"]
    ids = [r["id"] for r in clinic.summary_records()]
    assert ids[-1] == ""                       # synthetic entry stored in the summary
    assert len(clinic.classes) == 5            # ...but not counted as a class


def test_class_without_label_falls_back_to_iri_name(clinic):
    mrn = by_id(clinic)[EX + "MedicalRecordNumber"]
    assert mrn.to_text_chunks() == ["medical record number"]


def test_summary_hash_is_deterministic(data_dir):
    a = extract_ontology(data_dir / "clinic.ttl", ParserConfig()).summary_hash()
    b = extract_ontology(data_dir / "clinic.ttl", ParserConfig()).summary_hash()
    assert a == b


def test_parse_error(tmp_path):
    bad = tmp_path / "bad.ttl"
    bad.write_text("this is { not rdf")
    with pytest.raises(OntologyParseError):
        extract_ontology(bad, ParserConfig())


def test_parser_config_from_dict_keeps_defaults():
    cfg = ParserConfig.from_dict({"labels": ["http://x/label"]})
    assert cfg.labels == ["http://x/label"]
    assert cfg.synonyms == ParserConfig().synonyms


# ---------------------------------------------------------------- text

PLANTUML = """@startuml
class Patient {
  name : string
  birthDate : date
}
class Visit {
  visitDate : dateTime
}
Patient -- Visit : has visit
@enduml"""


def test_plantuml_parsing():
    assert list(parse_plantuml_entities(PLANTUML)) == ["Patient", "Visit"]
    rels = parse_plantuml_relations(PLANTUML)
    assert [(r["src"], r["dst"], r["label"]) for r in rels] == [("Patient", "Visit", "has visit")]
    attrs = parse_plantuml_class_attributes(PLANTUML)
    assert [a["name"] for a in attrs["Patient"]] == ["name", "birthDate"]
    assert query_text_for_relation(rels[0]) == "patient has visit visit"


def test_analyze_input_and_free_text():
    _, info = analyze_input_text(PLANTUML)
    assert info["is_plantuml"] and info["entities_count"] == 2 and info["relations_count"] == 1
    _, info = analyze_input_text("Patient, Visit")
    assert not info["is_plantuml"]
    assert list(parse_free_text_entities("Patient, Visit;\nDiagnosis")) == ["Patient", "Visit", "Diagnosis"]
    with pytest.raises(InvalidInputError):
        analyze_input_text("   ")


def test_helpers():
    assert camel_to_words("birthDate_value") == "birth date value"
    assert iri_suffix("http://x.org/a#hasVisit") == "has visit"
    assert norm_dtype("xsd:dateTime") == "temporal" and norm_dtype("xsd:decimal") == "number"
    assert parse_id_list(" a, b ,a,") == ["a", "b"]
    assert parse_id_list(["a", " ", "b"]) == ["a", "b"]
