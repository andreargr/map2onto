"""
End-to-end check with the real embedding model.

Loads the two example ontologies, runs every query once, prints a short
report and deletes what it loaded.

    python examples/smoke_test.py            # local backend in a temporary folder
    python examples/smoke_test.py --neo4j    # your Neo4j (NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD)

With Neo4j it only touches the ontologies it creates (smoke-clinic, smoke-billing).
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

from map2onto import Map2Onto

DATA = Path(__file__).resolve().parent / "data"
IDS = {"smoke-clinic": DATA / "clinic.ttl", "smoke-billing": DATA / "billing.ttl"}
EX = "http://example.org/clinic#"

PLANTUML = """@startuml
class Patient {
  birthDate : date
}
class Visit {
}
Patient -- Visit : has visit
@enduml"""

failures = []


def check(name: str, condition: bool, detail: object = "") -> None:
    print(("  OK    " if condition else "  FAIL  ") + name + ("" if condition else f"  -> {detail}"))
    if not condition:
        failures.append(name)


def main() -> int:
    t0 = time.time()
    if "--neo4j" in sys.argv:
        rag_factory = Map2Onto.neo4j
    else:
        tmp = tempfile.mkdtemp(prefix="map2onto-smoke-")
        rag_factory = lambda: Map2Onto.local(tmp)  # noqa: E731
    with rag_factory() as rag:
        print(f"Backend: {rag.backend}")
        print("Loading example ontologies (first run downloads the model)...")
        for oid, path in IDS.items():
            r = rag.load_ontology(path, ontology_id=oid, force=True)
            check(f"load {oid}", r["status"] in ("created", "updated"), r)
        try:
            listed = {o["ontologyId"]: o for o in rag.list_ontologies()}
            check("list_ontologies", all(i in listed for i in IDS), list(listed))
            check("class count", listed["smoke-clinic"]["classCount"] == 5, listed["smoke-clinic"])

            ids = list(IDS)
            r = rag.similar_entities("Patient, Doctor, Invoice", ids)
            m = {o["ontology_id"]: o["mapping"] for o in r["ontologies"]}
            check("entities: Patient", m["smoke-clinic"]["Patient"][0]["class"]["iri"] == EX + "Patient", m)
            check("entities: Doctor -> Physician (synonym)",
                  m["smoke-clinic"]["Doctor"][0]["class"]["iri"] == EX + "Physician", m["smoke-clinic"]["Doctor"])
            check("entities: Invoice",
                  m["smoke-billing"]["Invoice"][0]["class"]["iri"] == "http://example.org/billing#Invoice",
                  m["smoke-billing"])

            r = rag.similar_ontologies(PLANTUML, include_class_matches=True, class_score_threshold=0.7)
            check("similar_ontologies per_class", r["results"] and r["results"][0]["ontologyId"] == "smoke-clinic", r)
            r = rag.similar_ontologies("Invoice, Payment, Customer", search_mode="ontology", top_k=2)
            check("similar_ontologies ontology mode (vector index)",
                  r["results"] and r["results"][0]["ontologyId"] == "smoke-billing", r)

            r = rag.similar_relations(PLANTUML, "smoke-clinic")
            onto = r["ontologies"][0]
            check("relations: has visit", onto["relations"]
                  and onto["relations"][0]["matches"][0]["property"]["iri"] == EX + "hasVisit", onto["relations"])
            check("attributes: birthDate", onto["properties"]
                  and onto["properties"][0]["matches"][0]["property"]["iri"] == EX + "birthDate", onto["properties"])

            df = pd.DataFrame({"patient": ["p1"], "diagnosis": ["Hypertension"]})
            r = rag.annotate_columns(df, ontology_ids=ids)
            check("annotate_columns", "patient" in r["ontologies"][0]["mapping"], r)
            r = rag.annotate_rows(df, "diagnosis", ontology_ids="smoke-clinic", include_individuals=True)
            match = r["ontologies"][0]["mapping"].get("Hypertension", [{}])[0]
            check("annotate_rows + individuals",
                  match.get("individuals") and match["individuals"][0]["label"] == "Hypertension", r)
        finally:
            for oid in IDS:
                rag.delete_ontology(oid)
            check("cleanup", not any(o in rag.ontology_ids() for o in IDS))

    print(f"\n{'All checks passed' if not failures else f'{len(failures)} check(s) failed'} "
          f"in {time.time() - t0:.0f}s.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
