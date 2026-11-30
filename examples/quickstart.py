"""Minimal example: load your ontologies and query them."""

from map2onto import Map2Onto

# Local index folder: no server needed. For Neo4j use
# Map2Onto.neo4j("bolt://localhost:7687", "neo4j", "password") instead.
with Map2Onto.local("my_index") as rag:
    # 1. Load every .ttl/.owl/.rdf file in a folder (unchanged files are skipped).
    for r in rag.load_ontologies("examples/data"):
        print(r["status"], r["ontology_id"], r.get("class_count"))

    # 2. Which of my ontologies fit these terms?
    print(rag.similar_ontologies("Patient, Visit, Physician")["results"])

    # 3. Map each term to its closest classes.
    result = rag.similar_entities("Patient, Doctor", top_class_per_entity=2, score_threshold=0.8)
    for onto in result["ontologies"]:
        for term, matches in onto["mapping"].items():
            for m in matches:
                print(f"[{onto['ontology_id']}] {term} -> {m['class']['iri']} ({m['score']:.3f})")
