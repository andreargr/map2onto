# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrea Riquelme
"""
Command-line interface.

    map2onto load my_ontologies/          # parse, embed and store
    map2onto list                         # what is loaded
    map2onto entities "Patient, Visit"    # quick search
    map2onto delete my_onto               # remove one
    map2onto reset --yes                  # remove everything

Storage: --path (or $MAP2ONTO_PATH) uses a local index folder; --uri/--user/
--password/--database (or NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD) use Neo4j.
With neither, a local index in ./map2onto_index is used.
"""

from __future__ import annotations

import argparse
import getpass
import json
import logging
import os
import sys
from typing import List, Optional

from . import __version__
from .config import AVAILABLE_MODELS, ParserConfig
from .exceptions import Map2OntoError


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="map2onto", description="Load ontologies into Neo4j and search them.")
    p.add_argument("--version", action="version", version=f"map2onto {__version__}")
    p.add_argument("--path", help="Local index folder (default: $MAP2ONTO_PATH or ./map2onto_index)")
    p.add_argument("--uri", help="Neo4j Bolt URI (default: $NEO4J_URI or bolt://localhost:7687)")
    p.add_argument("--user", help="Neo4j user (default: $NEO4J_USER or neo4j)")
    p.add_argument("--password", help="Neo4j password (default: $NEO4J_PASSWORD, else prompted)")
    p.add_argument("--database", help="Neo4j database (default: server default)")
    p.add_argument("--model", action="append", choices=sorted(AVAILABLE_MODELS), dest="models",
                   help="Embedding model to enable; repeat for several (default: minilm)")
    p.add_argument("-v", "--verbose", action="store_true", help="Show progress logs")
    sub = p.add_subparsers(dest="command", required=True)

    load = sub.add_parser("load", help="Load ontology files or directories")
    load.add_argument("paths", nargs="+", help="Files or directories")
    load.add_argument("-r", "--recursive", action="store_true", help="Search sub-directories")
    load.add_argument("--force", action="store_true", help="Recompute even if unchanged")
    load.add_argument("--no-content", action="store_true", help="Do not store the raw file text")
    load.add_argument("--config", help="JSON file with labels/synonyms/descriptions predicates")

    sub.add_parser("list", help="List loaded ontologies")

    ent = sub.add_parser("entities", help="Map entities (free text or PlantUML) to classes")
    ent.add_argument("text", help="Text, or @file to read it from a file")
    ent.add_argument("--ontologies", help="Comma-separated ontology IDs (default: all)")
    ent.add_argument("--top", type=int, default=3, help="Candidates per entity (default: 3)")
    ent.add_argument("--threshold", type=float, default=0.5, help="Minimum score (default: 0.5)")
    ent.add_argument("--json", action="store_true", help="Print the raw JSON result")

    dele = sub.add_parser("delete", help="Delete ontologies by ID")
    dele.add_argument("ids", nargs="+")

    reset = sub.add_parser("reset", help="Delete ALL loaded ontologies")
    reset.add_argument("--yes", action="store_true", help="Confirm without prompting")
    return p


def _connect(args: argparse.Namespace, parser_config: Optional[ParserConfig] = None):
    from .rag import Map2Onto, choose_backend

    common = dict(models=args.models or ("minilm",), parser_config=parser_config)
    backend, path = choose_backend(args.path, args.uri, args.user, args.password, args.database)
    if backend == "local":
        if args.verbose:
            print(f"Using local index: {path}", file=sys.stderr)
        return Map2Onto.local(path, **common)

    password = args.password if args.password is not None else os.environ.get("NEO4J_PASSWORD")
    if password is None:
        if not sys.stdin.isatty():
            raise Map2OntoError("No Neo4j password: use --password or set NEO4J_PASSWORD.")
        password = getpass.getpass("Neo4j password: ")
    return Map2Onto.neo4j(args.uri, args.user, password, database=args.database, **common)


def _read_text(value: str) -> str:
    if value.startswith("@"):
        with open(value[1:], encoding="utf-8") as fh:
            return fh.read()
    return value


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s")
    try:
        if args.command == "load":
            cfg = ParserConfig.from_file(args.config) if args.config else None
            with _connect(args, cfg) as rag:
                results = rag.load_ontologies(args.paths, recursive=args.recursive,
                                              store_content=not args.no_content, force=args.force)
            if not results:
                print("No ontology files found.")
            for r in results:
                if r["status"] == "failed":
                    print(f"FAILED     {r['ontology_id']:30} {r['error']}")
                else:
                    print(f"{r['status'].upper():10} {r['ontology_id']:30} "
                          f"{r['class_count']} classes, {r['object_property_count']} object / "
                          f"{r['data_property_count']} data properties")
            return 1 if any(r["status"] == "failed" for r in results) else 0

        if args.command == "list":
            with _connect(args) as rag:
                onts = rag.list_ontologies()
            if not onts:
                print("No ontologies loaded.")
            for o in onts:
                print(f"{o['ontologyId']:30} {o['classCount']:>7} classes   "
                      f"models: {', '.join(o['models']) or '-'}   ({o['filename']})")
            return 0

        if args.command == "entities":
            with _connect(args) as rag:
                result = rag.similar_entities(_read_text(args.text), args.ontologies,
                                              top_class_per_entity=args.top, score_threshold=args.threshold)
            if args.json:
                print(json.dumps(result, indent=2, ensure_ascii=False))
                return 0
            for onto in result["ontologies"]:
                print(f"== {onto['ontology_id']}")
                for entity, matches in onto["mapping"].items():
                    if not matches:
                        print(f"  {entity}: (no match)")
                    for m in matches:
                        label = ", ".join(m["class"]["label"]) or m["class"]["iri"]
                        print(f"  {entity} -> {label}  [{m['score']:.3f}]  {m['class']['iri']}")
            return 0

        if args.command == "delete":
            with _connect(args) as rag:
                status = 0
                for oid in args.ids:
                    if rag.delete_ontology(oid):
                        print(f"Deleted {oid}")
                    else:
                        print(f"Not found: {oid}")
                        status = 1
            return status

        if args.command == "reset":
            if not args.yes:
                answer = input("Delete ALL loaded ontologies and embeddings? [y/N] ")
                if answer.strip().lower() not in ("y", "yes"):
                    print("Cancelled.")
                    return 1
            with _connect(args) as rag:
                rag.reset()
            print("All ontologies deleted.")
            return 0
    except (Map2OntoError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
