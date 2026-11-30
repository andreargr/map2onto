from pathlib import Path

import pytest

from fakes import FakeEncoder, FakeStore
from map2onto import Map2Onto

DATA = Path(__file__).resolve().parent.parent / "examples" / "data"


@pytest.fixture
def data_dir() -> Path:
    return DATA


@pytest.fixture
def store() -> FakeStore:
    return FakeStore()


@pytest.fixture
def rag(store) -> Map2Onto:
    return Map2Onto(store=store, encoders={"minilm": FakeEncoder()})


@pytest.fixture
def loaded(rag, data_dir) -> Map2Onto:
    rag.load_ontologies(data_dir)
    return rag
