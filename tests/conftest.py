import os

os.environ["LLM_OFFLINE"] = "1"  # tests never call a live LLM, even when a local .env holds a key

import random

import pytest

from promptshield import synthetic_pii
from promptshield.classifier import get_default_classifier
from promptshield.engine import Shield


@pytest.fixture(scope="session")
def classifier():
    return get_default_classifier()


@pytest.fixture(scope="session")
def guard(classifier):
    return Shield(classifier=classifier)


@pytest.fixture()
def rng():
    return random.Random(42)


@pytest.fixture()
def fake(rng):
    """Runtime-generated, checksum-valid fake identifiers (never stored in the repo)."""
    return {k: g(rng) for k, g in synthetic_pii.GENERATORS.items()}
