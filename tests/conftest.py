import pytest

import markerbpe
from textgen import corpus


@pytest.fixture(scope="session")
def tok():
    """A small tokenizer, trained once for the whole test run."""
    pytest.importorskip("tokenizers")
    return markerbpe.train(corpus(3000, seed=1), vocab_size=1500, metadata={"name": "test"})
