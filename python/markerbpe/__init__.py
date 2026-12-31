"""markerbpe: markers, then BPE.

A byte-level tokenizer in three steps. Text becomes units with markers: a
marker before each word, which also stands for the space between words, and
markers for capitals in front of the lowercase word. Hugging Face's BPE
trainer learns entries inside units, and a MinGram-style clean-up keeps the
most used ones. Each unit is then cut into the fewest entries.

    >>> import markerbpe
    >>> tok = markerbpe.train(["Hello, World! Hello again."] * 100, vocab_size=2000)
    >>> tok.decode(tok.encode("Hello, World!"))
    'Hello, World!'
"""

from importlib.metadata import PackageNotFoundError, version

from ._tokenizer import DEFAULT_RULES, RULES, Tokenizer, load
from ._train import train

try:
    __version__ = version("markerbpe")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    __version__ = "0.0.0"

__all__ = ["DEFAULT_RULES", "RULES", "Tokenizer", "load", "train"]
