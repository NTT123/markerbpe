"""Training: units with markers, Hugging Face's BPE trainer, then a MinGram-style clean-up."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import islice, product

from . import _core
from ._tokenizer import BYTE_LETTERS, DEFAULT_RULES, RULES, Tokenizer

#: Every string of 1 to 3 digits; the digit-table rule keeps them all.
DIGIT_TABLE = tuple("".join(p) for k in (1, 2, 3) for p in product("0123456789", repeat=k))
# Texts handed to the marker step at a time.
BATCH = 1024


def default_trained(vocab_size: int) -> int:
    """BPE's size before the clean-up: 15% above the final size, rounded up."""
    return -(-vocab_size * 115 // 100)


def train(
    texts: Iterable[str],
    vocab_size: int = 16384,
    *,
    rules: Sequence[str] = DEFAULT_RULES,
    trained: int | None = None,
    metadata: Mapping[str, object] | None = None,
) -> Tokenizer:
    """Learn a tokenizer from texts (an iterable of documents, read once).

    1. Each text becomes units with markers (rules choose how; see RULES).
    2. Hugging Face's BPE trainer learns `trained` entries inside units
       (default: 15% more than vocab_size).
    3. A MinGram-style clean-up cuts the entries to vocab_size by use, in
       two rounds, always keeping the 256 bytes and, with digit-table, every
       string of 1 to 3 digits.

    Needs tokenizers 0.22 or 0.23 (the train extra): pip install 'tokenizers>=0.22,<0.24'.
    Threads: RAYON_NUM_THREADS limits both this package and the trainer.
    """
    try:
        from tokenizers import Tokenizer as BpeTokenizer
        from tokenizers import models, pre_tokenizers, trainers
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError(
            "training needs tokenizers 0.22 or 0.23 (1.0 has no BPE trainer): "
            "pip install 'tokenizers>=0.22,<0.24'"
        ) from err
    rules = tuple(rules)
    unknown = [rule for rule in rules if rule not in RULES]
    if unknown:
        raise ValueError(f"unknown rules {unknown}; known: {', '.join(RULES)}")
    trained = default_trained(vocab_size) if trained is None else trained
    if trained < vocab_size:
        raise ValueError("trained must be at least vocab_size")
    forced = DIGIT_TABLE if "digit-table" in rules else ()
    kept = len(set(BYTE_LETTERS) | set(forced))
    if vocab_size <= kept:
        raise ValueError(f"vocab_size must be above {kept}, the entries always kept")

    counts = _core.Counts(list(rules))

    def lines() -> Iterator[str]:
        found = iter(texts)
        while batch := list(islice(found, BATCH)):
            yield from counts.add(batch)

    bpe = BpeTokenizer(models.BPE())
    bpe.pre_tokenizer = pre_tokenizers.Split(" ", behavior="removed")
    trainer = trainers.BpeTrainer(
        vocab_size=trained,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[],
        show_progress=False,
    )
    bpe.train_from_iterator(lines(), trainer)
    pieces = prune(bpe.get_vocab(), counts, vocab_size, forced)
    about = {**(metadata or {}), "trained_entries": trained}
    return Tokenizer(pieces, rules, about)


def prune(
    vocab: Mapping[str, int],
    counts: _core.Counts,
    size: int,
    forced: Sequence[str] = (),
) -> list[tuple[str, float]]:
    """A MinGram-style clean-up (Land, 2026): keep the most used entries,
    cutting halfway first and then to size (MinGram counts twice and cuts once).

    Each cut splits every counted unit into the fewest tokens and counts each
    entry's use. The bytes and the forced entries always stay. Each entry's
    new score, -1 + 1e-6 log(share of use), breaks ties between equally short
    cuts toward the more used entries.
    """
    scored = [(p, -1.0) for p in sorted(vocab, key=vocab.__getitem__)]
    scored += [(p, -1.0) for p in dict.fromkeys(forced) if p not in vocab]
    base = set(BYTE_LETTERS) | set(forced)
    for target in ((len(scored) + size) // 2, size):
        use = counts.usage(scored)
        keep = {i for i, (p, _) in enumerate(scored) if p in base}
        rest = [i for i, (p, _) in enumerate(scored) if p not in base]
        keep.update(sorted(rest, key=lambda i: -use[i])[: target - len(keep)])
        total = sum(use)
        scored = [
            (p, -1.0 + 1e-6 * math.log(max(use[i] / total, 1e-30)))
            for i, (p, _) in enumerate(scored)
            if i in keep
        ]
    return scored
