"""The tokenizer: load, encode, decode and save."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from os import PathLike
from pathlib import Path

from . import _core

FORMAT = "markerbpe"
VERSION = 1

#: The rules train() uses by default: all of RULES but han-apart.
DEFAULT_RULES = (
    "digits-right",
    "digit-table",
    "newlines-apart",
    "number-space",
    "upper-marker",
)
#: Every rule a tokenizer may use. han-apart makes each Chinese character a unit.
RULES = (*DEFAULT_RULES, "han-apart")

# Marker bytes never occur in UTF-8 text.
WORD, SHIFT, SPACE, UPPER = 0xF5, 0xF6, 0xF7, 0xFA
_SHOWN = {WORD: "^", SHIFT: "↑", SPACE: "∅", UPPER: "⇪"}


def _byte_letters() -> list[str]:
    """The printable stand-in for each byte, as Hugging Face's ByteLevel writes it."""
    plain = {*range(33, 127), *range(161, 173), *range(174, 256)}
    extra = iter(range(256, 512))
    return [chr(b) if b in plain else chr(next(extra)) for b in range(256)]


BYTE_LETTERS = _byte_letters()


def readable(raw: bytes) -> str:
    """A token's bytes for people: spaces as ␣, markers as ^ ↑ ⇪ ∅, and other
    bytes that are not UTF-8 as <0xXX>."""
    out = []
    for ch in raw.decode("utf-8", "surrogateescape"):
        if "\udc80" <= ch <= "\udcff":
            b = ord(ch) - 0xDC00
            out.append(_SHOWN.get(b, f"<0x{b:02X}>"))
        else:
            out.append("␣" if ch == " " else ch)
    return "".join(out)


class Tokenizer:
    """Markers, then BPE entries.

    pieces are the vocabulary in id order, each a token in byte-level letters
    and a score. Each unit is cut into the entries with the highest total
    score; train() scores every entry about -1, so that is the cut with the
    fewest tokens, and among those the one with the more used entries. rules
    name the marker step's rules (see RULES).
    """

    def __init__(
        self,
        pieces: Iterable[tuple[str, float]],
        rules: Iterable[str] = DEFAULT_RULES,
        metadata: Mapping[str, object] | None = None,
    ) -> None:
        self._pieces = [(str(token), float(score)) for token, score in pieces]
        self.rules = tuple(rules)
        unknown = [rule for rule in self.rules if rule not in RULES]
        if unknown:
            raise ValueError(f"unknown rules {unknown}; known: {', '.join(RULES)}")
        self.metadata = dict(metadata or {})
        self._core = _core.Core(self._pieces, list(self.rules))
        self._shown: list[str] | None = None

    # Loading and saving

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Tokenizer:
        if data.get("format") != FORMAT:
            raise ValueError("not a markerbpe tokenizer")
        if data.get("version") != VERSION:
            raise ValueError(f"tokenizer file version {data.get('version')}, expected {VERSION}")
        return cls(data["pieces"], data["rules"], data.get("metadata"))

    @classmethod
    def from_str(cls, text: str) -> Tokenizer:
        return cls.from_dict(json.loads(text))

    @classmethod
    def from_file(cls, path: str | PathLike[str]) -> Tokenizer:
        return cls.from_str(Path(path).read_text(encoding="utf-8"))

    def to_dict(self) -> dict[str, object]:
        return {
            "format": FORMAT,
            "version": VERSION,
            "rules": list(self.rules),
            "metadata": self.metadata,
            "pieces": [[token, score] for token, score in self._pieces],
        }

    def to_str(self) -> str:
        """The tokenizer as JSON, one vocabulary entry per line."""
        head = {k: v for k, v in self.to_dict().items() if k != "pieces"}
        lines = [json.dumps(head, ensure_ascii=False, indent=1)[:-2] + ",", ' "pieces": [']
        entries = ["  " + json.dumps(list(piece), ensure_ascii=False) for piece in self._pieces]
        lines.append(",\n".join(entries))
        lines.append(" ]\n}\n")
        return "\n".join(lines)

    def save(self, path: str | PathLike[str]) -> None:
        Path(path).write_text(self.to_str(), encoding="utf-8")

    # Encoding and decoding

    def encode(self, text: str) -> list[int]:
        """Token ids for one text."""
        return self._core.encode(text)

    def encode_batch(self, texts: Iterable[str]) -> list[list[int]]:
        """Token ids for many texts, on all cores (RAYON_NUM_THREADS, read at the
        first batch call, sets how many)."""
        return self._core.encode_batch(list(texts))

    def decode(self, ids: Iterable[int]) -> str:
        """The text of token ids; bytes that do not form UTF-8 become U+FFFD."""
        return self._core.decode(list(ids))

    def decode_batch(self, batch: Iterable[Iterable[int]]) -> list[str]:
        return self._core.decode_batch([list(ids) for ids in batch])

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        """The bytes of token ids, also for a sequence cut inside a character."""
        return self._core.decode_bytes(list(ids))

    def tokenize(self, text: str) -> list[str]:
        """The tokens of a text, written for people (see readable)."""
        shown = self._readable()
        return [shown[i] for i in self.encode(text)]

    def units(self, text: str) -> list[bytes]:
        """The units of the marker step, as bytes: what each token sequence spells."""
        return self._core.units(text)

    # The vocabulary

    @property
    def vocab_size(self) -> int:
        return len(self._pieces)

    def __len__(self) -> int:
        return len(self._pieces)

    def token_bytes(self, id: int) -> bytes:
        """The bytes of one entry, markers included."""
        return self._core.token_bytes(id)

    def id_to_token(self, id: int) -> str:
        """One entry in byte-level letters, as Hugging Face's ByteLevel writes it."""
        return self._pieces[id][0]

    def token_to_id(self, token: str) -> int | None:
        """The id of an entry given in byte-level letters, or None."""
        return self._core.token_to_id(token)

    def get_vocab(self) -> dict[str, int]:
        """Each entry in byte-level letters, with its id."""
        return {token: i for i, (token, _) in enumerate(self._pieces)}

    @property
    def pieces(self) -> list[tuple[str, float]]:
        """The vocabulary in id order: byte-level letters and score."""
        return list(self._pieces)

    def _readable(self) -> list[str]:
        if self._shown is None:
            self._shown = [readable(self._core.token_bytes(i)) for i in range(len(self))]
        return self._shown

    def __reduce__(self):
        # Pickles as its vocabulary, rules and metadata, for worker processes.
        return (Tokenizer, (self._pieces, self.rules, self.metadata))

    def __repr__(self) -> str:
        name = self.metadata.get("name")
        about = f"{name!r}, " if name else ""
        return f"Tokenizer({about}{len(self)} entries, rules={list(self.rules)})"


def load(path: str | PathLike[str]) -> Tokenizer:
    """A tokenizer from a file that Tokenizer.save() wrote."""
    return Tokenizer.from_file(path)
