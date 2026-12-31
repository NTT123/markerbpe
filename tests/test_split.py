"""The hand-written word rules against the regex they implement."""

import random

import pytest

from markerbpe import _core

tokenizers = pytest.importorskip("tokenizers")

# OLMo 3's word rules (cl100k_base's original pattern).
PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
SPLIT = tokenizers.pre_tokenizers.Split(tokenizers.Regex(PATTERN), behavior="removed", invert=True)
HAN = "中文汉字我们是的一了〇々〻"


def regex(text):
    return [piece for piece, _ in SPLIT.pre_tokenize_str(text)]


def texts(count, seed):
    rng = random.Random(seed)
    chars = "aZ09 \t\n\r'’\".,!?(-_é ßİǅΣς中文テ한ไท١²½😀\u0301\u200b\x00\x85\xa0\u2028Ⅻ"
    words = ["'s", "'T", "'re", "’ll", "don't", "I'M", "  ", "\n\n", " \n", "x86", "CO2"]
    out = []
    for _ in range(count):
        parts = [rng.choice(chars) if rng.random() < 0.7 else rng.choice(words) for _ in range(rng.randint(0, 60))]
        out.append("".join(parts))
    return out


def test_split_matches_the_regex():
    for text in texts(20000, seed=5):
        assert _core.split(text) == regex(text), text


def test_every_character_alone_and_in_words():
    for point in range(0x110000):
        if 0xD800 <= point <= 0xDFFF:
            continue
        c = chr(point)
        text = f"{c} x{c}y {c}{c}1 '{c}"
        assert _core.split(text) == regex(text), hex(point)


def test_han_apart_cuts_each_character():
    for text in texts(3000, seed=6):
        pieces = _core.split(text, han_apart=True)
        assert "".join(pieces) == text
        for piece in pieces:
            han = [c for c in piece if c in HAN]
            assert len(han) <= 1
    assert _core.split("我们用Python写", han_apart=True) == ["我", "们", "用", "Python", "写"]
    assert _core.split("x 我们", han_apart=True) == ["x", " 我", "们"]
