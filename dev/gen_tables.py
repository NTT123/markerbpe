"""Generate src/tables.rs, the character facts the tokenizer depends on.

The tokenizer's rules were defined and measured with Python 3.12 (Unicode 15.0.0)
string methods, and with text split into words by a regex run in Hugging Face
tokenizers 0.22.2 (Oniguruma). To give the same tokens on every platform, the
Rust core never asks the running Python or Rust about characters. It reads
these tables instead:

- Python's per-character predicates: isalpha, isnumeric, isspace, isupper,
  islower, and title case (category Lt).
- Python's full lower- and uppercase mappings, and the two facts str.lower()
  uses to write a final sigma, found by asking str.lower() itself.
- The classes the word regex uses (\\p{L}, \\p{N}, \\s) and the letters its
  case-insensitive contractions accept, found by running the regex.
- Han characters (letters of Script=Han in Unicode 15.0), for the han-apart rule.

Run it with exactly these versions:

  uv run --no-project --python 3.12 --with tokenizers==0.22.2 python dev/gen_tables.py
"""

import sys
import unicodedata
from pathlib import Path

import tokenizers
from tokenizers import Regex, pre_tokenizers

# The word rules of OLMo 3's tokenizer (cl100k_base's original pattern).
PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
OUT = Path(__file__).resolve().parent.parent / "src" / "tables.rs"

# The letters of Script=Han in Unicode 15.0 (Scripts.txt).
HAN = [
    (0x3005, 0x3005), (0x303B, 0x303B), (0x3400, 0x4DBF), (0x4E00, 0x9FFF),
    (0xF900, 0xFA6D), (0xFA70, 0xFAD9), (0x16FE3, 0x16FE3), (0x20000, 0x2A6DF),
    (0x2A700, 0x2B739), (0x2B740, 0x2B81D), (0x2B820, 0x2CEA1), (0x2CEB0, 0x2EBE0),
    (0x2F800, 0x2FA1D), (0x30000, 0x3134A), (0x31350, 0x323AF),
]  # fmt: skip

FLAGS = (
    "ALPHA", "NUMERIC", "PY_SPACE", "UPPER", "LOWER", "TITLE",
    "SIGMA_CASED", "SIGMA_SKIP", "RE_L", "RE_N", "RE_S", "HAN",
)  # fmt: skip
BIT = {name: 1 << k for k, name in enumerate(FLAGS)}
BLOCK = 128


def pieces(split, text):
    return [p for p, _ in split.pre_tokenize_str(text)]


def characters():
    for cp in range(0x110000):
        if not 0xD800 <= cp <= 0xDFFF:
            yield cp, chr(cp)


def sigma_facts(ch):
    """(cased, skipped) as str.lower() sees ch when it decides on a final sigma.

    In "AΣ" + ch the sigma stays σ only when ch is cased and not case-ignorable;
    in "AΣ" + ch + "B" it stays σ when ch is either, since an ignorable one is
    skipped and B is cased.
    """
    alone = ("A\u03a3" + ch).lower()[1] == "\u03c3"
    before_b = ("A\u03a3" + ch + "B").lower()[1] == "\u03c3"
    return alone, before_b and not alone


def regex_facts(split, ch):
    """(\\p{L}, \\p{N}, \\s) for ch, read off how the regex splits short strings."""
    letter = pieces(split, "a" + ch) == ["a" + ch]
    number = pieces(split, "1" + ch) == ["1" + ch]
    space = ch in "\r\n" or pieces(split, ch + ch + "a") == [ch, ch + "a"]
    return letter, number, space


def contraction_letters(split, letters):
    """The letters the case-insensitive contractions accept, read off the regex.

    one: the letter of 's 't 'm 'd; re_first and e: the letters of 're and 've;
    l: either letter of 'll.
    """

    def accepted(prefix, suffix):
        return sorted(
            x for x in letters if pieces(split, prefix + x + suffix + "a") == [prefix + x + suffix, "a"]
        )

    found = {
        "one": accepted("'", ""),
        "re_first": accepted("'", "e"),
        "e": accepted("'r", ""),
        "l": accepted("'", "l"),
    }
    assert accepted("'v", "") == found["e"] and accepted("'l", "") == found["l"]
    return found


def ranges_text(chars):
    return ", ".join(f"'\\u{{{ord(c):x}}}'" for c in chars)


def main():
    if unicodedata.unidata_version != "15.0.0" or tokenizers.__version__ != "0.22.2":
        sys.exit("Needs Python 3.12 (Unicode 15.0.0) and tokenizers 0.22.2")
    split = pre_tokenizers.Split(Regex(PATTERN), behavior="removed", invert=True)
    han = {cp for a, b in HAN for cp in range(a, b + 1)}
    flags = [0] * 0x110000
    lower, upper, letters = [], [], []
    for cp, ch in characters():
        f = 0
        f |= BIT["ALPHA"] * ch.isalpha()
        f |= BIT["NUMERIC"] * ch.isnumeric()
        f |= BIT["PY_SPACE"] * ch.isspace()
        f |= BIT["UPPER"] * ch.isupper()
        f |= BIT["LOWER"] * ch.islower()
        f |= BIT["TITLE"] * (unicodedata.category(ch) == "Lt")
        cased, skipped = sigma_facts(ch)
        f |= BIT["SIGMA_CASED"] * cased
        f |= BIT["SIGMA_SKIP"] * skipped
        letter, number, space = regex_facts(split, ch)
        f |= BIT["RE_L"] * letter
        f |= BIT["RE_N"] * number
        f |= BIT["RE_S"] * space
        f |= BIT["HAN"] * (cp in han and ch.isalpha())
        flags[cp] = f
        if ch.lower() != ch:
            lower.append((cp, ch.lower()))
        if ch.upper() != ch:
            upper.append((cp, ch.upper()))
        if letter:
            letters.append(ch)
    # Facts the Rust code relies on without a table.
    assert all(not (f & BIT["RE_L"] and f & BIT["RE_N"]) for f in flags)
    assert all(not (f & BIT["RE_S"] and f & (BIT["RE_L"] | BIT["RE_N"])) for f in flags)
    assert all(len(m) == 1 or cp == 0x130 for cp, m in lower), "one long lowercase"
    ascii_like = {c: m for c, m in lower if m in "strevmld" and len(m) == 1}
    assert set(ascii_like) == {ord(c.upper()) for c in "strevmld"}, ascii_like
    folds = contraction_letters(split, letters)
    expected = {"one": "sStTmMdD", "re_first": "rRvV", "e": "eE", "l": "lL"}
    for key, found in folds.items():
        extra = sorted(set(found) - set(expected[key]))
        assert set(expected[key]) <= set(found), (key, found)
        print(f"contraction letters {key}: {''.join(found)}" + (f" (beyond ASCII: {extra})" if extra else ""))

    # Two-level table: a block number per 128 code points, then each block's flags.
    blocks, index = {}, []
    for start in range(0, 0x110000, BLOCK):
        block = tuple(flags[start : start + BLOCK])
        index.append(blocks.setdefault(block, len(blocks)))
    lines = [
        "// Generated by dev/gen_tables.py from Python 3.12 (Unicode 15.0.0) and",
        "// Hugging Face tokenizers 0.22.2. Do not edit by hand.",
        "#![allow(clippy::unreadable_literal)]",
        "",
    ]
    lines += [f"pub const {name}: u16 = 1 << {k};" for k, name in enumerate(FLAGS)]
    lines += ["", f"pub const BLOCK_SHIFT: u32 = {BLOCK.bit_length() - 1};"]
    lines.append(f"pub static BLOCK_INDEX: [u16; {len(index)}] = [")
    lines += ["    " + ", ".join(map(str, index[k : k + 32])) + "," for k in range(0, len(index), 32)]
    lines.append("];")
    lines.append(f"pub static BLOCKS: [[u16; {BLOCK}]; {len(blocks)}] = [")
    for block in blocks:
        body = ", ".join(map(str, block))
        lines.append(f"    [{body}],")
    lines.append("];")
    for name, table in (("LOWER_MAP", lower), ("UPPER_MAP", upper)):
        lines.append(f"pub static {name}: [(char, &str); {len(table)}] = [")
        for cp, mapped in table:
            text = "".join(f"\\u{{{ord(c):x}}}" for c in mapped)
            lines.append(f"    ('\\u{{{cp:x}}}', \"{text}\"),")
        lines.append("];")
    for key in ("one", "re_first", "e", "l"):
        name = "CONTRACTION_" + key.upper()
        lines.append(f"pub static {name}: [char; {len(folds[key])}] = [{ranges_text(folds[key])}];")
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT}: {len(blocks)} blocks, {len(lower)} lower and {len(upper)} upper mappings")


if __name__ == "__main__":
    main()
