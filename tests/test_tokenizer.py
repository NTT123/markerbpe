import multiprocessing
import pickle
import random
import string

import pytest

import markerbpe
from markerbpe._tokenizer import readable
from markerbpe._train import DIGIT_TABLE

# tok, a small trained tokenizer, comes from conftest.py.


EDGE = [
    "", " ", "  ", "\n", "\r\n", "\t\t", " \n \n", "a", "A", "AB", "Ab", "aB", "I", "I'm", "IT'S",
    "Hello, World!", "HELLO WORLD", "iPhone McDonald eBay", "don't can't won't", "don’t it’s",
    "'Twas the night", "NASA's CO2 in the 1990s, 3D", "12345678901234567890", "0", "00", "000",
    "1,234,567.89", "v1.2.3", "2024-12-31", "x\n\n\ny", "a\r\nb\rc", "    indented\n\tcode",
    "end with spaces   ", "  start", "中文和English混合123", "東京 Tokyo", "ภาษาไทย",
    "😀👍🏽👨‍👩‍👧🇯🇵", "e\u0301te", "\x00\x01\x02", "\u200b\ufeff\u2028",
    "İstanbul Straße ǅemal ﬁne ŉ", "ÉCOLE İSTANBUL STRASSE ß ẞ ǄEMAL", "ΣΟΦΟΣ σοφός ΟΔΟΣ",
    "“Hello,” she said. ‘Yes.’", "He said \"no\" and 'yes'.", "a" * 5000, "9" * 1000,
    " " * 300, "\n" * 300, "Ab " * 1000,
]


def random_texts(count, seed):
    rng = random.Random(seed)
    pools = [
        string.ascii_letters, string.digits, " " * 8 + "\t\n\r", string.punctuation, "'’‘\"“”",
        "àéîõüçñßẞİıǅǄǆΣσςЖжЁё", "ﬁﬂŉǰ\u0301\u0308", "中文汉字我们是的一了", "テストかなカナ한국어",
        "ไทยภาษาالعربيةहिन्दी", "😀👍🏽\u200d👨👩🇯🇵", "\x00\x01\x1f\x7f\x85\xa0\u2028\u200b\ufeff",
        "٠١٢٣²³½Ⅻ０１２ⅰ①",
    ]
    return ["".join(rng.choice(rng.choice(pools)) for _ in range(rng.randint(0, 80))) for _ in range(count)]


@pytest.mark.parametrize("text", EDGE)
def test_round_trip_edge_cases(tok, text):
    assert tok.decode(tok.encode(text)) == text


def test_round_trip_random_text(tok):
    texts = random_texts(3000, seed=7)
    assert tok.decode_batch(tok.encode_batch(texts)) == texts


def test_batch_matches_single(tok):
    texts = random_texts(200, seed=3) + EDGE
    assert tok.encode_batch(texts) == [tok.encode(t) for t in texts]
    ids = tok.encode_batch(texts)
    assert tok.decode_batch(ids) == [tok.decode(i) for i in ids]


def test_markers_in_tokens(tok):
    assert [readable(unit) for unit in tok.units("In 2024, NASA's CO2")] == [
        "↑", "^in", "2", "024", ",␣", "⇪", "^nasa", "'s", "⇪", "^co", "∅", "2",
    ]
    # One entry for a word, whatever its case or the space before it.
    assert tok.tokenize("the") == ["^the"]
    assert tok.tokenize("of the") == ["^of", "^the"]
    assert tok.tokenize("of The") == ["^of", "↑", "^the"]
    assert tok.tokenize("of THE") == ["^of", "⇪", "^the"]
    # A space where none is expected, as at the start of a text, is a token.
    assert tok.tokenize(" the") == ["␣", "^the"]


def test_digits_in_threes_from_the_right(tok):
    assert tok.tokenize("12345") == ["12", "345"]
    assert tok.tokenize("1234567") == ["1", "234", "567"]
    for digits in DIGIT_TABLE:
        assert len(tok.encode(digits)) == 1


def test_bytes_cut_inside_a_character(tok):
    ids = tok.encode("😀 中文")
    assert b"".join(tok.decode_bytes([i]) for i in ids) != b""
    assert tok.decode_bytes(ids) == "😀 中文".encode()


def test_vocabulary(tok):
    assert len(tok) == tok.vocab_size == 1500
    assert tok.metadata["name"] == "test"
    vocab = tok.get_vocab()
    assert len(vocab) == 1500
    for token, i in list(vocab.items())[:500]:
        assert tok.token_to_id(token) == i and tok.id_to_token(i) == token
    assert tok.token_to_id("not an entry ☃") is None


def test_save_and_load(tok, tmp_path):
    path = tmp_path / "tok.json"
    tok.save(path)
    back = markerbpe.load(path)
    assert back.pieces == tok.pieces and back.rules == tok.rules and back.metadata == tok.metadata
    text = "Saved and loaded: CO2 in 1990."
    assert back.encode(text) == tok.encode(text)


def test_errors(tok):
    with pytest.raises(ValueError):
        tok.decode([len(tok)])
    with pytest.raises(TypeError):
        tok.encode(b"bytes")
    with pytest.raises(FileNotFoundError):
        markerbpe.load("no-such-tokenizer.json")
    with pytest.raises(ValueError):
        markerbpe.Tokenizer([("a", -1.0)], rules=["no-such-rule"])


def _encode_in_worker(args):
    tok, text = args
    return tok.encode(text), tok.encode_batch([text, text])


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded")
@pytest.mark.parametrize("method", ["fork", "spawn"])
def test_worker_processes(tok, method):
    if method not in multiprocessing.get_all_start_methods():
        pytest.skip(f"no {method} here")
    text = "Workers get the same ids: NASA in 2024."
    tok.encode_batch([text] * 10)  # start the thread pool before forking
    with multiprocessing.get_context(method).Pool(2) as pool:
        found = pool.map(_encode_in_worker, [(tok, text)] * 4)
    assert all(one == tok.encode(text) and batch == [one, one] for one, batch in found)


def test_pickle(tok):
    back = pickle.loads(pickle.dumps(tok))
    assert back.pieces == tok.pieces and back.rules == tok.rules
    assert back.encode("Pickled, CO2.") == tok.encode("Pickled, CO2.")


def test_han_apart(tok):
    han = markerbpe.Tokenizer(tok.pieces, [*tok.rules, "han-apart"])
    assert han.units("我们用Python") == [*(c.encode() for c in "我们用"), b"\xf6", b"\xf5python"]
    texts = ["我们用Python写代码，今天天气很好。", "def f(x):\n    return x + 1\n", *EDGE, *random_texts(500, seed=9)]
    assert han.decode_batch(han.encode_batch(texts)) == texts
