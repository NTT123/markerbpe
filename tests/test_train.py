import pytest

import markerbpe
from markerbpe import cli
from markerbpe._tokenizer import BYTE_LETTERS
from markerbpe._train import DIGIT_TABLE
from textgen import corpus

pytest.importorskip("tokenizers")


def test_train_keeps_bytes_and_digits(tok):
    assert len(tok) == 1500
    assert tok.metadata["trained_entries"] == 1725
    assert tok.rules == markerbpe.DEFAULT_RULES
    vocab = tok.get_vocab()
    assert all(letter in vocab for letter in BYTE_LETTERS)
    assert all(digits in vocab for digits in DIGIT_TABLE)
    assert tok.tokenize("The") == ["↑", "^the"]


def test_trained_round_trip(tok):
    docs = corpus(500, seed=2)
    assert tok.decode_batch(tok.encode_batch(docs)) == docs


def test_train_is_deterministic(tok):
    again = markerbpe.train(corpus(3000, seed=1), vocab_size=1500)
    assert again.pieces == tok.pieces


def test_train_with_chinese_characters_apart():
    docs = corpus(1500, seed=3, han=True)
    rules = [*markerbpe.DEFAULT_RULES, "han-apart"]
    tok = markerbpe.train(docs, vocab_size=1500, rules=rules)
    assert tok.rules == tuple(rules)
    assert tok.decode_batch(tok.encode_batch(docs)) == docs
    assert tok.tokenize("我们在Python中") == ["我", "们", "在", "↑", *tok.tokenize("python"), "中"]


def test_train_checks_its_arguments():
    with pytest.raises(ValueError):
        markerbpe.train(["text"], vocab_size=1000)
    with pytest.raises(ValueError):
        markerbpe.train(["text"], vocab_size=2000, trained=1999)
    with pytest.raises(ValueError):
        markerbpe.train(["text"], vocab_size=2000, rules=["no-such-rule"])


def test_command_line(tmp_path, capsys):
    data = tmp_path / "docs.txt"
    data.write_bytes("\0".join(corpus(800, seed=4)).encode())
    out = tmp_path / "tok.json"
    cli.main(["train", str(data), "-o", str(out), "--vocab-size", "1400", "--name", "tiny"])
    tok = markerbpe.load(out)
    assert len(tok) == 1400 and tok.metadata["name"] == "tiny"
    capsys.readouterr()
    cli.main(["encode", "-t", str(out), "The 12345"])
    ids = capsys.readouterr().out.split()
    cli.main(["decode", "-t", str(out), *ids])
    assert capsys.readouterr().out == "The 12345"
    cli.main(["tokenize", "-t", str(out), "The 12345"])
    shown = capsys.readouterr().out.split()
    assert shown == tok.tokenize("The 12345") and shown[0] == "↑" and shown[-2:] == ["12", "345"]


def test_documents_across_blocks(tmp_path):
    from markerbpe.cli import _zero_separated, documents

    docs = ["", "one", "a longer document", "", "日本語のテキスト", "x" * 50, "end"]
    path = tmp_path / "docs.bin"
    path.write_bytes(b"\0" + b"\0".join(d.encode() for d in docs))
    expected = [d for d in docs if d]
    assert list(documents([str(path)])) == expected
    for block in (1, 2, 3, 5, 7, 64):
        assert list(_zero_separated(path, block)) == expected
