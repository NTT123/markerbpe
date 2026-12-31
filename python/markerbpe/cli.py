"""markerbpe on the command line: tokenize, encode, decode and train."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path

from ._tokenizer import DEFAULT_RULES, RULES, Tokenizer, load


def documents(paths: list[str]) -> Iterator[str]:
    """Documents from files: a .jsonl file gives each line's "text"; any other
    file is UTF-8 text with a zero byte between documents (or one document)."""
    for name in paths:
        path = Path(name)
        if path.suffix == ".jsonl":
            with path.open(encoding="utf-8") as lines:
                for line in lines:
                    if line.strip():
                        yield json.loads(line)["text"]
        else:
            yield from _zero_separated(path)


def _zero_separated(path: Path, block: int = 1 << 24) -> Iterator[str]:
    """The documents of a file with a zero byte between them, read a block at a time."""
    pending: list[bytes] = []  # the start of a document that goes on in the next block
    with path.open("rb") as file:
        while chunk := file.read(block):
            *done, last = chunk.split(b"\0")
            if done:
                done[0] = b"".join([*pending, done[0]])
                pending = []
                for doc in done:
                    if doc:
                        yield doc.decode("utf-8")
            pending.append(last)
    tail = b"".join(pending)
    if tail:
        yield tail.decode("utf-8")


def _text(args: argparse.Namespace) -> str:
    return args.text if args.text is not None else sys.stdin.read()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="markerbpe", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    tokenizer_help = "the tokenizer file (from markerbpe train)"

    for name, about in (
        ("tokenize", "show the tokens of a text (spaces as ␣, markers as ^ ↑ ⇪ ∅)"),
        ("encode", "print the token ids of a text"),
    ):
        command = commands.add_parser(name, help=about)
        command.add_argument("text", nargs="?", help="the text (default: standard input)")
        command.add_argument("-t", "--tokenizer", required=True, help=tokenizer_help)

    command = commands.add_parser("decode", help="print the text of token ids")
    command.add_argument("ids", nargs="*", type=int, help="token ids (default: standard input)")
    command.add_argument("-t", "--tokenizer", required=True, help=tokenizer_help)

    command = commands.add_parser("train", help="train a tokenizer on files")
    command.add_argument("files", nargs="+", help=documents.__doc__.replace("\n", " "))
    command.add_argument("-o", "--output", required=True, help="the tokenizer file to write")
    command.add_argument("--vocab-size", type=int, default=16384, help="entries (default: 16384)")
    command.add_argument(
        "--trained", type=int, help="BPE's size before the clean-up (default: 15%% above --vocab-size)"
    )
    command.add_argument(
        "--rules", nargs="+", choices=RULES, default=list(DEFAULT_RULES), metavar="RULE",
        help=f"all the marker step's rules (default: {' '.join(DEFAULT_RULES)}); "
        "to add han-apart, list it with the defaults",
    )
    command.add_argument("--name", help="a name saved in the file's metadata")

    args = parser.parse_args(argv)
    if args.command == "train":
        from ._train import train

        start = time.time()
        found = train(
            documents(args.files),
            args.vocab_size,
            rules=args.rules,
            trained=args.trained,
            metadata={"name": args.name} if args.name else None,
        )
        found.save(args.output)
        print(f"wrote {args.output}: {len(found)} entries in {time.time() - start:.0f} s")
        return
    tok: Tokenizer = load(args.tokenizer)
    if args.command == "tokenize":
        print(" ".join(repr(t)[1:-1] for t in tok.tokenize(_text(args))))
    elif args.command == "encode":
        print(" ".join(map(str, tok.encode(_text(args)))))
    else:
        ids = args.ids or [int(i) for i in sys.stdin.read().split()]
        sys.stdout.write(tok.decode(ids))


if __name__ == "__main__":
    main()
