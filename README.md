# markerbpe

`markerbpe` is a byte-level tokenizer that marks word starts and capitals. Language models trained on `markerbpe` tokens compressed held-out English text better than models trained on BPE tokens at the same compute per byte.

![markerbpe step by step, next to standard BPE](docs/how-it-works.gif)

## Quickstart

```bash
pip install "markerbpe[train] @ git+https://github.com/NTT123/markerbpe"
```

```python
import markerbpe

tok = markerbpe.train(texts, vocab_size=16384)  # texts: any iterable of strings, read once
tok.save("tokenizer.json")

ids = tok.encode("In 2024, NASA's budget rose to $25,384 million.")
assert tok.decode(ids) == "In 2024, NASA's budget rose to $25,384 million."
```

Training uses Hugging Face `tokenizers` 0.22 or 0.23, which the `train` extra installs; its 1.0 line no longer has the BPE trainer.

## The idea

Standard byte-level BPE (GPT-2, GPT-4, OLMo) stores `␣the`, `the`, `The` and `THE` as four separate entries (`␣` stands for a space). `markerbpe` stores the word once and moves what varies into markers:

| Marker | Shown as | Meaning |
|---|---|---|
| WORD | `^` | A word starts here. After a letter or digit, it also stands for the space before the word. |
| SHIFT | `↑` | The next word is capitalized, and it is written in lowercase: `The` is `↑ ^the`. |
| UPPER | `⇪` | The next word is in capitals (two letters or more), and it is written in lowercase: `NASA` is `⇪ ^nasa`. |
| SPACE | `∅` | A space is missing where one is expected, as between a letter and a digit: `CO2` is `⇪ ^co ∅ 2`. |

The markers are byte values that never occur in UTF-8 text, so decoding gives back the exact input. Words in mixed case, such as `iPhone`, keep their letters as written. Two more rules follow published analyses of Claude's tokenizer: numbers are grouped in threes from the right (`12345` → `12` `345`), and a line break after punctuation becomes a unit of its own.

Here is one sentence with the `markerbpe` tokenizer from the evaluation below and with standard BPE of the same size (16,384 entries, with OLMo's word rules):

```python
>>> tok.tokenize("In 2024, NASA's budget rose to $25,384 million.")
['↑', '^in', '2', '024', ',␣', '⇪', '^nasa', "'s", '^budget', '^rose', '^to', '␣$', '25', ',', '384', '^million', '.']

# standard BPE, 16,384 entries
['In', '␣', '202', '4', ',', '␣NASA', "'s", '␣budget', '␣rose', '␣to', '␣$', '25', ',', '38', '4', '␣million', '.']
```

In `markerbpe`, `^in` is the same entry for `in`, `␣in`, `In` and `IN`; `2024` is `2 024`; `384` is one token; and no token is a lone space.

It works in three steps:

1. **Units with markers.** Text is cut by OLMo's word rules, each word gets its markers, digits are regrouped, and line breaks are split off from punctuation.
2. **Vocabulary.** Hugging Face's BPE trainer learns entries inside units. A clean-up in the style of [MinGram](https://arxiv.org/abs/2606.27019) then cuts the vocabulary to the target size by how often each entry is used, keeping the 256 bytes and every string of 1 to 3 digits.
3. **Encoding.** Each unit is cut into the fewest entries (ties go to the more used entries), rather than by replaying BPE's merges.

## Evaluation

![Compression ratio along training for markerbpe, BPE with word rules, BPE without word rules and bytes](docs/compression-ratio.png)

We compared four tokenizers: `markerbpe`, BPE with word rules and BPE without them, each with 16,384 entries, and raw bytes. Each was followed by a small transformer (25M to 164M parameters) trained on the same 1.2 GB of FineWeb-Edu, with its width set so that every model spends the same compute per byte of text. The compression ratio, 8 / bits per byte, measures how well a model predicts text it has not seen. `markerbpe`'s model compresses best at every checkpoint.

## Usage

```python
import markerbpe

tok = markerbpe.load("tokenizer.json")     # a tokenizer saved with tok.save()
ids = tok.encode("Hello, World!")          # list[int]
batch = tok.encode_batch(["one", "two"])   # on all cores
text = tok.decode(ids)                     # bytes that do not form UTF-8 become U+FFFD
raw = tok.decode_bytes(ids[:3])            # raw bytes, with no U+FFFD where a character is cut
tok.tokenize("Hello, World!")              # the tokens, with ␣ for spaces and the markers ^ ↑ ⇪ ∅
len(tok), tok.id_to_token(ids[0]), tok.get_vocab()   # entries in Hugging Face's byte-level letters
```

`RAYON_NUM_THREADS` sets how many threads the batch calls use.

On the command line:

```bash
markerbpe train data.jsonl -o tokenizer.json --vocab-size 16384
markerbpe tokenize -t tokenizer.json "The NASA rover drove 12345 m."
markerbpe encode -t tokenizer.json "Hello" | markerbpe decode -t tokenizer.json   # Hello
```

`markerbpe train` reads `.jsonl` files by their `"text"` field; any other file is UTF-8 text with a zero byte between documents. `rules=` (`--rules`) lists every rule to use. The default list is `digits-right`, `digit-table`, `newlines-apart`, `number-space` and `upper-marker`; to make each Chinese character a unit of its own, add `han-apart` to it.

## Credits

- **Sander Land**'s work, which this design follows: his analyses of Claude's tokenizer (the [ctok](https://github.com/sanderland/ctok) reconstruction and [On the biology of Claude's tokenizer](https://tokencontributions.substack.com/p/on-the-biology-of-claudes-tokenizer)), [MinGram](https://arxiv.org/abs/2606.27019) (fewest-token encoding and the clean-up after BPE), and, with **Clara Meister**, [Explicit Boundary Markers for Subword Vocabularies](https://arxiv.org/abs/2608.08847).
- **Rohan Gupta**'s [reverse-engineering of Claude's token counter](https://grohan.co/2026/02/10/ctoc/).
- [**Hugging Face tokenizers**](https://github.com/huggingface/tokenizers): its BPE trainer builds the vocabulary, and the fewest-token cut follows its Unigram model's search and tie-breaking.
- **OLMo**'s word rules, from the [OLMo 3 tokenizer](https://huggingface.co/allenai/Olmo-3-1025-7B) by Ai2, which reuses the regex OpenAI wrote for `cl100k_base`.
- [**FineWeb-Edu**](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) by Hugging Face, used through the deduplicated copy in [SmolLM-Corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus), for training and evaluation text.
- [**NTT123/baseline**](https://github.com/NTT123/baseline), the training recipe of the language models in the evaluation, built on [**PyTorch**](https://pytorch.org) and Keller Jordan's [**Muon**](https://kellerjordan.github.io/posts/muon/) optimizer.
- [**BLiMP**](https://github.com/alexwarstadt/blimp) (Warstadt et al.) and [**ARC**](https://huggingface.co/datasets/allenai/ai2_arc) (Clark et al., Ai2), for the benchmark plots in `docs/`.
- [**PyO3**](https://github.com/PyO3/pyo3), [**maturin**](https://github.com/PyO3/maturin), [**rayon**](https://github.com/rayon-rs/rayon) and [**rustc-hash**](https://github.com/rust-lang/rustc-hash) for the Rust extension.
- [**matplotlib**](https://matplotlib.org) and [**Pillow**](https://python-pillow.org) for the figures, set in [**Inter**](https://rsms.me/inter/) by Rasmus Andersson and [**JetBrains Mono**](https://www.jetbrains.com/lp/mono/); [**pytest**](https://pytest.org) for the tests.

`markerbpe` is not affiliated with or endorsed by Anthropic, and it is not Anthropic's tokenizer.

## License

[Apache-2.0](LICENSE).
