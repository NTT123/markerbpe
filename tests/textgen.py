"""Seeded English-like documents for training small tokenizers in the tests."""

import random

WORDS = (
    "the of and to in is was for that with as on by it from at his an were are which this be "
    "or has had first one their its new after but who not they have her she two been other when "
    "there all during into school time may years more most only over city some world would where "
    "later up such used many can state about national out known university united then made"
).split()


def corpus(count, seed, han=False):
    rng = random.Random(seed)
    docs = []
    for _ in range(count):
        parts = []
        for _ in range(rng.randint(5, 60)):
            r = rng.random()
            if r < 0.08:
                parts.append(str(rng.randint(0, 10**rng.randint(1, 8))))
            elif han and r < 0.2:
                parts.append("".join(rng.choice("我们的是一了在有人中大国年") for _ in range(rng.randint(1, 6))))
            else:
                word = rng.choice(WORDS)
                case = rng.random()
                parts.append(word.capitalize() if case < 0.15 else word.upper() if case < 0.2 else word)
            parts.append(rng.choice([" "] * 12 + [", ", ". ", ".\n", "\n\n", " (", ") "]))
        docs.append("".join(parts))
    return docs
