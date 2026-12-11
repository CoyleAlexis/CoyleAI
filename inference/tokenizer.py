import json
import regex as re
from pathlib import Path

# Folder this file lives in, so merges.json is found no matter where you run Python from
HERE = Path(__file__).parent

# Must be the exact same pattern that was used when merges.json was trained
token_regex = re.compile(r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s""")


def get_stats(sequence):
    counts = {}
    for ids in sequence:
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + 1

    return counts


def merge(ids, pair, index):
    newids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
            newids.append(index)
            i += 2
        else:
            newids.append(ids[i])
            i += 1
    return newids


def load_merges(path):
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"{path} not found. Copy merges.json from the tokenization folder into this folder."
        )
    merges = {}
    with open(path, "r", encoding="utf-8") as f:
        pairs = json.load(f)
    for i, pair in enumerate(pairs):
        merges[tuple(pair)] = 256 + i
    return merges


def build_vocab(merges):
    vocab = {index: bytes([index]) for index in range(256)}
    for (position0, position1), index in merges.items():
        vocab[index] = vocab[position0] + vocab[position1]
    return vocab


# Loaded once when this file is imported. No training, no plots.
merges = load_merges(HERE / "merges.json")
vocab = build_vocab(merges)
vocab_size = len(vocab)


def decode(ids):
    tokens = b"".join(vocab[index] for index in ids)
    text = tokens.decode("utf-8", errors="replace")
    return text


def encode(text):
    chunks = re.findall(token_regex, text)
    ids = []
    for chunk in chunks:
        tokens = list(chunk.encode("utf-8"))
        while len(tokens) >= 2:
            stats = get_stats([tokens])
            if not stats:
                break

            pair = min(stats, key=lambda p: merges.get(p, float("inf")))
            if pair not in merges:
                break

            index = merges[pair]
            tokens = merge(tokens, pair, index)

        ids.extend(tokens)
    return ids


# Runs only with "python tokenizer.py", never when another file imports this one
if __name__ == "__main__":
    print("vocab size:", vocab_size)
    tests = [
        "Hello World!",
        "Déjà vu, c'est l'été à Montréal.",
        "def add(a, b):\n    return a + b",
        "emoji 🙂",
    ]
    for t in tests:
        print(decode(encode(t)) == t, t)
