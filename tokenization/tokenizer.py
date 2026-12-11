import regex as re
import time
import csv
import json
import matplotlib.pyplot as plt
from pathlib import Path
#Converts the encoding to utf-8 to avoid errors
with open("text.txt", "r", encoding="utf-8") as file:
    text = file.read()
tokens = text.encode("utf-8") # raw bytesexi
tokens = list(map(int, tokens))
#Same regex used for the cl100k_base tokenizer used by GPT-4 model
token_regex = re.compile(r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s""")
chunks = re.findall(token_regex, text)
ids = [list(chunk.encode("utf-8")) for chunk in chunks]
loaded_merges = False
def get_stats(sequence):
    counts = {}
    for ids in sequence:
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + 1

    return counts

stats = get_stats(ids)

def merge(ids, pair, index):
    newids = []
    i=0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
            newids.append(index)
            i += 2
        else:
            newids.append(ids[i])
            i += 1
    return newids

#Creating tokens (in a neural network the number of tokens is an hyperparameter we tune to find the sweet spot)
vocab_size = 1028
num_merges = vocab_size - 256

merges = {}
history = []

initial_token_count = sum(len(sequence) for sequence in ids)
start_time = time.perf_counter()
file_path = Path("merges.json")

if file_path.is_file():
    loaded_merges = True
    print("Rebuilding merges...")
    with open("merges.json",  "r", encoding="utf-8") as f:
        old_merges = json.load(f)
        for i, pair in enumerate(old_merges):
            merges[tuple(pair)] = 256 + i

else:
    for i in range(num_merges):
        stats = get_stats(ids)

        if not stats:
            break

        pair = max(stats, key=stats.get)
        frequency = stats[pair]

        index = 256 + i

        ids = [merge(sequence, pair, index) for sequence in ids]
        merges[pair] = index

        elapsed_time = time.perf_counter() - start_time
        remaining_tokens = sum(len(sequence) for sequence in ids)
        history.append({
            "merge_number": i + 1,
            "token_id": index,
            "pair": pair,
            "frequency": frequency,
            "remaining_tokens": remaining_tokens,
            "elapsed_time": elapsed_time
        })

        print(f"Merge {i+1}/{num_merges} | "
            f"Token ID: {index} | "
            f"Frequency: {frequency} | "
            f"Time: {elapsed_time:.4f}s")
    #Saves merges in a json file
    with open("merges.json", "w", encoding="utf-8") as f:
        json.dump(list(merges.keys()), f)

    #Also outputs to inference
    with open("../inference/merges.json", "w", encoding="utf-8") as f:
        json.dump(list(merges), f)

    total_time = time.perf_counter() - start_time

    print(f"\nTraining completed in {total_time:.2f} seconds")
    print(f"Initial tokens: {initial_token_count}")
    print(f"Final tokens: {sum(len(sequence) for sequence in ids)}")
    print(f"Total merges: {len(merges)}")

vocab = {index: bytes([index]) for index in range(256)}
for(position0, position1), index in merges.items():
     vocab[index] = vocab[position0] + vocab[position1]
#========================================
if loaded_merges == False:
    merge_numbers = [item["merge_number"] for item in history]
    remaining_tokens = [item["remaining_tokens"] for item in history]
    elapsed_times = [item["elapsed_time"] for item in history]
    frequencies = [item["frequency"] for item in history]

    fig, axes = plt.subplots(3,1, figsize=(12,24))

    #Token count reduction
    axes[0].plot(merge_numbers, remaining_tokens)
    axes[0].set_title("Token Count During BPE Training", pad=15)
    axes[0].set_xlabel("Number of merges")
    axes[0].set_ylabel("Remaining tokens")
    axes[0].grid(True)

    #Training time
    axes[1].plot(merge_numbers, elapsed_times)
    axes[1].set_title("Cumulative Training Time", pad=15)
    axes[1].set_xlabel("Number of merges")
    axes[1].set_ylabel("Elapsed time (seconds)")
    axes[1].grid(True)

    #Frequency of merged pairs
    axes[2].plot(merge_numbers, frequencies)
    axes[2].set_title("Frequency of Each Merged Pair", pad=15)
    axes[2].set_xlabel("Number of merges")
    axes[2].set_ylabel("Pair frequency")
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig("tokenizer_training.png", dpi=300)
    plt.show()


    #Exports vocab to CSV file
    with open("vocabulary.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow(["Token ID", "Token bytes", "Decoded text"])
        for token_id, token_bytes in vocab.items():
            writer.writerow([token_id, repr(token_bytes), token_bytes.decode("utf-8", errors="replace")])
#========================================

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
