import torch
import torch.nn.functional as F
from pathlib import Path

from config import GPTConfig
from model import GPT
from tokenizer import encode, decode, vocab_size

HERE = Path(__file__).parent

#Generation settings
max_new_tokens = 100   #Hard limit on the answer length
#temperature (divide the logits by it before softmax)
temperature = 0.8
#top_k (keep only the k best scores before softmax)
top_k = 3
#stop_text (the blank line that ends each Q&A pair in train.txt)
stop_texts = ["\n\n", "\nAnswer", "\nQuestion"]
#Check if GPU is available and supported otherwise uses cpu
device = 'cuda' if torch.cuda.is_available() else 'cpu'

#Load the checkpoint and rebuild the exact same model that was trained
checkpoint = torch.load(HERE / "checkpoints" / "model.pt", map_location=device, weights_only=True)
config = GPTConfig(**checkpoint["config"])

if config.vocab_size != vocab_size:
    raise ValueError(
        f"The checkpoint was trained with vocab_size {config.vocab_size} "
        f"but the tokenizer has {vocab_size}. Retrain the model with this tokenizer."
    )

model = GPT(config).to(device)
model.load_state_dict(checkpoint["model"])
model.eval()


@torch.no_grad()
def generate(prompt):
    #1. Text -> token ids, shape (1, number of tokens)
    index = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    new_ids = []

    for _ in range(max_new_tokens):
        #2. Crop so the input fits the model's context window
        index_cropped = index[:, -config.block_size:]

        #3. Scores (logits) for the next token, only the last position matters
        logits, _ = model(index_cropped)
        logits = logits[:, -1, :]
        logits = logits / temperature
        values, _ = torch.topk(logits, top_k) #Only need values not positions
        cutoff = values[:,[-1]] 
        logits[logits < cutoff] = float('-inf')

        #4. Softmax turns scores into probabilities, then we sample one token
        probs = F.softmax(logits, dim=-1)
        index_next = torch.multinomial(probs, num_samples=1)

        #5. Append the token and repeat
        index = torch.cat((index, index_next), dim=1)
        new_ids.append(index_next.item())
        text = decode(new_ids)
        if any(stop in text for stop in stop_texts):
            break
    #6. Token ids -> text
    return decode(new_ids)


if __name__ == "__main__":
    print("Type a question. Start with 'fr:' for a French question. Type 'quit' to exit.")
    while True:
        text = input("> ").strip()
        if text.lower() == "quit":
            break
        if not text:
            continue

        #Same format as train.txt
        if text.lower().startswith("fr:"):
            prompt = f"Question : {text[3:].strip()}\nRéponse :"
        else:
            prompt = f"Question: {text}\nAnswer:"

        print(generate(prompt).strip())