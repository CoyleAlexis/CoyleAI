import torch
from pathlib import Path
from dataclasses import asdict

from config import GPTConfig
from model import GPT
from tokenizer import encode, vocab_size

HERE = Path(__file__).parent

#Training data
with open(HERE / "data" / "train.txt", "r", encoding="utf-8") as file:
    text = file.read()

#Model settings come from config.py. vocab_size comes from the tokenizer
config = GPTConfig(vocab_size=vocab_size)

data = torch.tensor(encode(text), dtype = torch.long)
print(f"Tokens in data: {len(data)}")
train_quantity = int(0.9 * len(data))
train_data = data[:train_quantity]
val_data = data[train_quantity:]

#Training-only settings
learning_rate = 1e-3
batch_size = 16
nb_train_iter = 2000
eval_interval = 200
eval_iter = 20
#Check if GPU is available and supported otherwise uses cpu
device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = GPT(config).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
print(f"Parameters: {sum(p.numel() for p in model.parameters())}")


def get_batch(split):
    #Creates small batch of data with inputs (x) and targets (y)
    data = train_data if split == "train" else val_data
    index = torch.randint(len(data) - config.block_size, (batch_size,))
    x = torch.stack([data[i:i+config.block_size] for i in index])
    y = torch.stack([data[i+1:i+config.block_size+1] for i in index])
    x, y = x.to(device), y.to(device)
    return x,y


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iter)
        for k in range(eval_iter):
            X, Y = get_batch(split)
            logits, loss = model(X,Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


#Optimize
print(f"Used device: {device}")
print("Starting training...")
model.train()
completed_step = 0
checkpoint_path = HERE / "checkpoints" / "model.pt"
#Saves model even if theres a KeyboardInterupt
try:
    for iter in range(nb_train_iter):

        if iter % eval_interval == 0:
            losses = estimate_loss()
            print(f"Step {iter}: Train loss {losses['train']:.4f}, Val loss {losses['val']:.4f}")

        xb, yb = get_batch("train")
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        completed_step = iter + 1

except KeyboardInterrupt:
    print("\n Training stopped")

finally:
    print(f"Saving checkpoint at step: {completed_step}... ")
    checkpoint_path.parent.mkdir(exist_ok=True)
    #The config is saved with the weights so generate.py can rebuild the same model
    torch.save({"model": model.state_dict(),
                "config": asdict(config),
                "step": completed_step}, checkpoint_path)

losses = estimate_loss()
print(f"Final losses: Train {losses['train']:.4f}, Val {losses['val']:.4f}")