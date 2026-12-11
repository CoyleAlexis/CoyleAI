import torch
import torch.nn as nn
from torch.nn import functional as F


class Head(nn.Module):
    #Single head attention
    def __init__(self, config, head_size):
        super().__init__()
        self.key = nn.Linear(config.num_embeddings, head_size, bias=False)
        self.query = nn.Linear(config.num_embeddings, head_size, bias=False)
        self.value = nn.Linear(config.num_embeddings, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(config.block_size, config.block_size)))

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, input):
        B,T,C = input.shape
        key = self.key(input)
        query = self.query(input)

        #Attention scores
        weight = query @ key.transpose(-2, -1) * key.shape[-1]**-0.5
        weight = weight.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        weight = F.softmax(weight, dim=-1)
        weight = self.dropout(weight)
        #Weights aggregation of values
        value = self.value(input)
        out = weight @ value
        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, config, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(config, head_size) for _ in range(num_heads)])
        self.projection = nn.Linear(config.num_embeddings, config.num_embeddings)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, input):
        out = torch.cat([h(input) for h in self.heads], dim=-1)
        out = self.projection(out)
        out = self.dropout(out)
        return(out)


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        num_embeddings = config.num_embeddings
        self.net = nn.Sequential(
            nn.Linear(num_embeddings, 4 * num_embeddings),
            nn.ReLU(),
            nn.Linear(4 * num_embeddings, num_embeddings),
            nn.Dropout(config.dropout)
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        head_size = config.num_embeddings // config.num_head
        self.self_attention = MultiHeadAttention(config, config.num_head, head_size)
        self.feed_forward = FeedForward(config)
        self.layer_norm1 = nn.LayerNorm(config.num_embeddings)
        self.layer_norm2 = nn.LayerNorm(config.num_embeddings)

    def forward(self, x):
        x = x + self.self_attention(self.layer_norm1(x))
        x = x + self.feed_forward(self.layer_norm2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        #Each token reads off the logits for the next token
        self.token_embedding_table = nn.Embedding(config.vocab_size, config.num_embeddings)
        self.position_embedding_table = nn.Embedding(config.block_size, config.num_embeddings)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.num_layer)])
        self.layer_norm_finish = nn.LayerNorm(config.num_embeddings)
        self.lang_model_head = nn.Linear(config.num_embeddings, config.vocab_size)

    def forward(self, inputs, targets=None):
        B, T = inputs.shape

        token_embeddings = self.token_embedding_table(inputs)
        position_embeddings = self.position_embedding_table(torch.arange(T, device=inputs.device))
        head_input = token_embeddings + position_embeddings #(B, T, C)
        head_input = self.blocks(head_input)
        head_input = self.layer_norm_finish(head_input)
        logits = self.lang_model_head(head_input)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    def generate(self, index, max_new_token):
        for _ in range(max_new_token):
            #Crop index so it fits block_size
            index_cropped = index[:, -self.config.block_size:]

            #Prediction
            logits, loss = self(index_cropped)
            logits = logits[:, -1, :]

            #Softmax for probabilities
            probs = F.softmax(logits, dim=-1)

            #Sample from distribution
            index_next = torch.multinomial(probs, num_samples=1)

            #Append sampled to current sequence
            index = torch.cat((index, index_next), dim=1)
        return index
