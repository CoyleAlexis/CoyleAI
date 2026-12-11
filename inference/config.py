from dataclasses import dataclass

@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 64
    num_embeddings: int = 128
    num_head: int = 4
    num_layer: int = 2
    dropout: float = 0.1
    def __post_init__(self):
            assert self.num_embeddings % self.num_head == 0, "num_embeddings must be divisible by num_head"