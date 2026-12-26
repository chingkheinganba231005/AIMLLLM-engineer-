"""The little GPT from the book, with a function that loads its weights.

It was trained on the plays of Shakespeare, letter by letter. The chapter
"Building a small GPT" explains every line of it."""
import torch
from torch import nn
import torch.nn.functional as F

letters = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
number = {c: i for i, c in enumerate(letters)}


def encode(text):
    return torch.tensor([number[c] for c in text])


def decode(ids):
    return "".join(letters[int(i)] for i in ids)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.heads, -1).transpose(1, 2)
                   for t in self.qkv(x).chunk(3, dim=-1))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, T, C))


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attention = Attention(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(),
                                 nn.Linear(4 * dim, dim))

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, vocab=65, dim=192, heads=6, layers=4, longest=128):
        super().__init__()
        self.longest = longest
        self.tokens = nn.Embedding(vocab, dim)
        self.places = nn.Embedding(longest, dim)
        self.blocks = nn.Sequential(*[Block(dim, heads)
                                      for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.scores = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids):
        place = torch.arange(ids.shape[1], device=ids.device)
        x = self.tokens(ids) + self.places(place)
        return self.scores(self.norm(self.blocks(x)))


def load(path="little-gpt.pt"):
    model = GPT()
    weights = torch.load(path, weights_only=True)
    model.load_state_dict({k: v.float() for k, v in weights.items()})
    return model.eval()
