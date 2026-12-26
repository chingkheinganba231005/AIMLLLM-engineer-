---
needs: build-a-gpt, generating-text
---
The GPT that we have built follows the plan of GPT-2 from 2019. If you open the code of a language model from today, you will recognise nearly everything. But a few parts have been exchanged, and in job interviews people like to ask about them. In this chapter we go through these changes one after another. Each of them has a clear reason. It makes the model faster, or it saves memory, or it lets the model read longer texts.

## Small changes inside the block

The first change is the normalisation. Layer normalisation subtracts the mean and divides by the spread. It turned out that the first half isn't needed. ==RMSNorm== only divides by the typical size of the numbers and multiplies by a learned factor.

$$\text{RMSNorm}(\mathbf{x}) = \mathbf{g} \odot \frac{\mathbf{x}}{\sqrt{\text{mean}(\mathbf{x}^2)}}$$

The second change is in the MLP. The old one widens the vector, applies GELU, and makes it narrow again. The new one, called ==SwiGLU==, calculates two different wide vectors from the input. One of them goes through a smooth activation function and then acts like a row of taps, which let the numbers of the other vector through or hold them back.

$$\text{SwiGLU}(\mathbf{x}) = W_3 \big( \text{SiLU}(W_1 \mathbf{x}) \odot W_2 \mathbf{x} \big)$$

Here SiLU is a function that looks much like GELU, and $\odot$ again means that we multiply number by number. You may know this from the gates of the LSTM in [[rnn]]. Since there are three matrices now and not two, the hidden layer is made narrower, so that the number of weights stays about the same.

Then the bias terms have disappeared from all the layers, because they don't help. And the table of positions has been replaced by RoPE, as you saw in [[embeddings-and-position]].

Here is the new block. The attention contains one more change, which I explain below.

```py torch
import math
import torch
from torch import nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.g = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self.g * x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()

class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(dim, hidden, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))

def turn(x, base=10000):                 # RoPE for batch, heads, words, dim
    T, d = x.shape[-2:]
    angle = torch.arange(T)[:, None] * base ** (-torch.arange(0, d, 2) / d)
    a, b = x[..., 0::2], x[..., 1::2]
    c, s = angle.cos(), angle.sin()
    return torch.stack([a * c - b * s, a * s + b * c], dim=-1).flatten(-2)

class GroupedAttention(nn.Module):
    def __init__(self, dim, heads, groups):
        super().__init__()
        self.heads, self.groups, self.size = heads, groups, dim // heads
        self.q = nn.Linear(dim, heads * self.size, bias=False)
        self.kv = nn.Linear(dim, 2 * groups * self.size, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q = self.q(x).view(B, T, self.heads, self.size).transpose(1, 2)
        k, v = (t.view(B, T, self.groups, self.size).transpose(1, 2)
                for t in self.kv(x).chunk(2, dim=-1))
        q, k = turn(q), turn(k)
        each = self.heads // self.groups       # queries that share a key
        k, v = k.repeat_interleave(each, 1), v.repeat_interleave(each, 1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, T, C))

class ModernBlock(nn.Module):
    def __init__(self, dim, heads, groups, hidden):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.attention = GroupedAttention(dim, heads, groups)
        self.mlp = SwiGLU(dim, hidden)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.mlp(self.norm2(x))
```

## Sharing the keys and values

In [[generating-text]] you saw that the KV cache takes a lot of memory. It holds one key and one value for each token, in every head of every layer. For long texts it can become larger than the model itself.

So people asked whether every head really needs its own keys and values. Each head has its own question, but perhaps several of them can look at the same labels. In ==grouped-query attention==, or GQA, the query heads form groups, and all the heads in a group share one set of keys and values.

::: fig groups
Eight query heads, and the key and value heads that they use. The number shows how much memory the cache needs for one token in a model with 32 layers.
:::

If there is only one set for all the heads, it is called multi-query attention. This saves the most memory, but the model gets a little worse. With groups of four you lose almost nothing. Llama 3.1 with 8 billion weights has 32 query heads and 8 heads for the keys and values.

DeepSeek found another way, which is called multi-head latent attention. There, the keys and values are squeezed into one short vector, only this vector is stored, and it is unfolded again when it is needed.

## Not everybody has to look at everything

The attention gets expensive for long texts. But many heads look only at the words nearby anyway. So some models use two kinds of layers. In most layers, each token sees only the last few thousand tokens, which is called ==sliding window attention==. In every fifth or sixth layer it sees the whole text. In this way information can still travel over long distances, and the cost is much lower. Other models mix attention with layers that work like the recurrent networks from [[rnn]].

## Many experts

The largest change is the ==mixture of experts==, or MoE. In an ordinary model, every token goes through all the weights. But why should the knowledge about chemistry be used for a poem?

In a mixture of experts, the MLP of each block is replaced by many small MLPs, the experts, for example 256 of them. In front of them sits a small layer, the ==router==. It looks at each token and chooses the 8 experts that fit best. Only these 8 do any work, and their results are added up, weighted by how sure the router was.

::: fig experts
Eight experts, of which each token uses two. Tap on a token. The choices in this picture are invented, and in real models it is rarely so easy to say what an expert is good at.
:::

So such a model has two sizes. DeepSeek-V3 has 671 billion weights, and all of them have to lie in memory. But for each token only 37 billion are used. It knows as much as a large model, and it answers nearly as fast as a small one.

There is a danger. In the beginning, some experts are a bit better by chance, so the router chooses them more often, so they learn more, and in the end a few of them do all the work. To prevent this, the training contains a rule that rewards an even distribution.

Two words of warning. The experts don't have subjects like the teachers in a school. When people looked at which tokens go to which expert, they often found simple patterns, such as punctuation, numbers or certain word endings. And a mixture of experts is only cheaper to calculate. You still need enough memory for all the weights.

## Old and new side by side

| | GPT-2 small, 2019 | Llama 3.1 8B, 2024 | DeepSeek-V3, 2024 |
|---|---|---|---|
| weights | 124 million | 8 billion | 671 billion, 37 in use |
| layers | 12 | 32 | 61 |
| width | 768 | 4,096 | 7,168 |
| vocabulary | 50,257 | 128,256 | 129,280 |
| longest text | 1,024 | 131,072 | 131,072 |
| normalisation | LayerNorm | RMSNorm | RMSNorm |
| MLP | GELU | SwiGLU | SwiGLU, 256 experts |
| position | learned table | RoPE | RoPE |
| keys and values | one per head | shared by 4 heads | squeezed |

Look at the row with the layers. The models didn't get much deeper. They got much wider, and above all they have read far more text.

You can now work out the size of such a model from its settings, and this is a popular interview question.

```py run
def weights(vocab, dim, layers, heads, groups, hidden, tied=False):
    size = dim // heads
    attention = dim * heads * size + 2 * dim * groups * size + dim * dim
    mlp = 3 * dim * hidden
    block = attention + mlp + 2 * dim             # two RMSNorms
    return layers * block + dim + vocab * dim * (1 if tied else 2)

n = weights(vocab=128256, dim=4096, layers=32, heads=32, groups=8,
            hidden=14336)
print(f"{n:,}")
```

This is the exact number of weights of Llama 3.1 8B.

## Does it matter?

Let us train the old and the new kind on Shakespeare. Both get about the same number of weights and the same exercises.

```py torch
from urllib.request import urlopen
url = ("https://raw.githubusercontent.com/karpathy/char-rnn/master/"
       "data/tinyshakespeare/input.txt")
text = urlopen(url).read().decode()
letters = sorted(set(text))
data = torch.tensor([letters.index(c) for c in text])
learn, test = data[:1_000_000], data[1_000_000:]

class OldBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(),
                                 nn.Linear(4 * dim, dim))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.heads, -1).transpose(1, 2)
                   for t in self.qkv(self.norm1(x)).chunk(3, dim=-1))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(B, T, C))
        return x + self.mlp(self.norm2(x))

class Model(nn.Module):
    def __init__(self, new, dim=128, heads=4, layers=4, longest=128):
        super().__init__()
        self.tokens = nn.Embedding(65, dim)
        self.places = None if new else nn.Embedding(longest, dim)
        self.blocks = nn.Sequential(*[
            ModernBlock(dim, heads, 2, 368) if new else OldBlock(dim, heads)
            for _ in range(layers)])
        self.norm = RMSNorm(dim) if new else nn.LayerNorm(dim)
        self.scores = nn.Linear(dim, 65, bias=False)
        for w in self.parameters():
            if w.dim() == 2:
                nn.init.normal_(w, std=0.02)

    def forward(self, ids):
        x = self.tokens(ids)
        if self.places is not None:
            x = x + self.places(torch.arange(ids.shape[1]))
        return self.scores(self.norm(self.blocks(x)))

def batch(data, n=32, length=128):
    s = torch.randint(0, len(data) - length - 1, (n,))
    rows = torch.stack([data[i:i + length + 1] for i in s])
    return rows[:, :-1], rows[:, 1:]

for new in (False, True):
    torch.manual_seed(0)
    model = Model(new)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    row = []
    for step in range(1, 801):
        x, y = batch(learn)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 200 == 0:
            with torch.no_grad():
                t = [F.cross_entropy(model(x).flatten(0, 1), y.flatten())
                     for x, y in (batch(test) for _ in range(20))]
            row.append(torch.stack(t).mean().item())
    size = sum(w.numel() for w in model.parameters())
    print("new" if new else "old", f"{size:,} weights  test loss after",
          "200, 400, 600, 800 steps:", [round(v, 2) for v in row])
```

The new model learns much faster here, although it even has a few weights less. This is a small experiment with a short training, so you shouldn't take the size of the difference too seriously. But it points in the same direction as the results of the large laboratories. If you want to know which of the changes helps the most, take them out one by one, as in the ablation studies of [[reading-papers]].

::: try
A model has 80 layers, a width of 8,192, 64 query heads, 8 key and value heads, a hidden size of 28,672 and a vocabulary of 128,256. How many weights does it have? And how much memory does its KV cache need for a text with 10,000 tokens, if each number takes 2 bytes?
---
Each head has $8192 / 64 = 128$ numbers. For each token, every layer stores 8 keys and 8 values of this size.

```py run
print(f"{weights(128256, 8192, 80, 64, 8, 28672):,}")
per_token = 2 * 80 * 8 * 128 * 2
print(per_token, "bytes for each token,",
      per_token * 10_000 / 1e9, "GB for 10,000 tokens")
```

This is Llama 3 with 70 billion weights. If every query head had its own keys and values, the cache would be eight times as large.
:::

::: quiz
Q. What does grouped-query attention save?
+ Memory for the keys and values in the cache | Yes. Several query heads share the same ones.
- Memory for the vocabulary | The table of the tokens isn't changed.
- Layers | The number of layers stays the same.
Q. A mixture-of-experts model has 671 billion weights and uses 37 billion for each token. What do you need to run it?
+ Memory for all 671 billion, but only the work of about 37 billion for each token | Yes. Any expert may be needed for the next token.
- Memory for 37 billion | The router chooses again for every token, so all the experts have to be ready.
- As much work as for an ordinary model with 671 billion weights | The unused experts do no work.
Q. What is the difference between LayerNorm and RMSNorm?
+ RMSNorm doesn't subtract the mean | Yes. It only divides by the typical size, and this works just as well.
- RMSNorm averages over the batch | This would be batch normalisation.
- RMSNorm has no learned weights | It still has one learned factor for each entry.
Q. Why is the hidden layer of SwiGLU usually narrower than in the old MLP?
+ It has three matrices, and the number of weights should stay about the same | Yes. That makes the comparison fair and keeps the cost equal.
- Narrow layers learn faster | This isn't the reason.
- The activation function only works with few numbers | It is applied to each number separately and works with any width.
:::
