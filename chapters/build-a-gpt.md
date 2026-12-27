---
needs: transformer, tokenisation, embeddings-and-position, debugging-training
---
In this chapter you build your own language model, from the first line to the finished text. It will be very small, about a hundred thousand times smaller than the models that you can talk to on the internet. But it has the same parts, and it is trained in the same way. If you understand this chapter, there is no magic left in the word GPT.

GPT stands for "generative pre-trained transformer". Generative means that it writes, pre-trained means that it has first read a lot of text, and the transformer you already know.

## The text

Our model will read the plays of Shakespeare, about a million letters. To keep things simple, we don't use a tokeniser. Every letter is a token, and there are only 65 different ones, including the punctuation and the sign for a new line.

```py torch
import math
import torch
from torch import nn
import torch.nn.functional as F
from urllib.request import urlopen

url = ("https://raw.githubusercontent.com/karpathy/char-rnn/master/"
       "data/tinyshakespeare/input.txt")
text = urlopen(url).read().decode()
letters = sorted(set(text))
number = {c: i for i, c in enumerate(letters)}
data = torch.tensor([number[c] for c in text])

cut = int(0.9 * len(data))
train, test = data[:cut], data[cut:]
print(len(text), "letters,", len(letters), "different ones")
print(repr(text[:75]))
print(data[:20].tolist())
```

The last tenth of the text is the test set. The model will never be trained on it, so we can use it to see whether the model has learned something general or only knows the text by heart.

## A very simple rival

Before we build anything large, we need a baseline, as we said in [[debugging-training]]. The simplest language model looks only at the last letter. We count how often each letter follows each other letter, and that is the whole model. After a q there is nearly always a u, and after a comma there is nearly always a space.

```py torch
V = len(letters)
counts = torch.ones(V, V)
counts.index_put_((train[:-1], train[1:]), torch.tensor(1.0),
                  accumulate=True)
p = counts / counts.sum(dim=1, keepdim=True)
loss = -p[test[:-1], test[1:]].log().mean()
print(f"pure guessing         {math.log(V):.2f}")
print(f"only the last letter  {loss:.2f}")
```

These two numbers are our marks on the wall. A loss of 4.17 means that the model knows nothing, and our GPT has to get far below the second number to be worth the effort.

## Exercises for the model

One exercise is a random piece of the text with 129 letters. The first 128 are the input. The wanted output is the same piece, moved by one letter. So each piece contains 128 small exercises: after one letter, guess the second, after two letters, guess the third, and so on.

```py torch
def batch(data, n=32, length=128):
    start = torch.randint(0, len(data) - length - 1, (n,))
    rows = torch.stack([data[s:s + length + 1] for s in start])
    return rows[:, :-1], rows[:, 1:]

torch.manual_seed(1)
x, y = batch(train, n=1, length=24)
show = lambda ids: repr("".join(letters[i] for i in ids))
print("input ", show(x[0]))
print("wanted", show(y[0]))
```

## The model

This is the transformer that you know. We only write it a little shorter, and we choose small random numbers with a spread of 0.02 as starting weights, as GPT-2 did.

```py torch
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
    def __init__(self, vocab, dim=192, heads=6, layers=4, longest=128):
        super().__init__()
        self.longest = longest
        self.tokens = nn.Embedding(vocab, dim)
        self.places = nn.Embedding(longest, dim)
        self.blocks = nn.Sequential(*[Block(dim, heads)
                                      for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.scores = nn.Linear(dim, vocab, bias=False)
        for w in self.parameters():
            if w.dim() == 2:
                nn.init.normal_(w, std=0.02)

    def forward(self, ids):
        place = torch.arange(ids.shape[1], device=ids.device)
        x = self.tokens(ids) + self.places(place)
        return self.scores(self.norm(self.blocks(x)))

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
model = GPT(V).to(device)
print(f"{sum(w.numel() for w in model.parameters()):,} parameters")
x, y = batch(test)
first = F.cross_entropy(model(x.to(device)).flatten(0, 1),
                        y.to(device).flatten())
print(f"first loss {first.item():.2f}, expected {math.log(V):.2f}")
```

The first loss agrees with what we expect from a model that knows nothing. So we can go on.

## Training

Everything here comes from the earlier chapters. We use AdamW with a warm-up and a cosine schedule from [[optimisers]], and we cut off gradients that are too long. Every few hundred steps we measure the loss on the test text.

```py torch
steps, top = 3000, 1e-3
decay = [w for w in model.parameters() if w.dim() == 2]
rest = [w for w in model.parameters() if w.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                         {"params": rest, "weight_decay": 0.0}], lr=top)

def rate(step, warm=100):
    if step < warm:
        return top * (step + 1) / warm
    done = (step - warm) / (steps - warm)
    return top * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * done)))

@torch.no_grad()
def measure(data, times=20):
    total = 0.0
    for _ in range(times):
        x, y = batch(data)
        total += F.cross_entropy(model(x.to(device)).flatten(0, 1),
                                 y.to(device).flatten()).item()
    return total / times

for step in range(steps + 1):
    if step % 500 == 0:
        print(f"step {step:4}  training {measure(train):.3f}",
              f"  test {measure(test):.3f}")
    for g in opt.param_groups:
        g["lr"] = rate(step)
    x, y = batch(train)
    loss = F.cross_entropy(model(x.to(device)).flatten(0, 1),
                           y.to(device).flatten())
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

torch.save(model.state_dict(), "little-gpt.pt")
```

On the computer that made this page, which has two processor cores and no graphics card, this took about a quarter of an hour. With a graphics card, for example in Colab, it should be a matter of a minute or two.

## Letting it write

To write, we give the model a beginning, take the probabilities for the next letter, draw one letter at random according to these probabilities, and attach it. Then we do the same again.

```py torch
@torch.no_grad()
def write(start, n):
    ids = torch.tensor([[number[c] for c in start]], device=device)
    for _ in range(n):
        scores = model(ids[:, -model.longest:])[:, -1]
        p = F.softmax(scores, dim=-1)
        ids = torch.cat([ids, torch.multinomial(p, 1)], dim=1)
    return "".join(letters[i] for i in ids[0].tolist())

torch.manual_seed(5)
print(write("KING RICHARD:\n", 450))
```

Please think about this for a moment. We never told the model that there are words. It has found out by itself which letters make a word, that a name in capital letters is followed by a colon and a new line, that lines have a certain length, and that sentences begin with a capital letter. Most of the words are real English words, and many small groups of words make sense. The whole doesn't mean anything. For that, the model is too small, and it can only look back 128 letters.

::: fig growth
What the model writes at different moments of its training. Move the slider and watch how the text slowly comes to life.
:::

The order in which it learns is interesting. First it learns which letters are frequent, then which letters stand next to each other, then short words, then the shape of a play, and longer words at the end. Large models go through the same stages, and they simply continue much further.

## What is different in a large model?

Surprisingly little. A large model has tokens instead of letters, a few hundred billion weights instead of 1.8 million, and it reads many trillions of tokens. Some of the parts inside the block are replaced by better ones, and we look at these in [[modern-llms]]. The training runs on thousands of graphics cards, which is the subject of the eighth part of this book. And after the training it goes to a kind of school, where it learns to answer questions and to be useful. You will find this in [[fine-tuning]] and [[preferences]].

But the loop is the same. Take a piece of text, guess the next token, measure the surprise, go one step down the hill.

::: try
Our model has learned from only one author. Look at the loss on the training text and on the test text in the table. Is the model overfitting? What would you change if you wanted a better result, and in which order?
---
The training loss is lower than the test loss, and the gap grows during the training. So the model begins to learn parts of the plays by heart, but the test loss is still falling or flat at the end, and that means that we haven't gone too far.

The largest improvement would come from more text. A million letters is very little. After that, a larger model with a longer memory would help, and with more weights you would also need dropout, because the text is so short. If you have a graphics card, try `dim=384`, `heads=6`, `layers=6` and `longest=256` with a dropout of 0.2. This is known to bring the test loss to about 1.47.
:::

::: quiz
Q. The training pieces have 129 letters. How many exercises are in one piece?
+ 128 | Yes. After each of the first 128 letters, the model has to guess the next one.
- 1 | We would waste the other 127 guesses, which the model calculates anyway.
- 129 | For the last letter there is no next one in the piece.
Q. Why did we count pairs of letters before we built the GPT?
+ To have a simple model as a comparison | Yes. Without it we wouldn't know whether our loss is good.
- The GPT needs the counts as starting weights | It starts with random weights.
- To find out how many different letters there are | We knew this already from the first cell.
Q. How does the finished model write a text?
+ It draws one letter from its probabilities, attaches it, and starts again with the longer text | Yes. This is why a long answer takes longer than a short one.
- It writes all letters at the same time | It can only predict what comes directly after the text that is already there.
- It copies a passage from the plays | It could only do this if it had learned the plays by heart.
Q. What did we have to tell the model about English?
+ Nothing | Yes. Everything it knows comes from guessing the next letter.
- A list of words | It has never seen such a list.
- The rules of grammar | It has found some of them by itself.
:::
