---
needs: build-a-gpt, pretraining-data, functions-and-graphs
---
Imagine that you are responsible for the training of a large model. It will cost ten million dollars, and you have only one try. How large should the model be? How much text should it read? How many graphics cards do you need, and for how long? You can't simply try out a few versions and take the best one.

It turned out that you can do something nearly as good. You train many small models, which are cheap, and draw their results in a diagram. The points lie on a line that is so regular that you can extend it and read off the result of a model a thousand times larger. These lines are called ==scaling laws==, and they are the reason why companies dared to spend so much money.

## Our own small law

Let us see whether this is true. We train five models of different sizes on Shakespeare, all with the same number of steps, and measure the loss on the test text.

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
data = torch.tensor([letters.index(c) for c in text])
learn, test = data[:1_000_000], data[1_000_000:]

class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(),
                                 nn.Linear(4 * dim, dim))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, 4, -1).transpose(1, 2)
                   for t in self.qkv(self.norm1(x)).chunk(3, dim=-1))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(B, T, C))
        return x + self.mlp(self.norm2(x))

class GPT(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.tokens, self.places = nn.Embedding(65, dim), nn.Embedding(64, dim)
        self.blocks = nn.Sequential(Block(dim), Block(dim), Block(dim))
        self.norm, self.scores = nn.LayerNorm(dim), nn.Linear(dim, 65)

    def forward(self, ids):
        x = self.tokens(ids) + self.places(torch.arange(ids.shape[1]))
        return self.scores(self.norm(self.blocks(x)))

def batch(data, n=32):
    s = torch.randint(0, len(data) - 65, (n,))
    rows = torch.stack([data[i:i + 65] for i in s])
    return rows[:, :-1], rows[:, 1:]

results = []
for dim in (8, 16, 32, 64, 128):
    torch.manual_seed(0)
    model = GPT(dim)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for step in range(1500):
        for g in opt.param_groups:
            g["lr"] = 2e-3 * min(1, (step + 1) / 50, (1500 - step) / 750)
        x, y = batch(learn)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        t = [F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
             for x, y in (batch(test) for _ in range(100))]
    size = sum(w.numel() for w in model.parameters())
    results.append((size, sum(t) / len(t)))
    print(f"width {dim:3}  {size:7,} weights  test loss {results[-1][1]:.3f}")
```

Now look at these numbers in a diagram in which both axes are logarithmic, as you learned in [[functions-and-graphs]].

::: fig line
The five models of our experiment. On ordinary axes the points form a curve, and on logarithmic axes they lie close to a straight line.
:::

A straight line on such axes means a power law. If $N$ is the number of weights, the loss behaves like

$$L(N) \approx a \cdot N^{-b}$$

with some number $b$ that is quite small. So each time you multiply the size by ten, the loss falls by the same percentage. It never falls suddenly, but it doesn't stop falling either. For the large models people have measured such lines over more than six powers of ten.

One thing needs care. The loss can't fall below the real uncertainty of the language, because nobody can predict perfectly what a person will say next. Near this limit the line has to bend. And a lower loss doesn't tell you what the model will be able to do. A small step in the loss may bring no visible change, or the model may suddenly get a certain kind of exercise right.

## How much should it read?

A larger model has a lower loss, and so has a model that has read more. If your money is limited, you have to divide it between the two. For some time, people put nearly everything into size. GPT-3 from 2020 had 175 billion weights and read 300 billion tokens, which is less than two tokens for each weight.

In 2022, researchers at DeepMind trained more than 400 models of different sizes with different amounts of text, and found that this was out of balance. For a given amount of work, the best result comes when you read about 20 tokens for each weight. To show it, they trained a model called Chinchilla with only 70 billion weights on 1,400 billion tokens. It was better than models several times its size. Since then this rule has carried its name.

Today most models read far more than 20 tokens for each weight. Llama 3 with 8 billion weights read 15,000 billion tokens, which is nearly 1,900 for each weight. This isn't a mistake. The rule of Chinchilla only looks at the cost of the training. But a model is trained once and then used by millions of people. A small model that has read a lot costs more in the training than necessary, and it saves money every single day afterwards.

## How much work is it?

You can estimate the work of a training run on the back of an envelope. In the forward pass, each weight is used for each token once, in one multiplication and one addition. The backward pass takes about twice as much. So for $N$ weights and $D$ tokens the number of calculations is

$$\text{work} \approx 6 \cdot N \cdot D$$

Such a calculation with decimal numbers is called a ==FLOP==, short for floating point operation.

Take the largest Llama 3 model. It has 405 billion weights and read about 15.6 trillion tokens. That makes $6 \cdot 4.05 \cdot 10^{11} \cdot 1.56 \cdot 10^{13} \approx 3.8 \cdot 10^{25}$ calculations, and this is indeed the number that Meta has published.

A modern graphics card such as the H100 can do about $10^{15}$ of them in a second. In practice you reach perhaps 40% of this, because the card often waits for data or for other cards. Now you can calculate the time and the price.

::: fig cost
A calculator for training runs. It assumes graphics cards with a speed of an H100, which are really busy 40% of the time and cost 2.50 dollars per hour.
:::

```py run
def plan(weights, tokens, cards, speed=1e15, busy=0.4, price=2.5):
    work = 6 * weights * tokens
    hours = work / (speed * busy) / 3600
    print(f"{work:.1e} calculations, {hours:,.0f} card hours,",
          f"{hours / cards / 24:,.0f} days, {hours * price:,.0f} $")

plan(405e9, 15.6e12, cards=16_000)       # the largest Llama 3
plan(8e9, 160e9, cards=8)                # a small model of your own
```

The real training of the large one took about 54 days on 16,000 cards. Our estimate comes out in the right region, although we have used only one short formula.

## How large is a model in gigabytes?

This question comes up nearly every day, and the answer is a simple multiplication. Each weight is a number, and a number takes some bytes.

| Number format | Bytes per weight | 8 billion weights |
|---|---|---|
| 32 bits | 4 | 32 GB |
| 16 bits | 2 | 16 GB |
| 8 bits | 1 | 8 GB |
| 4 bits | 0.5 | 4 GB |

Most models are published with 16 bits, so you can take the number of billions, multiply it by two, and you have the gigabytes. To run the model you need a bit more memory for the KV cache.

The training needs much more. For every weight you have to store the weight itself, its gradient, and the two running averages of Adam. If all four have 32 bits, this makes 16 bytes per weight, and the activations for the backward pass come on top. So a model with 8 billion weights needs more than 128 GB for its training, and this doesn't fit on any single card that you can rent cheaply. How people solve this is the subject of [[sharded-training]].

## Thinking longer

Since 2024 there has been a second way to spend more calculations. Instead of making the model larger, you let it think longer before it answers. It writes a long chain of thoughts for itself, tries different ways, and checks its own steps. People have found that this follows similar lines. If you give the model ten times more time to think, its results in mathematics or programming get better by a similar amount each time. How a model learns to use this time is part of [[preferences]].

::: try
You have 5,000 dollars, and a card costs 2.50 dollars per hour. It does $10^{15}$ calculations per second and is busy 40% of the time. How large is the best model that you can train according to the rule of 20 tokens for each weight?
---
You get 2,000 hours. The work is $6 \cdot N \cdot 20 N = 120 N^2$, and from this you can calculate $N$.

```py run
work = 5000 / 2.5 * 3600 * 1e15 * 0.4
n = (work / 120) ** 0.5
print(f"{n / 1e9:.1f} billion weights, {20 * n / 1e9:.0f} billion tokens")
```

This would be a model about three times as large as the largest GPT-2 from 2019. In those days only a few laboratories in the world could afford such a training.
:::

::: quiz
Q. What does a scaling law allow you to do?
+ To predict the loss of a large model from the results of small ones | Yes. The points lie on a straight line when both axes are logarithmic.
- To predict what the model will say | It tells you something about the loss and nothing about single answers.
- To train a large model without a graphics card | It helps with the planning, but the work has to be done.
Q. GPT-3 had 175 billion weights and read 300 billion tokens. What would we say today?
+ It read far too little for its size | Yes. By the rule of Chinchilla it should have been 3,500 billion tokens.
- It read too much | It read less than two tokens for each weight.
- The two numbers don't have to fit together | For a given amount of work, there is a best balance.
Q. A model has 70 billion weights with 16 bits each. How much memory do the weights take?
+ 140 GB | Yes. Two bytes for each weight.
- 70 GB | This would be right for 8 bits.
- 1,120 GB | You counted bits and not bytes. Eight bits are one byte.
Q. Why are small models often trained on far more than 20 tokens for each weight?
+ They are cheaper to use afterwards, and this is worth the additional cost of the training | Yes. The rule only looks at the training.
- They forget what they read, so they have to read it again | They do repeat some texts, but this isn't the reason.
- The rule is wrong | It is right for the question that it answers.
:::
