---
needs: attention, healthy-training
---
In 2017, eight researchers at Google published a paper about translation. Its title was "Attention Is All You Need", and it described a network without any recurrent parts, which they called the ==transformer==. It was better than everything before it, and it could be trained in a fraction of the time. A year later others found out that the same network could learn to write. Today it is behind ChatGPT, Claude, Gemini and nearly every other language model, and also behind many systems for pictures, speech and proteins.

The surprising thing is how simple it is. A transformer is one block, repeated many times. And you already know every part of this block from the last chapters.

## The block

A block has two parts. In the first part, the words talk to each other. In the second part, each word thinks for itself.

::: fig block
One block of a transformer. The vertical line is the main road from the chapter on healthy networks, and the two parts add their results to it.
:::

The first part is the attention from [[attention]]. Here every word collects information from the other words. This is the only place in the whole network where information moves from one word to another.

The second part is an ordinary small network with one hidden layer, as in [[neural-networks]]. It is applied to every word separately, with the same weights for all of them. Its hidden layer is usually four times as wide as the vector of the word. In papers it is called the feed-forward network or the ==MLP==.

Around each part there are the two repairs from [[healthy-training]]. Before each part the numbers are normalised, and after each part the result is added to what was there before. In formulas, a block does this:

$$\begin{aligned} \mathbf{x} &\leftarrow \mathbf{x} + \text{Attention}(\text{Norm}(\mathbf{x})) \\ \mathbf{x} &\leftarrow \mathbf{x} + \text{MLP}(\text{Norm}(\mathbf{x})) \end{aligned}$$

You can imagine that each word has its own page of notes, and all the notes are passed from block to block. The attention lets each word read the pages of the others and write something down on its own page. The MLP looks at one page and adds a conclusion. Nothing is ever deleted, things are only added. In the beginning the page of the word "bank" says only "bank". After a few blocks it may say that this is a bank by a river, that it is the subject of the sentence, and that a verb should follow soon.

What does the MLP do in detail? It contains about two thirds of all the weights, and it seems that a large part of what the model knows is stored there. If a page says "capital" and "France", some neurons in an MLP react to this combination and write "Paris" on the page. This picture is a simplification, but experiments in which such neurons were changed have shown that there is truth in it.

## From words to words

Now we can put the whole language model together. The words come in as numbers, one for each entry in a vocabulary. A table gives a vector for each of them. Another vector is added that says at which place the word stands. Then the vectors go through all the blocks. At the end there is one more normalisation and one ordinary layer, which gives a score for every word of the vocabulary. A softmax turns the scores into probabilities for the next word.

This is the complete code of a small one. It uses the class `SelfAttention` from the last chapter.

```py torch
import torch
from torch import nn
import torch.nn.functional as F

class SelfAttention(nn.Module):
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
        self.attention = SelfAttention(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(),
                                 nn.Linear(4 * dim, dim))

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class Transformer(nn.Module):
    def __init__(self, vocab, dim, heads, layers, longest):
        super().__init__()
        self.words = nn.Embedding(vocab, dim)
        self.places = nn.Embedding(longest, dim)
        self.blocks = nn.Sequential(*[Block(dim, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.scores = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids):                       # ids: batch, words
        place = torch.arange(ids.shape[1])
        x = self.words(ids) + self.places(place)
        return self.scores(self.norm(self.blocks(x)))
```

That is about forty lines. The large models of today have a few parts replaced by better ones, and you will see them in [[modern-llms]], but the plan is the same.

## A first task

Let us find out whether it can learn something. We show it eight random digits and a sign that means "now you", and it has to write the same digits in the reverse order. There is no rule in the program that tells it how to do this.

```py torch
def batch(n=128, length=8):
    digits = torch.randint(0, 10, (n, length))
    go = torch.full((n, 1), 10)                   # the sign for "now you"
    return torch.cat([digits, go, digits.flip(1)], dim=1)

torch.manual_seed(0)
model = Transformer(vocab=11, dim=64, heads=4, layers=2, longest=17)
print(sum(p.numel() for p in model.parameters()), "parameters")
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

for step in range(1, 601):
    x = batch()
    scores = model(x[:, :-1])                     # all but the last sign
    want = x[:, 1:]                               # the same, one further on
    loss = F.cross_entropy(scores[:, 8:].reshape(-1, 11),
                           want[:, 8:].reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()
    if step in (1, 100, 200, 400, 600):
        print(f"step {step:3}  loss {loss.item():.3f}")
```

Look at the two lines with `x[:, :-1]` and `x[:, 1:]`. The input is the row without its last sign, and the wanted output is the same row, moved by one. So at each place the model has to say what comes next. This little shift is how every language model is trained.

Now we let it write. We give it the eight digits and the sign, take the digit with the highest score, attach it to the row, and ask again.

```py torch
x = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6, 10]])
with torch.no_grad():
    for _ in range(8):
        x = torch.cat([x, model(x)[:, -1:].argmax(-1)], dim=1)
print(x[0, 9:].tolist())
```

## How many weights?

It is useful to be able to estimate the size of a model in your head. Let $d$ be the length of the vector for a word. The attention has four matrices of size $d \times d$, namely three for the queries, keys and values, and one at the end. The MLP has one of size $d \times 4d$ and one of size $4d \times d$. Together this is $4d^2 + 8d^2 = 12d^2$ for each block. In addition there is the table with the vectors for the words.

::: fig count
The size of a transformer with a vocabulary of 50,257. With 12 layers and a width of 768 you get GPT-2 small, which has 124 million parameters.
:::

If you make the vectors twice as wide, the model becomes four times as large. If you use twice as many layers, it only becomes twice as large.

At the end of the network we need a matrix that turns a vector into scores for all words. The table at the beginning does the opposite. It turns words into vectors. Many models use the same matrix for both, which is called ==weight tying==, and this saves a lot of weights in small models.

## Three kinds of transformers

The model above is a ==decoder==. It has the causal mask and writes from left to right. GPT, Claude, Llama and most other language models are of this kind.

If we leave out the mask, we get an ==encoder==. Each word can look in both directions, so it understands the text better, but the model can't write. BERT is the famous example. It was trained by hiding some of the words and letting the model guess them. Encoders are smaller and faster, and they are still a good choice when you want to sort texts, find names in them, or search.

The original transformer had both. An encoder reads the English sentence, a decoder writes the French one, and in each block the decoder looks at the encoder through cross-attention. T5 and the speech model Whisper are built in this way.

::: fig kinds
Which words can see which other words in the three kinds.
:::

## Not only for words

A transformer doesn't care whether its vectors come from words. We can cut a photo into squares of 16 by 16 pixels, write the pixels of each square in a row, and turn them into a vector with one matrix. Then the photo is a sentence with 196 words, and an ordinary encoder can read it. This is called a ==vision transformer==.

::: fig patches
A picture is cut into pieces, and the pieces are read like the words of a sentence.
:::

Compared with the convolutional networks of [[cnn]], it has less knowledge built in. Nobody tells it that neighbouring squares belong together, so it has to learn this from the data. With few photos it is worse, and with many millions of photos it is better. Models that understand both text and photos put the squares and the words into the same row.

::: try
Change the task. The model should write the digits in increasing order, so that 3 1 4 1 becomes 1 1 3 4. Only one line in `batch` has to be changed. Is it easier or harder than reversing?
---
Replace `digits.flip(1)` by `digits.sort(1).values`.

```py torch
def batch(n=128, length=8):
    digits = torch.randint(0, 10, (n, length))
    go = torch.full((n, 1), 10)
    return torch.cat([digits, go, digits.sort(1).values], dim=1)

torch.manual_seed(0)
model = Transformer(vocab=11, dim=64, heads=4, layers=2, longest=17)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
for step in range(1, 601):
    x = batch()
    loss = F.cross_entropy(model(x[:, :-1])[:, 8:].reshape(-1, 11),
                           x[:, 9:].reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()
    if step in (100, 200, 400, 600):
        print(f"step {step:3}  loss {loss.item():.3f}")
```

Sorting takes the network a little longer than reversing, as you can see from the loss after 100 steps. But nothing else had to be changed. The same network learns both tasks, because the task is only in the data.
:::

::: quiz
Q. In which part of a block does information move from one word to another?
+ Only in the attention | Yes. The MLP looks at every word separately.
- Only in the MLP | The MLP works on one word at a time and never sees its neighbours.
- In both parts | The MLP has no access to the other words.
Q. A model has vectors of length 1,000. About how many weights does one block have?
+ 12 million | Yes, $12 d^2$ with $d = 1000$.
- 12 thousand | You have to square the length.
- 1 billion | This would be $d^3$, and nothing in the block grows like that.
Q. During the training, what is the wanted output for an input such as "the dog buried the"?
+ "dog buried the bone", the same text moved by one word | Yes. At each place the model should say what comes next.
- Only "bone" | The last place should give "bone", but the other places are exercises too, and we don't want to waste them.
- The same text | Copying the input would teach it nothing.
Q. You want to sort emails into five groups, and you never need to write text. Which kind fits best?
+ An encoder | Yes. Each word may look in both directions, and the model can be small and fast.
- A decoder, because encoders are out of date | A decoder works too, but encoders are still very good at such tasks.
- An encoder and a decoder together | You need the second half only if a new text has to be written.
:::
