---
needs: rnn, vectors, information
---
Read this sentence: "The dog buried the bone, and later it forgot it." The word "it" appears twice. The first one is the dog, and the second one is the bone. You understood this without any effort. But how did you do it? When you came to the word "it", you looked back at the words before and picked the one that fits.

==Attention== is a way for a neural network to do the same. Each word may look at all the other words, decide how important each one is for it, and collect information from the important ones. This one idea is behind every large language model of today. So please take your time with this chapter. The mathematics is only the dot product and the softmax, and you know both of them already.

::: fig look
Tap on a word to see where it looks. The thicker the line, the more attention it pays. The numbers here were chosen by hand to show the idea.
:::

## Asking, matching and collecting

Imagine a library in which each book has a label on its spine. You come with a question in your mind, for example "something about the history of Manipur". You compare your question with all the labels. Most of them don't fit, a few fit a little, and one or two fit very well. Then you open the books that fit and read what is inside.

In attention, each word does all three of these things. It has a question, it has a label, and it has a content. These are three vectors, and they have special names.

- The ==query== is what this word is looking for.
- The ==key== is what this word offers to others, like the label on the book.
- The ==value== is the information that it hands over if somebody is interested.

Where do these vectors come from? Every word already has a vector $\mathbf{x}$ that describes it. We multiply it by three different matrices, and so we get three different vectors.

$$\mathbf{q} = W_Q\, \mathbf{x} \qquad \mathbf{k} = W_K\, \mathbf{x} \qquad \mathbf{v} = W_V\, \mathbf{x}$$

The three matrices are weights, and they are learned in the training. Nobody tells the network what a good question is.

Now one word wants to collect information. It takes its query and calculates the dot product with the key of every word in the sentence. A large result means that the question and the label fit well together. Then a softmax turns these scores into shares that add up to 1. Finally it takes the values of all words, multiplies each of them by its share, and adds them up. The result is a new vector for our word, which now contains something of the words around it.

::: fig steps
The whole calculation for one word in a sentence with four words. Press Next to go through it.
:::

## By hand, with matrices

In practice we do it for all words at the same time. If the vectors of the words are the rows of a matrix $X$, all queries together are $Q = X W_Q$, and in the same way we get $K$ and $V$. Then the whole attention fits into one line.

$$\text{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d}}\right) V$$

The product $Q K^\top$ has one row and one column for each word, and it holds the dot product of every query with every key. The softmax is taken over each row. We come to the $\sqrt{d}$ in a moment.

Let us build a small example in which we choose the matrices ourselves, so that we can see what happens. Each word is described by four numbers, which say whether it is an animal, a thing, an action, or a pronoun such as "it".

```py run
import numpy as np

words = ["dog", "buried", "bone", "it", "rotted"]
X = np.array([[1, 0, 0, 0],      # animal
              [0, 0, 1, 0],      # action
              [0, 1, 0, 0],      # thing
              [0, 0, 0, 1],      # pronoun
              [0, 0, 1, 0]], dtype=float)

W_K = np.eye(4)                  # the label says what the word is
W_V = np.eye(4)                  # and it hands over the same
W_Q = np.eye(4)                  # most words look for their own kind
W_Q[3] = [0, 1, 0, 0]            # but a pronoun looks for a thing
W_Q = W_Q * 8                    # a large factor makes a clear choice

def softmax(s):
    e = np.exp(s - s.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

Q, K, V = X @ W_Q, X @ W_K, X @ W_V
share = softmax(Q @ K.T / np.sqrt(4))
print("       ", *(f"{w:>7}" for w in words))
for w, row in zip(words, share):
    print(f"{w:7}", *(f"{v:7.2f}" for v in row))
print("new vector of 'it':", (share @ V)[3].round(2))
```

Look at the row of "it". Nearly all of its attention goes to "bone", and its new vector says that it is a thing. Before, the vector only said "I am a pronoun". Now the following layers know what is meant.

In a real network the vectors have hundreds of numbers, and nobody can say what a single one of them means. But the calculation is exactly this one.

## Why we divide by the root of d

Here $d$ is the number of entries in a query or a key. A dot product of two long vectors is a sum of many terms, and the more terms there are, the larger it tends to get.

```py run
rng = np.random.default_rng(0)
for d in (4, 64, 1024):
    q = rng.normal(size=(1000, 1, d))
    k = rng.normal(size=(1000, 10, d))
    s = (q * k).sum(axis=2)
    print(f"d = {d:4}   spread {s.std():5.1f}",
          f"  largest share {softmax(s).max(axis=1).mean():.2f}",
          f"  after dividing {softmax(s / np.sqrt(d)).max(axis=1).mean():.2f}")
```

For $d = 1024$ the scores are so far apart that the softmax gives nearly everything to a single word. Then the other words get no gradient, and the network can't find out whether one of them would have been better. After dividing by $\sqrt{d}$, the scores have the same size for every $d$, and the network starts with a gentle mixture. This is the same care for the size of numbers that we took in [[healthy-training]].

## Not looking into the future

A language model learns by guessing the next word. If a word could look at the words that come after it, it would simply read the answer. So we have to forbid it. Before the softmax we replace the scores of all later words by minus infinity. After the softmax their share is exactly zero. This is called a ==causal mask==.

::: fig mask
Each row shows where one word looks. With the mask, everything to the right of the diagonal is forbidden, and the remaining shares are spread again so that each row adds up to 1.
:::

The mask is also the reason why training is so fast. In one pass, a text with a thousand words gives a thousand exercises at the same time, because each word predicts the one after it, and no word can cheat.

If the model only has to understand a finished text, for example to sort emails, we leave the mask out, and each word may look in both directions.

## Several heads

A word needs different things from its neighbours. The word "it" wants to know what it stands for, but perhaps it also wants to know which verb belongs to it. With one set of shares it can do only one of these things well. So we let several attentions run side by side, and each has its own three matrices. They are called ==heads==.

::: fig heads
Four heads that have learned four different habits. Heads like these have been found in real models, but the numbers in this picture were chosen by hand.
:::

To keep the cost the same, the vectors are split up. If each word has a vector with 512 numbers and there are 8 heads, then each head works with 64 of them. At the end the 8 results are put side by side again, and one more matrix mixes them.

Here is the whole thing in PyTorch, as it is found in most language models. The function `scaled_dot_product_attention` does the formula from above, in a version that is highly optimised for the GPU.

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

    def forward(self, x):                       # x: batch, words, dim
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        # split into heads: batch, heads, words, dim per head
        q, k, v = (t.view(B, T, self.heads, C // self.heads).transpose(1, 2)
                   for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(B, T, C)  # put the heads together
        return self.out(y)

layer = SelfAttention(dim=64, heads=8)
x = torch.randn(2, 10, 64)
print(layer(x).shape)

# does the mask work? change the last word and see what else changes
z = x.clone()
z[:, -1] += 1
print((layer(x) - layer(z)).abs().sum(dim=(0, 2)) > 1e-6)
```

The last test is a good habit. Only the last position notices that the last word has changed, so no word can see the future.

## The memory game again

In the last chapter the recurrent networks had trouble when the important letter was 40 signs back. Let us give the same game to a small attention layer, and make the row 400 signs long.

```py torch
class Look(nn.Module):
    def __init__(self):
        super().__init__()
        self.vectors = nn.Embedding(10, 32)
        self.query = nn.Parameter(torch.randn(32))
        self.key, self.value = nn.Linear(32, 32), nn.Linear(32, 32)
        self.out = nn.Linear(32, 4)

    def forward(self, x):
        x = self.vectors(x)
        share = torch.softmax(self.key(x) @ self.query / 32 ** 0.5, dim=1)
        return self.out((share[:, :, None] * self.value(x)).sum(dim=1)), share

def batch(length, n=128):
    first = torch.randint(0, 4, (n,))
    x = torch.randint(4, 10, (n, length))
    x[:, 0] = first
    return x, first

torch.manual_seed(0)
model = Look()
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
for step in range(1, 601):
    x, t = batch(400)
    scores, share = model(x)
    loss = F.cross_entropy(scores, t)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 200 == 0:
        right = (scores.argmax(1) == t).float().mean().item()
        print(f"step {step}  right {right:.2f}",
              f" attention on the first sign {share[:, 0].mean().item():.2f}")
```

After 600 steps it makes no more mistakes, although the letter is 400 signs back. For attention the distance doesn't matter. The first sign is only one step away, just like the last one, and the gradient goes straight to it.

## The price

Every word is compared with every other word. For a text with a thousand words this makes a million comparisons, and for a hundred thousand words it makes ten billion. If the text becomes ten times longer, the work becomes a hundred times larger. A lot of clever engineering goes into making this cheaper, and we will see some of it in [[modern-llms]] and [[fast-pytorch]].

There is one more thing that attention doesn't know, and that is the order of the words. If you shuffle the words, the dot products stay the same, and without the mask the results would only be shuffled too. "The dog bit the man" would be the same as "The man bit the dog". So we have to tell the network where each word stands, and we will do that in [[embeddings-and-position]].

What we have seen here is called ==self-attention==, because the words of one text look at each other. If the queries come from one text and the keys and values from another, it is called ==cross-attention==. A translation model uses it to look at the original sentence while it writes the new one, and a model that makes pictures uses it to look at your description.

::: try
In the NumPy example, change the matrix `W_Q` so that the word "it" looks for an animal. Then change it so that it looks for an animal and a thing with equal strength. What does its new vector look like?
---
```py run
for wish in ([1, 0, 0, 0], [1, 1, 0, 0]):
    W_Q[3] = np.array(wish) * 8
    share = softmax(X @ W_Q @ K.T / np.sqrt(4))
    print(share[3].round(2), (share @ V)[3].round(2))
```

In the second case the attention is split between "dog" and "bone", and the new vector is a mixture of both, half animal and half thing. Attention doesn't have to decide for one word.
:::

::: quiz
Q. What does a large dot product between a query and a key mean?
+ What one word is looking for fits what the other word offers | Yes. So this word will get a large share of the attention.
- The two words are close to each other in the sentence | The position doesn't appear in the dot product at all.
- The two words are the same | They can be completely different, like "it" and "bone".
Q. Why does a language model need a causal mask?
+ Without it, each word could see the next word, which it is supposed to predict | Yes. The training loss would be wonderful, and the model would be useless.
- To save half of the calculation | It could save some work, but this isn't the reason.
- Because words that come later are less important | They can be very important, but when the model writes, they don't exist yet.
Q. A text becomes three times longer. How much more work is the attention?
+ About nine times | Yes. Every word is compared with every other word, so the work grows with the square of the length.
- About three times | This is true for a recurrent network.
- The same, because everything is done in parallel | It may finish faster on a GPU, but the amount of work still grows.
Q. Why do we use several heads?
+ Each head can look for something different | Yes. One may look at the word before, and another at the noun that a pronoun stands for.
- To have a spare one if a head breaks | Nothing can break here.
- One head for each word | The number of heads is fixed and has nothing to do with the length of the text.
:::
