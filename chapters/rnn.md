---
needs: healthy-training
---
All the networks so far want an input of a fixed size. A photo has 224 by 224 pixels, and a table has nine columns. But a sentence can have three words or three hundred. The same is true for a piece of music, the prices of a share, or the heartbeat of a patient. And in all these cases the order matters. "The dog bit the man" and "The man bit the dog" have the same words and very different meanings.

A ==recurrent network== solves this in the way that you read a book. You read one word after the other, and you keep in mind what has happened so far. For about twenty years this was the standard way to work with text and speech. Today the transformer has replaced it in most places. Still, it is worth understanding, because its weaknesses are the reason why attention was invented.

## One cell that is used again and again

The network has a memory, which is just a vector of numbers. We call it the ==hidden state==, and we write $\mathbf{h}$. At the beginning it is full of zeros. Then for each word the network takes two things, the new word and the old memory, and makes a new memory out of them.

$$\mathbf{h}_t = \tanh(W \mathbf{x}_t + U \mathbf{h}_{t-1} + \mathbf{b})$$

Here $\mathbf{x}_t$ is the vector for the word number $t$. The important point is that $W$, $U$ and $\mathbf{b}$ are the same at every step. So a sentence with a hundred words needs no more weights than a sentence with two.

::: fig unroll
The same cell reads one word after the other. The coloured bars are its memory after each word.
:::

After the last word, the memory contains something about the whole sentence, and we can use it for a prediction, for instance whether a review is friendly or not. We can also make a prediction after every word, for example what the next word will be. That gives a language model, and the first good ones worked in this way.

```py run
import numpy as np
rng = np.random.default_rng(1)

words = "the dog bit the man".split()
vector = {w: rng.normal(size=4) for w in words}
W, U = rng.normal(size=(3, 4)), rng.normal(0, 0.5, size=(3, 3))

def read(sentence):
    h = np.zeros(3)
    for w in sentence.split():
        h = np.tanh(W @ vector[w] + U @ h)
    return h.round(2)

print(read("the dog bit the man"))
print(read("the man bit the dog"))
```

The two sentences have the same words, but they leave a different memory behind, because the order was different.

## Learning through time

To train it, we imagine that the loop is rolled out. A sentence with fifty words becomes a network with fifty layers, which all share the same weights. Then ordinary backpropagation works. This is called backpropagation through time.

You can already guess what goes wrong. Fifty layers one after another mean that the gradient is multiplied by the matrix $U$ fifty times on its way back, and also by the slope of the tanh, which is never more than 1. So it fades away, as we saw in [[healthy-training]]. The network has no trouble learning that a word depends on the one before it. But if the important word came thirty words earlier, almost no gradient reaches it, and the network never finds out that this word mattered.

Think of this sentence: "The books that my uncle brought from his long journey through the mountains last winter ... on the table." Is the missing word "is" or "are"? To know it, you have to remember the second word of the sentence.

## Gates that protect the memory

In 1997, Sepp Hochreiter and Jürgen Schmidhuber found a way out. The plain network writes over its whole memory at every step. Their network, the ==LSTM==, first asks whether it should.

An LSTM has a second memory, called the ==cell state==. You can picture it as a page in a notebook that is passed along from word to word. At each step, three small layers decide what happens to it. Each of them gives numbers between 0 and 1, one for every place in the memory, and because they let things through or stop them, they are called ==gates==.

- The forget gate says how much of the old memory is kept.
- The input gate says how much of the new information is written down.
- The output gate says how much of the memory is shown to the outside.

The heart of it is a single line.

$$\mathbf{c}_t = \mathbf{f} \odot \mathbf{c}_{t-1} + \mathbf{i} \odot \tilde{\mathbf{c}}_t$$

The sign $\odot$ means that we multiply number by number. $\mathbf{f}$ is the forget gate, $\mathbf{i}$ is the input gate, and $\tilde{\mathbf{c}}_t$ is the new information. If the forget gate is 1 and the input gate is 0, the memory goes through the step without any change. This holds for the gradient as well, which travels back without getting smaller. It is the same trick as the shortcut in the last chapters, only much older.

::: fig gate
One number in the memory of an LSTM over twelve words. The important word is the third one. Move the two gates for all the later words, and see whether it survives.
:::

There is a simpler version from 2014, the ==GRU==. It has only two gates and no second memory, and in most tasks it is about as good.

## A test of memory

We can measure the difference with a simple game. The network sees one letter out of four, and then a long row of random other signs. At the end it has to say what the first letter was. We let a plain network and a GRU play this game with different lengths.

```py torch
import torch
from torch import nn

def batch(length, n=128):
    first = torch.randint(0, 4, (n,))
    x = torch.randint(4, 10, (n, length))      # signs that mean nothing
    x[:, 0] = first
    return x, first

class Reader(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.vectors = nn.Embedding(10, 16)
        self.cell = kind(16, 32, batch_first=True)
        self.out = nn.Linear(32, 4)

    def forward(self, x):
        states, _ = self.cell(self.vectors(x))
        return self.out(states[:, -1])          # look at the last state

def play(kind, length):
    torch.manual_seed(0)
    model = Reader(kind)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(800):
        x, t = batch(length)
        loss = nn.functional.cross_entropy(model(x), t)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    x, t = batch(length, 2000)
    return (model(x).argmax(1) == t).float().mean().item()

print("length  plain   GRU")
for length in (5, 10, 20, 40):
    print(f"{length:6}  {play(nn.RNN, length):.2f}   {play(nn.GRU, length):.2f}")
```

Guessing gives 0.25. Both networks have a memory of 32 numbers, in which it would be easy to store one letter, and in the short games both of them win. With 20 signs the plain network is only guessing, because no useful gradient reaches it from the beginning of the row, while the GRU still makes no mistakes.

With 40 signs the GRU fails as well. How can that be, if it has gates to protect its memory? The gates themselves have to be learned, and at the start of the training they stand half open. So half of the memory is lost at every step, and after 40 steps nothing is left. There is an easy remedy. We can begin with gates that are nearly open. In an LSTM we do this by giving the forget gate a large bias at the start.

```py torch
class OpenLSTM(nn.LSTM):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        with torch.no_grad():
            self.bias_ih_l0[32:64] = 3.0      # the bias of the forget gates

print(f"ordinary LSTM         {play(nn.LSTM, 40):.2f}")
print(f"LSTM with open gates  {play(OpenLSTM, 40):.2f}")
```

The same network goes from pure guessing to a perfect score, only because it has a better start. This shows once more how much the first gradients matter.

The function `nn.Embedding(10, 16)` is new. It is a table with one row of 16 numbers for each of the ten signs, and it looks up the row for each sign. These numbers are weights and are learned like all others. We will come back to it in [[embeddings-and-position]].

## From one sentence to another

How would you translate a sentence with such a network? The answer of 2014 was to use two of them. The first one, the ==encoder==, reads the English sentence and packs it into its memory. The second one, the ==decoder==, starts with this memory and writes the French sentence, word by word. Each word that it writes becomes its next input.

This worked better than anybody had expected, but only for short sentences. The reason isn't hard to find. A whole sentence, short or long, has to fit into one vector of a few hundred numbers. Imagine that you have to read a page once, close the book, and then translate the page from memory. A human translator wouldn't work like this. She would look back at the original again and again, and each time at the part that she is translating at the moment.

This is what attention does. In the same year, Dzmitry Bahdanau and his colleagues let the decoder look back at all the states of the encoder and choose what it needs. We will study it in the next chapter.

## Why they were replaced

Recurrent networks have two problems. The first one is the memory, which has to hold everything in a fixed number of places. The second one is about the hardware. To calculate the state for word 500, you need the state for word 499, and for that one you need word 498. So the words have to be processed one after another, and a GPU that could do ten thousand things at the same time sits there and waits. The transformer looks at all the words at once, and this is the main reason why it could be trained on so much more text.

But recurrent networks have one great strength. The cost of the next word is always the same, no matter how long the text already is, and so is the memory they need. For very long inputs this is attractive. That is why researchers have brought the idea back in a new form, in models such as Mamba, which can be trained in parallel and still read with a memory of fixed size. Some recent language models mix a few attention layers with many layers of this kind.

You will still find LSTMs and GRUs in small devices, in speech recognition, and in the forecasting of sales or electricity, where the data is small and the model has to be light.

::: try
In the game, let the important letter appear at a random place and not always at the beginning. How does the network know which sign is important? Change `batch` and try it with length 40.
---
The important letters are the numbers 0 to 3 and the others are 4 to 9, so the network can learn to tell them apart. It has to open its input gate for the first kind and keep it closed for the second.

```py torch
def batch(length, n=128):
    first = torch.randint(0, 4, (n,))
    x = torch.randint(4, 10, (n, length))
    x[torch.arange(n), torch.randint(0, length, (n,))] = first
    return x, first

print(f"plain {play(nn.RNN, 40):.2f}   GRU {play(nn.GRU, 40):.2f}")
```

Now even the plain network does better than before, because sometimes the letter is close to the end, and the gradient can reach it.
:::

::: quiz
Q. A recurrent network reads a sentence with 10 words and then one with 100 words. How does the number of its weights change?
+ It doesn't change | Yes. The same cell is used for every word.
- It becomes ten times larger | Only the number of steps grows, and with it the time.
- It becomes larger, but only for the memory | The memory has a fixed size too.
Q. Why is it hard for a plain recurrent network to learn from words that are far back?
+ The gradient is multiplied again and again on its way back, and it fades | Yes. It is the problem of very deep networks, only along the time.
- The words are deleted from the training data | They are all there, but their influence can't be learned.
- The tanh can't process old words | The tanh treats all steps in the same way.
Q. The forget gate of an LSTM is 1 and the input gate is 0. What happens to the memory?
+ It stays exactly as it is | Yes. This is how the LSTM can remember something over many steps.
- It is deleted | For this, the forget gate would have to be 0. The name is a bit confusing.
- It is replaced by the new word | For this, the forget gate would be 0 and the input gate 1.
Q. What was the main reason why transformers replaced recurrent networks?
+ They can process all words at the same time, so they can be trained on much more text | Yes. A recurrent network has to wait for the word before.
- They need no gradients | They are trained with backpropagation like all others.
- They have fewer weights | They usually have far more.
:::
