---
needs: optimisers, distributions, overfitting
---
For many years people knew that deeper networks should be able to do more, and yet nobody could train them. A network with three layers learned well. If you added thirty more, it learned nothing at all, and the loss just stayed where it was. Today we train networks with hundreds of layers without much trouble. The change came from a handful of small ideas, and most of them take only one line of code. In this chapter we look at why deep networks get sick, and at the medicine that is used in nearly every modern model.

## A signal that fades or explodes

Imagine a line of thirty children who pass on a whispered sentence. If every child speaks a little more quietly than the one before, the last child hears nothing. If every child speaks a little louder, the last one is screaming. Only if each child keeps about the same volume does the sentence arrive.

The same happens with numbers in a deep network. Every layer multiplies its input by a weight matrix. If this makes the numbers a bit smaller each time, say by a factor of 0.7, then after thirty layers they have been multiplied by $0.7^{30}$, which is about 0.00002. If each layer makes them larger by a factor of 1.4, the result is about 24,000.

::: fig signal
How large the numbers are after each of the 30 layers. Move the slider, which changes the size of the random starting weights, and then try the two repairs.
:::

The gradients have the same problem on their way back, because in the backward pass they are multiplied by the same matrices. When the gradients become so small that the first layers learn nothing, we speak of ==vanishing gradients==. When they become so large that the weights jump wildly, they are called ==exploding gradients==.

## Good starting weights

The weights are random at the beginning, but we can choose how large the random numbers are. Let us find the right size.

A neuron adds up $n$ products, one for each input. If the weights and the inputs are independent and have a mean of zero, the variances add up, as you saw in [[distributions]]. So the variance of the sum is

$$\operatorname{Var}(z) = n \cdot \operatorname{Var}(w) \cdot \operatorname{Var}(x)$$

We want the output to be as large as the input, so $n \cdot \operatorname{Var}(w)$ has to be 1, and the variance of the weights should be $1/n$. If a ReLU comes afterwards, it throws away the negative half, and to make up for this we take $2/n$. This rule is called ==He initialisation==, or Kaiming initialisation, after the researcher Kaiming He. The older rule for tanh, which has no factor of 2, is known as Xavier initialisation.

```py run
import numpy as np
rng = np.random.default_rng(0)
x = rng.normal(size=(200, 256))

for name, size in [("too small", 0.05), ("He", np.sqrt(2 / 256)),
                   ("too large", 0.15)]:
    h = x
    spread = []
    for layer in range(1, 31):
        W = rng.normal(0, size, (256, 256))
        h = np.maximum(0, h @ W)
        if layer % 10 == 0:
            spread.append(h.std())
    print(f"{name:10}", *(f"{s:12.6f}" for s in spread))
```

The three columns show how much the numbers spread after 10, 20 and 30 layers. The weights in the three cases don't differ by much, and yet the results are worlds apart. PyTorch chooses a sensible size by itself for its ready-made layers, so in daily work you rarely think about it. But if you create weights with `torch.randn`, you have to scale them yourself.

There is one starting value that never works, and that is zero for all the weights. Then all neurons in a layer calculate the same thing, get the same gradient, and stay the same for ever.

## Normalisation

A good start helps, but the weights change during the training, and after a while the numbers may drift away again. So we put a layer into the network that brings the numbers back to a good size every time they pass. It subtracts the mean and divides by the standard deviation, just as we did with the features of a table in [[features-and-leakage]]. After that it multiplies by a weight and adds another one, both of them learned, so that the network can still choose a different size if it needs one.

The question is over which numbers we take the mean.

::: fig norms
Each row is one example of the batch and each column is one feature. Tap on a number to see which numbers are averaged together with it.
:::

==Batch normalisation== takes one feature and averages it over all examples of the batch. It made a big difference when it appeared in 2015, and it is still used in many networks for pictures. But it has a strange side. The result for one photo depends on which other photos happen to be in the same batch. When we use the model later, there may be only one photo. So during the training the layer keeps a running average of the means and the spreads, and later it uses these. This is the reason why you have to call `model.eval()` before you test. If you forget it, the results change with the batch.

==Layer normalisation== takes one example and averages over all of its features. The other examples don't matter, so training and testing work in the same way, and texts of different lengths are no problem. All transformers use this kind. Many newer models leave out the step that subtracts the mean and only divide by the size, because it is faster and works just as well. This is called ==RMSNorm==.

## A shortcut past every layer

The third idea is the most important one, and also the simplest. Instead of asking a layer for the new value, we ask it only for the change.

$$\mathbf{y} = \mathbf{x} + f(\mathbf{x})$$

The input is carried around the layer and added to its output. This is called a ==residual connection==, or a skip connection. It appeared in 2015 in a network called ResNet, and it suddenly became possible to train more than a hundred layers.

You can picture a long corridor with a workshop on every floor. Without the shortcut, everything has to go through every workshop, and one bad workshop ruins it all. With the shortcut there is a main road that leads straight from the entrance to the exit. Each workshop takes a look at what is on the road and adds a small improvement. A workshop that has nothing useful to add yet can stay quiet, and no harm is done.

It also saves the gradient. The derivative of $x + f(x)$ is $1 + f'(x)$. Even if $f'(x)$ is tiny, the 1 is still there. So the gradient travels back along the main road and reaches the first layer in good health.

Let us see whether this is true. We train networks with 40 hidden layers on the handwritten digits, with and without these ideas.

```py torch
import torch
from torch import nn
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
X = torch.tensor(X / 16, dtype=torch.float32)
y = torch.tensor(y)

class Block(nn.Module):
    def __init__(self, n, norm, skip):
        super().__init__()
        self.norm = nn.LayerNorm(n) if norm else nn.Identity()
        self.lin = nn.Linear(n, n)
        self.skip = skip

    def forward(self, x):
        out = torch.relu(self.lin(self.norm(x)))
        return x + out if self.skip else out

def train(depth, norm, skip, steps=400):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 64),
                          *[Block(64, norm, skip) for _ in range(depth)],
                          nn.LayerNorm(64), nn.Linear(64, 10))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(steps):
        i = torch.randint(0, len(X), (64,))
        loss = nn.functional.cross_entropy(model(X[i]), y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()

print("depth  plain  norm   norm and shortcut")
for depth in (2, 10, 40):
    row = [train(depth, *c) for c in [(False, False), (True, False), (True, True)]]
    print(f"{depth:5}  " + "  ".join(f"{a:.3f}" for a in row))
```

The table shows the share of digits that are recognised. With 2 layers, everything works. With 40 layers, the plain network is no better than guessing, which would give 0.1.

## Dropout

The next idea is against overfitting. During the training we switch off some of the neurons at random, for example 20% of them, and in every step it is a different set. This is called ==dropout==.

::: fig drop
In each training step, different neurons are switched off. When the model is used, all of them are on.
:::

It sounds crazy to damage a network on purpose. But think of a team in a company. If one person knows everything, and nobody else has to learn it, the company is in trouble when this person is ill. If someone different is missing every day, everybody has to know a bit of everything. In the same way, dropout forces the network to spread its knowledge over many neurons, and no neuron can rely on one particular partner.

When we use the model, all neurons are switched on. To keep the numbers the same size as in training, the values that survive in training are divided by the share that is kept. The layer `nn.Dropout(0.2)` does all this. It also has to know whether the model is being trained or used, and that is the second reason for `model.train()` and `model.eval()`.

Dropout is useful when you have little data for a big model. The largest language models usually don't use it, because they see almost every piece of text only once, and so they have little chance to learn it by heart.

## More data for free

The best protection against overfitting is more data. If you can't collect more, you can often make some. A photo of a cat that is moved a little to the side, mirrored or made a bit darker is still a photo of a cat, but for the network it is a new example. This is called ==data augmentation==.

::: fig augment
One picture and some of the new examples that can be made from it.
:::

You have to think about which changes are allowed. A mirrored cat is a cat, but a mirrored letter is usually not a letter, and a 6 that is turned upside down is a 9. For sound you can add noise or change the speed a little. For text it is harder, since a single changed word can turn the meaning around.

There is one more trick of this kind. Normally we tell the network that the right class has a probability of 1 and all others have 0. The network can only reach this with endlessly large scores, so it becomes too sure of itself. With ==label smoothing== we ask for a little less, for example 0.9 for the right class, and share the rest among the others. In PyTorch it is `nn.CrossEntropyLoss(label_smoothing=0.1)`.

## In which order to use them

When you build a network with more than a few layers, use residual connections and normalisation from the start. Layer normalisation or RMSNorm is the usual choice for text, and batch normalisation is common for pictures. Let PyTorch choose the starting weights. Then train the model until it does well on the training data, even if the test results are poor. When you have reached this point, you can work on the overfitting, with more data, augmentation, weight decay and dropout. Doing it the other way round is a waste of time, because these methods make learning harder, and you wouldn't know whether your network is able to learn the task at all.

::: try
In the first program, replace the ReLU with `np.tanh`, and use a weight size of `np.sqrt(1 / 256)`. What happens to the numbers? Then try 0.15 again. Why don't they explode this time?
---
```py run
for size in [np.sqrt(1 / 256), 0.15]:
    h = x
    for layer in range(30):
        h = np.tanh(h @ rng.normal(0, size, (256, 256)))
    print(f"{size:.4f}  spread {h.std():.3f}  close to 1 or -1:",
          f"{(np.abs(h) > 0.95).mean():.1%}")
```

The tanh never gives anything larger than 1, so the numbers can't explode. But with the larger weights, many of them are pushed against the edges, where the curve is flat. The gradient there is almost zero, so the network learns very slowly. The problem has only changed its form.
:::

::: quiz
Q. Each layer makes the numbers smaller by a factor of 0.5. What is left after 20 layers?
+ About one millionth | Yes, $0.5^{20}$ is about 0.000001. Small factors add up quickly when the network is deep.
- About one fortieth | This would be the result if we divided by 2 times 20. But the factors are multiplied with each other.
- One half | Every layer halves it again.
Q. What is the difference between batch and layer normalisation?
+ Batch normalisation averages over the examples, and layer normalisation averages over the features of one example | Yes. That is why layer normalisation doesn't care about the other examples in the batch.
- Batch normalisation is for training and layer normalisation is for testing | Both are used in both cases. Only batch normalisation behaves differently in the two.
- Layer normalisation is used once per layer and batch normalisation once per batch | The names say over which numbers the mean is taken.
Q. Why does a residual connection help the gradient?
+ The derivative of $x + f(x)$ contains a 1, so the gradient can't disappear | Yes. It can always travel along the shortcut.
- It skips the backward pass for some layers | All layers get their gradients.
- It makes the gradients larger in each layer | It doesn't blow them up. It lets them through.
Q. Your network has dropout, and you forget `model.eval()` when you test it. What do you see?
+ The results are worse than they should be, and a bit different each time | Yes. Some neurons are still switched off at random.
- An error message | PyTorch can't know that you are testing.
- Better results than in reality | A network with missing neurons is weaker.
:::
