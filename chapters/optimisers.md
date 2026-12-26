---
needs: pytorch, gradient-descent
---
You know the basic step of gradient descent: go a little way against the gradient. In [[gradient-descent]] we saw that this has trouble in narrow valleys, and that momentum helps. In this chapter we go further. We will look at the optimiser that nearly everybody uses today, find out why it works, and learn how to choose the learning rate and how to change it during the training. Of all the settings of a neural network, these have the largest influence on whether it learns well.

## One learning rate for everybody is unfair

In a large network the gradients of different weights can be very different in size. Think of the vectors for words in a language model. The word "the" appears in every batch, and its weights get a gradient all the time. The word "umbrella" appears once in a thousand batches. If both use the same learning rate, it is either too large for "the" or far too small for "umbrella".

So it would be good if every weight had its own step size. But nobody can set a billion learning rates by hand. The optimiser has to find them by itself.

The idea is simple. For each weight, keep a running average of how large its gradients have been, and divide the step by it. If the gradients of a weight are usually large, it is held back. If they are usually tiny, it is helped along. This method is called ==RMSprop==.

$$s \leftarrow \beta_2\, s + (1 - \beta_2)\, g^2 \qquad w \leftarrow w - \eta \, \frac{g}{\sqrt{s} + \epsilon}$$

Here $g$ is the gradient of one weight and $s$ is the running average of its square. The $\epsilon$ is a tiny number that keeps us from dividing by zero. The number $\beta_2$ is usually 0.999, so the average reaches back about a thousand steps.

## Adam

==Adam== puts two ideas together. It takes the momentum from [[gradient-descent]], which is a running average of the gradients themselves, and the step size for each weight that we have just seen.

$$\begin{aligned} m &\leftarrow \beta_1 m + (1 - \beta_1)\, g \\ s &\leftarrow \beta_2 s + (1 - \beta_2)\, g^2 \\ w &\leftarrow w - \eta \, \frac{\hat{m}}{\sqrt{\hat{s}} + \epsilon} \end{aligned}$$

The hats are for a small correction at the beginning. Both averages start at zero, so in the first steps they are too small, and Adam divides them by $1 - \beta^t$ to make up for it, where $t$ is the number of the step.

What does the fraction mean? On top is the average gradient, and below is its typical size. If the gradients of a weight all point in the same direction, the fraction is close to 1, and the weight takes a full step of size $\eta$. If they jump back and forth, the average is close to zero, and the weight hardly moves. So Adam moves with confidence where the direction is clear and is careful where it isn't. This also means that the learning rate has a direct meaning. It is about the largest distance that a weight moves in one step. That is why a value such as 0.001 or 0.0003 works for so many different networks.

::: fig race
Three optimisers in the same valley, which is much steeper in one direction than in the other. All of them start at the same place.
:::

```py run
import numpy as np

def gradient(w):                      # steep in one direction
    return np.array([0.05 * w[0], 8 * w[1]])

w = np.array([-8.0, 2.0])
m, s = np.zeros(2), np.zeros(2)
rate, b1, b2 = 0.3, 0.9, 0.999
for t in range(1, 201):
    g = gradient(w)
    m = b1 * m + (1 - b1) * g
    s = b2 * s + (1 - b2) * g ** 2
    m_hat, s_hat = m / (1 - b1 ** t), s / (1 - b2 ** t)
    w = w - rate * m_hat / (np.sqrt(s_hat) + 1e-8)
    if t in (1, 20, 60, 200):
        print(t, w.round(3))
```

Look at the first step. The two gradients are −0.4 and 16, and still both weights move by exactly 0.3. Adam has made the two directions equal.

## Weight decay, and why it is AdamW

In [[overfitting]] we added a penalty for large weights to the loss. For ordinary gradient descent this is the same as making every weight a little smaller at each step. With Adam it isn't the same, because the penalty becomes a part of the gradient, and then it is divided by the running average like everything else. So weights with large gradients would hardly be held back at all.

The repair is simple. Leave the penalty out of the gradient, and shrink the weights directly.

$$w \leftarrow w - \eta \left( \frac{\hat{m}}{\sqrt{\hat{s}} + \epsilon} + \lambda w \right)$$

This version is called ==AdamW==, where the W stands for weight decay. It is the standard for training transformers. If you don't know what to use, use AdamW with a learning rate of 0.0003 and a weight decay of 0.01 to 0.1, and you will be close to something good.

Usually the bias terms and the parameters of the normalisation layers are left out of the weight decay, because there is no reason to pull them towards zero.

## A comparison

Let us train the network for digits from the last chapter with three optimisers, and look at the loss after a certain number of steps.

```py torch
import torch
from torch import nn
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
X = torch.tensor(X / 16, dtype=torch.float32)
y = torch.tensor(y)

def train(make, steps=300):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(),
                          nn.Linear(128, 128), nn.ReLU(),
                          nn.Linear(128, 10))
    opt = make(model.parameters())
    out = []
    for step in range(1, steps + 1):
        i = torch.randint(0, len(X), (64,))
        loss = nn.functional.cross_entropy(model(X[i]), y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (20, 50, 100, 300):
            with torch.no_grad():
                out.append(nn.functional.cross_entropy(model(X), y).item())
    return out

for name, make in {
    "SGD, rate 0.1        ": lambda p: torch.optim.SGD(p, lr=0.1),
    "SGD with momentum 0.9": lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9),
    "AdamW, rate 0.003    ": lambda p: torch.optim.AdamW(p, lr=0.003),
}.items():
    print(name, [round(v, 3) for v in train(make)])
```

The four numbers are the loss after 20, 50, 100 and 300 steps. Plain SGD is far behind. On such a small problem, momentum and AdamW are about equally good, once each has a learning rate that suits it. For convolutional networks, SGD with momentum is still a respectable choice, and some people get slightly better test results with it. For transformers, AdamW is clearly better.

## Choosing the learning rate

If you have time to tune only one number, tune this one. A learning rate that is ten times too small wastes your day, and one that is ten times too large destroys the model.

There is a quick way to find the right region, which is called a ==learning rate finder==. Start with a tiny rate, such as $10^{-7}$, and train. After every step, make the rate a bit larger, until after a few hundred steps the loss explodes. Then draw the loss against the rate. In the beginning nothing happens. Then the loss begins to fall, and at some point it turns and shoots up. Choose a rate about ten times smaller than the place where it turns.

If you try values by hand, don't try 0.001, 0.002 and 0.003. Try 0.0001, 0.001 and 0.01 first. What matters is the order of size.

When you make the batch larger, the gradient becomes less noisy, and you can usually afford a larger learning rate. For SGD, people often double the rate when they double the batch. For Adam, the square root of the factor is a better guess.

## Changing it along the way

At the beginning of the training, large steps are good, because there is a long way to go. Near the end, large steps make the model jump around the lowest point without ever reaching it. So we make the learning rate smaller over time, and this plan is called a ==schedule==.

::: fig schedule
The learning rate over the whole training. Most large models are trained with a short warm-up followed by a cosine curve.
:::

The most common plan today has two parts. During the first few percent of the steps, the rate rises from zero to its highest value, and this is called ==warm-up==. After that, it falls slowly along the shape of half a cosine wave to almost zero.

Why the warm-up? At the start the weights are random, and the gradients are large and point in all directions. The running averages of Adam have seen only a few examples and can't be trusted yet. If you take full steps now, the model can be thrown into a bad region from which it never recovers. It is like a car on ice. You press the pedal gently until the wheels hold.

```py torch
import math

def rate(step, top=3e-4, warm=100, total=1000, low=3e-5):
    if step < warm:
        return top * (step + 1) / warm
    done = (step - warm) / (total - warm)
    return low + 0.5 * (top - low) * (1 + math.cos(math.pi * done))

for s in [0, 50, 99, 300, 550, 999]:
    print(s, f"{rate(s):.6f}")
```

In the training loop you set it before each step with `for g in opt.param_groups: g["lr"] = rate(step)`. PyTorch has ready-made schedules as well, but this little function is easy to read and does everything you need.

## Cutting off gradients that are too long

Now and then a strange batch gives a gradient that is a hundred times larger than usual. One such step can ruin a model that has trained for a week. The protection is cheap. Measure the length of the whole gradient, over all weights together, and if it is longer than some limit, usually 1.0, shrink it to that length. The direction stays the same. This is called ==gradient clipping==.

```py
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
opt.step()
```

The function also returns the length before the clipping. Write it down in your log. If it slowly grows during the training, it is an early warning that something is going wrong.

## Newer ideas

People have proposed hundreds of optimisers that should be better than Adam, and most of them were forgotten soon. A few have lasted. ==Muon== looks at the whole weight matrix of a layer and not at each number separately. It turns the update into one that pushes equally hard in all directions of the matrix. Several large language models have been trained with it since 2025, and it can reach the same loss with fewer steps. Others, such as Lion, try to use less memory. Adam keeps two extra numbers for each weight, and for a model with 70 billion weights this is a serious matter, as we will see in [[sharded-training]].

::: try
In the program that compares the optimisers, try AdamW with the rates 0.00003, 0.0003, 0.003, 0.03 and 0.3. Write down what you expect before you run it.
---
```py torch
for lr in [3e-5, 3e-4, 3e-3, 3e-2, 3e-1]:
    result = train(lambda p: torch.optim.AdamW(p, lr=lr))
    print(f"{lr:8}", [round(v, 3) for v in result])
```

With the smallest rate it has hardly begun after 300 steps. In the middle there is a wide range that works. With the largest one the loss stays high, or it jumps around, and the model has learned little.
:::

::: quiz
Q. What does Adam do that plain SGD doesn't?
+ It gives every weight its own step size, based on how large its gradients have been | Yes. And it uses momentum in addition.
- It finds the best learning rate by itself, so you don't have to choose one | You still have to choose one. It is only less sensitive to the choice.
- It uses the whole dataset for each step | It works with small batches, like SGD.
Q. Why do we use a warm-up?
+ In the beginning the gradients are wild and the running averages can't be trusted yet | Yes. Small first steps keep the model from being thrown off.
- The graphics card needs time to get warm | The name comes from sport, and it has nothing to do with the temperature of the machine.
- The learning rate must be small when the loss is large | Later in the training, large steps are fine even when the loss is still large.
Q. What does gradient clipping change?
+ The length of a gradient that is too long, and not its direction | Yes. So a strange batch can't do too much damage.
- It removes the largest weights of the model | The weights aren't touched. Only the update gets shorter.
- It cuts off the smallest gradients to save time | The limit is only for gradients that are too large.
Q. You know nothing about the best learning rate for a new network. Which values do you try first?
+ 0.0001, 0.001 and 0.01 | Yes. First find the right order of size, and then look more closely.
- 0.001, 0.0011 and 0.0012 | The results would be nearly the same, and you would learn nothing.
- Only 0.1, since faster is better | For Adam, this is far too large in most cases.
:::
