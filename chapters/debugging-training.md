---
needs: healthy-training, pytorch, metrics
---
In an ordinary program, a mistake usually shows itself. The program stops, or it prints something that is clearly wrong. When you train a neural network, a mistake often shows itself only as a number that is a bit worse than it could be. The network does its best to learn in spite of your bug, and it may hide the bug from you for weeks.

So you need habits that bring mistakes to the light early. In this chapter we collect them. They are not difficult, and they save more time than any clever new method.

## Look at what the network really sees

Take one batch, at the very last moment before it goes into the model, and look at it with your own eyes. Turn the numbers back into pictures or into text, and print the labels next to them. Many people look at the files on the disk, find them in order, and then a mistake in the loading code turns every photo upside down, or shifts the labels by one.

Check a few simple things as well. What are the smallest and the largest number in the batch? What are the mean and the spread? Are there any missing values? Does every class appear? This takes ten minutes, and it is the best investment of the whole project.

## The first loss

Before the first step, the network knows nothing. If there are $V$ classes, it should give each of them a probability of about $1/V$, and then the cross-entropy is $-\ln(1/V) = \ln V$. So you know in advance what the loss must be at the start.

```py run
import math
for name, v in [("digits", 10), ("ImageNet", 1000), ("GPT-2 words", 50257)]:
    print(f"{name:12} {v:6} classes  first loss {math.log(v):.2f}")
```

If your language model starts at 11, everything is fine. If it starts at 40, the scores of the last layer are far too large at the beginning, and the model has to waste time to bring them down. If it starts at 3, something is wrong with the data or with the mask, and the model can see the answer.

## Learn ten examples by heart

Take ten examples and train on these ten only, again and again. Any healthy network can learn ten examples by heart, and the loss should go down to nearly zero in a few hundred steps. If it doesn't, stop everything else. There is a bug, and no amount of data or time will repair it.

This test is so useful because it is fast, and because it separates two questions. Is my code correct? And is my model good? You have to answer the first question before the second one makes any sense.

## Reading the curves

When the training runs, draw the loss on the training data and on the validation data into one picture. With some experience you can see what is wrong from the shape, like a doctor who looks at a heartbeat.

::: fig curves
Six typical pictures. Try to say what has happened before you read the text below.
:::

Use a logarithmic axis for the steps or for the loss if you can't see anything in the later part. And draw a smoothed line over the noisy one, for instance a running average of the last hundred steps.

## Bugs that don't complain

Here is a small experiment. We train the same network on the handwritten digits, once in the correct way and several times with a typical bug. Every version runs without an error message.

```py torch
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
X = torch.tensor(X / 16, dtype=torch.float32)
y = torch.tensor(y)
a, b, c, d = train_test_split(X, y, random_state=0)

def run(bug, steps=300):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Dropout(0.5),
                          nn.Linear(128, 10))
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    for step in range(steps):
        i = torch.randint(0, len(a), (64,))
        x, t = a[i], c[i]
        if bug == "labels in the wrong order":
            t = t[torch.randperm(64)]
        if bug == "input a hundred times too large":
            x = x * 100
        scores = model(x)
        if bug == "softmax used twice":
            scores = scores.softmax(dim=1)
        loss = F.cross_entropy(scores, t)
        if bug != "gradients never set to zero":
            opt.zero_grad()
        loss.backward()
        opt.step()
    if bug != "forgot model.eval()":
        model.eval()
    big = 100 if bug == "input a hundred times too large" else 1
    right = (model(b * big).argmax(1) == d).float().mean().item()
    return loss.item(), right

for bug in ["no bug", "labels in the wrong order", "softmax used twice",
            "gradients never set to zero", "input a hundred times too large",
            "forgot model.eval()"]:
    loss, right = run(bug)
    print(f"{bug:33} last loss {loss:9.3f}   right {right:.3f}")
```

Look at the table and compare it with the first line. Some of the bugs are easy to notice, because the network learns nothing. The dangerous ones are those that cost only a few percent. You would look at the result, think that the task is hard, and start to try larger models.

Remember the picture for the wrong labels. The loss stays near $\ln 10 = 2.3$, which is the value for pure guessing. Whenever the loss stops at this value, the network has found no connection between the input and the answer. It means that the two don't belong together, or that the input never reaches the output.

## When the loss becomes nan

The value ==nan== means "not a number". It appears when a calculation has no sensible result, for example zero divided by zero, or infinity minus infinity. A single nan spreads through the whole network in one step, and after that everything is lost.

The usual causes are a learning rate that is too large, a logarithm of zero, a division by a spread that is zero, or an exponential of a large number. With 16-bit numbers, which we will meet in [[number-formats]], it happens earlier, because they can't get as large.

Stop the training as soon as it happens, and don't let it run on through the night. One line is enough.

```py
if not loss.isfinite():
    raise RuntimeError(f"loss is {loss.item()} at step {step}")
```

To find the place where the first nan was born, switch on `torch.autograd.set_detect_anomaly(True)`. PyTorch then checks every operation in the backward pass and tells you which line of your program is guilty. It makes the training much slower, so use it only for the search.

## Watch more than the loss

A few more numbers are worth writing down during the training.

The length of the gradient, over all weights together, should stay in the same region. If it slowly grows, trouble is on its way. If it is close to zero in the first layers, the signal is fading.

The size of a step compared with the size of the weights is even more telling. For each layer, divide the typical change by the typical weight. A value near 0.001 is healthy. If it is 0.1, the learning rate is too large, and if it is 0.000001, that layer isn't learning.

And look at examples. Every thousand steps, let the model answer the same twenty questions, and read the answers. For a language model, print a few texts that it has written. Many problems are obvious to a human reader long before you can see them in the loss.

## One change at a time

When the result isn't good enough, you will have many ideas. Don't try five of them at once. If the result gets better, you won't know why, and if it gets worse, one good idea may have been hidden by a bad one. Change one thing, compare, write it down.

Before you start, build something very simple that also solves the task, for example logistic regression, or always giving the most frequent answer. This is your ==baseline==. A deep network that reaches 84% sounds good, until you learn that the most frequent answer alone gives 83%.

And finally, be careful when the result is wonderful. If your first model reaches 99.5% on a hard task, the most likely reason is that the answer has leaked into the input, as in [[features-and-leakage]]. Good news needs more checking than bad news, because nobody likes to check it.

::: try
A friend trains a language model with a vocabulary of 32,000 words. The loss starts at 10.4, falls to 7.2 in the first hundred steps, and then stays there for hours. The validation loss is the same. What do you think has happened, and which test would you do first?
---
The start is right, because $\ln 32000 = 10.4$. A quick fall to about 7 means that the model has learned how frequent each word is, since a model that only knows the frequencies reaches a loss in this region. So the model learns something about the outputs but nothing about the connection with the words before. Perhaps the input is shuffled, the attention doesn't work, or the learning rate is so large that the deeper layers never settle.

The first test would be to learn one single batch by heart. If this fails, there is a bug in the model or in the data. If it works, try a learning rate that is ten times smaller.
:::

::: quiz
Q. You build a model with 100 classes. What should the loss be before the first step?
+ About 4.6 | Yes, $\ln 100 = 4.6$, because the model gives every class about the same probability.
- About 100 | The loss doesn't grow with the number of classes itself, but with its logarithm.
- About 0 | Zero would mean that the model already knows all the answers.
Q. Your network can't learn ten examples by heart. What do you do?
+ Look for a bug in the code | Yes. Every healthy network can do this, so something is broken.
- Collect more data | More data would only make the task harder.
- Train for much longer | A few hundred steps are enough for ten examples.
Q. The training loss goes down and the validation loss goes up. What is it?
+ Overfitting | Yes. The network learns the training examples by heart.
- The learning rate is too large | Then the training loss would jump around or explode.
- The labels are in the wrong order | Then the validation loss would never have been good in the first place.
Q. Your first model for a difficult medical question is right in 99.8% of the cases. What is your first thought?
+ The answer is probably hidden somewhere in the input | Yes. Check for leakage before you celebrate.
- The model is ready to be used | A result like this needs more checking than a bad one.
- The model is too small | A small model that is too good isn't a problem of size.
:::
