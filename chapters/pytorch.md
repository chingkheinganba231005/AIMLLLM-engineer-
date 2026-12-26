---
needs: backpropagation, numpy, classes
---
In the last chapter you wrote the backward pass by hand. For a network with one hidden layer this was six lines. For a modern network with a hundred layers it would be a nightmare, and every time you changed something, you would have to work it all out again. ==PyTorch== does this for you. You write only the forward pass, in ordinary Python, and it finds the gradients by itself. It can also do all the calculations on a graphics card, where they run many times faster.

Most research and most language models are built with it, so it is worth learning well. You will find that you know nearly everything already. A PyTorch tensor is a NumPy array that remembers where it came from, exactly like the class `Value` that we wrote.

## Tensors

A ==tensor== is an array with any number of directions. You use it almost like a NumPy array, with the same slices, the same broadcasting and the same names for most functions.

```py torch
import torch

a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print(a.shape, a.dtype)
print(a @ a)
print(a.sum(dim=0), a.mean())
print(torch.randn(2, 3).shape)
```

There are small differences. The direction is called `dim` and not `axis`. Decimal numbers are `float32` by default, where NumPy uses `float64`. You can go back and forth with `torch.from_numpy(x)` and `t.numpy()`.

## Gradients without work

If you set `requires_grad=True` for a tensor, PyTorch keeps track of everything that is calculated from it. When you call `backward()` on the result, it walks through the graph from the end and fills in the gradients. This part of PyTorch is called ==autograd==.

```py torch
w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)
x, y = 3.0, 10.0

loss = (w * x + b - y) ** 2
loss.backward()
print(loss.item(), w.grad.item(), b.grad.item())
```

These are our old friends 9, −18 and −6. The method `.item()` takes the plain Python number out of a tensor that holds only one value.

## Building a model

You could write every network with plain tensors, but there is a more comfortable way. The module `torch.nn` has ready-made layers. You make a class that builds on `nn.Module`, create the layers in `__init__`, and say in `forward` how the data flows through them.

```py torch
from torch import nn

class Net(nn.Module):
    def __init__(self, inputs, hidden, classes):
        super().__init__()
        self.first = nn.Linear(inputs, hidden)
        self.second = nn.Linear(hidden, classes)

    def forward(self, x):
        x = torch.relu(self.first(x))
        return self.second(x)

model = Net(64, 128, 10)
print(model)
print(sum(p.numel() for p in model.parameters()), "parameters")
print(model(torch.randn(5, 64)).shape)
```

`nn.Linear(64, 128)` is the layer $W\mathbf{x} + \mathbf{b}$. It creates its own weights and fills them with small random numbers. The method `parameters()` finds all the weights in all the layers, because every `nn.Module` keeps a list of the parts that you store in `self`. This is the reason why you must not forget `super().__init__()`.

We call `model(x)` and not `model.forward(x)`. The first way uses the method `__call__`, which does some extra bookkeeping and then calls `forward` for you.

The network returns raw scores, not probabilities. The loss function `nn.CrossEntropyLoss` wants the raw scores, because it does the softmax itself, in a way that avoids rounding errors. If you add a softmax of your own at the end of the model, it will be done twice. The model will still learn, only badly, and there will be no error message. It is one of the most common mistakes of beginners.

## Feeding it with data

A model is trained with small batches in random order. Two classes help with this. A ==Dataset== knows how many examples there are and can fetch one of them. It needs only the two methods `__len__` and `__getitem__`, which you know from [[classes]]. A ==DataLoader== picks random examples, puts them together into batches, and can use several processes, so that the next batch is ready before the GPU asks for it.

```py torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

X, y = load_digits(return_X_y=True)
a, b, c, d = train_test_split(X / 16, y, random_state=0)
train = TensorDataset(torch.tensor(a, dtype=torch.float32),
                      torch.tensor(c))
test = TensorDataset(torch.tensor(b, dtype=torch.float32),
                     torch.tensor(d))
train_loader = DataLoader(train, batch_size=64, shuffle=True)
test_loader = DataLoader(test, batch_size=256)

xb, yb = next(iter(train_loader))
print(xb.shape, yb.shape, len(train_loader), "batches")
```

If your data is already in two tensors, `TensorDataset` is enough. For a folder full of photos you would write your own class that opens one photo in `__getitem__`.

## The training loop

Here is the heart of every PyTorch program. You will write these lines so often that your fingers will know them.

::: fig loop
The five steps of one round. Press Next and watch what changes for a single weight.
:::

```py torch
torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = Net(64, 128, 10).to(device)
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

def accuracy(loader):
    model.eval()
    right = total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            right += (model(xb).argmax(dim=1) == yb).sum().item()
            total += len(yb)
    return right / total

for epoch in range(1, 11):
    model.train()
    total = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        scores = model(xb)              # forward
        loss = loss_fn(scores, yb)
        opt.zero_grad()                 # forget the old gradients
        loss.backward()                 # backward
        opt.step()                      # change the weights
        total += loss.item() * len(yb)
    if epoch in (1, 2, 5, 10):
        print(f"epoch {epoch:2}  loss {total / len(train):.4f}",
              f" test accuracy {accuracy(test_loader):.3f}")
```

Let us go through the lines that are new.

`opt` is the ==optimiser==. It holds the list of all the weights and knows how to change them once the gradients are there. We will compare several of them in the next chapter.

`opt.zero_grad()` sets the old gradients to zero. PyTorch always adds new gradients to the ones that are there, just as we did with `+=`. If you forget this line, each step uses the sum of all the gradients since the beginning.

`model.train()` and `model.eval()` switch between two modes. Some layers behave differently in training and in use, as you will see in [[healthy-training]]. For our small network it makes no difference, but get into the habit now.

`torch.no_grad()` tells PyTorch not to keep track of the calculations. When you only want predictions, you don't need any gradients, and this saves time and a lot of memory.

`.to(device)` moves things to the graphics card. The model and the data have to be in the same place. If they aren't, you get an error that says "Expected all tensors to be on the same device", and everybody has seen that one.

## Saving and loading

A trained model is a set of tensors with names, and this is called its ==state dict==. You save this and not the whole Python object, because then you can still load it after you have reorganised your code.

```py torch
torch.save(model.state_dict(), "digits.pt")

again = Net(64, 128, 10)
again.load_state_dict(torch.load("digits.pt", weights_only=True))
print(list(again.state_dict().keys()))
```

If you want to be able to continue a training run later, save the state of the optimiser and the number of the step as well. Be careful with model files from strangers. The old format can contain any Python code, and it would run when you open the file. With `weights_only=True` PyTorch accepts nothing except tensors, and a newer format called `safetensors` avoids the problem from the start.

## When it goes wrong

Nearly all problems belong to one of a few kinds.

| What you see | What it usually is |
|---|---|
| an error about shapes | print the shape after every layer |
| "expected all tensors to be on the same device" | a `.to(device)` is missing for the model, the data, or something you made in between |
| the loss doesn't go down at all | the learning rate, or a forgotten `backward()` or `step()` |
| the loss is `nan` | the learning rate is too large, or there is a zero in a logarithm or a division |
| training is good and testing is bad | overfitting, or you forgot `model.eval()` |
| "out of memory" | make the batch smaller, and check that you don't keep old losses in a list |

The last one has a common hidden cause. If you write `losses.append(loss)`, each loss keeps its whole graph alive, with all the activations. Write `losses.append(loss.item())`.

Before you train a new model for a long time, take one single batch and train on it a few hundred times. The loss must go down to almost zero. If a network can't even learn one batch by heart, something in your code is broken, and you have found out in half a minute.

::: try
Change the model so that it has two hidden layers with 64 neurons each, and use `nn.Sequential`, which strings layers together without a class. How many parameters does it have? Work it out by hand first.
---
The first layer has $64 \cdot 64 + 64 = 4160$ parameters, the second one has the same number, and the last one has $64 \cdot 10 + 10 = 650$. Together that is 8970.

```py torch
model = nn.Sequential(
    nn.Linear(64, 64), nn.ReLU(),
    nn.Linear(64, 64), nn.ReLU(),
    nn.Linear(64, 10),
)
print(sum(p.numel() for p in model.parameters()))
```
:::

::: quiz
Q. What does `loss.backward()` do?
+ It calculates the gradient of the loss for every weight | Yes. The weights themselves stay as they are until `opt.step()`.
- It changes the weights so that the loss goes down | This is the job of `opt.step()`.
- It runs the network from the output to the input to get the original data back | It goes backwards through the calculation, but it calculates gradients and not data.
Q. You forget `opt.zero_grad()`. What happens?
+ The gradients of all the earlier batches are added to the new ones | Yes. The steps soon point in a wrong direction and become too large.
- Python stops with an error | There is no error, and this makes it hard to notice.
- The weights are set to zero | Only the gradients would have been set to zero, and that is what is missing.
Q. Your model ends with a softmax, and you use `nn.CrossEntropyLoss`. What is wrong?
+ The softmax is applied twice | Yes. This loss expects the raw scores and does the softmax itself.
- Nothing, this is the usual way | It runs without an error, but it learns more slowly and less well.
- The cross-entropy needs a sigmoid | A sigmoid belongs to yes-or-no questions, and there is a different loss for it.
Q. Why do we use `torch.no_grad()` when we test the model?
+ PyTorch then doesn't store what it would need for a backward pass | Yes. This saves memory and time.
- Otherwise the weights would change during the test | The weights only change when you call `opt.step()`.
- It switches off layers like dropout | That is what `model.eval()` does. You need both.
:::
