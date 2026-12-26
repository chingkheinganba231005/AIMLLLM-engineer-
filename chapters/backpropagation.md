---
needs: neural-networks, gradients, trees-and-graphs
---
A network gives a wrong answer. Somewhere among its million weights there are some that are to blame, and we want to turn each weight a little in the right direction. How do we find out what the right direction is for every single one of them?

This is the question that held the field back for a long time. The answer is an algorithm called ==backpropagation==. It sounds difficult, and many people use neural networks for years without understanding it. But you have already learned everything you need: the chain rule from [[gradients]], and the right order of steps from [[trees-and-graphs]]. In this chapter we first do it by hand on a tiny example. Then we write a program of about forty lines that can do it for any calculation at all. That program is, in small, what PyTorch does.

## A calculation as a graph

Take a very small model: one input, one weight, one bias, and the squared error.

$$L = (wx + b - y)^2$$

A computer does this in small steps. First it multiplies $w$ by $x$. Then it adds $b$. Then it subtracts $y$. Then it takes the square. We can draw each step as a box, with arrows that show which result goes where. Such a drawing is called a ==computation graph==.

::: fig graph
The forward pass runs from left to right and calculates the values. The backward pass runs from right to left and calculates the gradients, which are shown in red.
:::

Let us do it with numbers. We take $w = 2$, $x = 3$, $b = 1$ and $y = 10$. Going forward, we get $wx = 6$, then $6 + 1 = 7$, then $7 - 10 = -3$, and then $(-3)^2 = 9$. The loss is 9.

Now we go backward. At every box we ask one question: if this value grew by a tiny amount, how much would the loss grow? We begin at the end, where the answer is easy. If the loss grows by a tiny amount, the loss grows by the same amount, so the gradient there is 1.

The last step was a square. The derivative of $u^2$ is $2u$, and $u$ was −3, so the gradient at $u$ is $2 \cdot (-3) \cdot 1 = -6$.

The step before was a subtraction, $u = p - y$. If $p$ grows by a little, $u$ grows by the same amount. So the gradient passes through unchanged, and at $p$ it is −6.

Before that came an addition, $p = m + b$. An addition hands the gradient on to both of its inputs. So the gradient at $b$ is −6, and at $m$ it is also −6.

The first step was a multiplication, $m = w \cdot x$. If $w$ grows by a little, $m$ grows by $x$ times as much. So the gradient at $w$ is $-6 \cdot 3 = -18$. In the same way, the gradient at $x$ is $-6 \cdot 2 = -12$.

We are done. The gradient for $w$ is −18 and the one for $b$ is −6, which is exactly what we got from the formula in [[gradients]]. Both are negative, so making $w$ and $b$ larger brings the loss down.

## What each box has to know

Look at what happened at each box. It received one number from the right, namely how strongly the loss depends on its result. It multiplied this number by its own small derivative, and it handed the product to the left. It didn't need to know anything about the rest of the graph.

$$\text{gradient at the input} = \text{gradient at the output} \times \text{derivative of this step}$$

So for each kind of step we need to know only one small rule.

| Step | What it does with the gradient |
|---|---|
| $a + b$ | gives it unchanged to both |
| $a \cdot b$ | gives $a$ the gradient times $b$, and $b$ the gradient times $a$ |
| $\max(0, a)$ | lets it through if $a$ was positive, and stops it otherwise |
| $a^2$ | multiplies it by $2a$ |
| $e^a$ | multiplies it by $e^a$ |

There is one more thing. A value may be used in several places. Then a gradient comes back from each of them, and they are added up, because a change of the value has an effect along every path. If you forget to add them and simply overwrite the old one, your network will still learn a little, and you will search for the mistake for days.

## A program that does it for us

Now we write it. We make a class for a number that remembers where it came from. Each time we calculate with such numbers, a new one is made, and it stores its parents and a small function that knows how to send the gradient back to them.

```py run
import math

class Value:
    def __init__(self, data, parents=()):
        self.data = data
        self.grad = 0.0
        self.parents = parents
        self.send_back = lambda: None

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other))
        def send_back():
            self.grad += out.grad
            other.grad += out.grad
        out.send_back = send_back
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other))
        def send_back():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out.send_back = send_back
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,))
        def send_back():
            self.grad += (1 - t * t) * out.grad
        out.send_back = send_back
        return out

    def backward(self):
        order, seen = [], set()
        def visit(v):
            if v not in seen:
                seen.add(v)
                for p in v.parents:
                    visit(p)
                order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):
            v.send_back()

    __radd__ = __add__
    __rmul__ = __mul__

w, b = Value(2.0), Value(1.0)
off = w * 3.0 + b + (-10.0)
loss = off * off
loss.backward()
print(loss.data, w.grad, b.grad)
```

The numbers are the same as the ones we worked out by hand: 9, −18 and −6.

Look at the method `backward`. It must not visit a box before all the boxes that depend on it have sent their gradients back. So we need an order in which every step comes after everything it needs, and then we walk through it from the end. This is the topological order, and the function `visit` is almost the same as the one that planned our cooking in [[trees-and-graphs]].

Also look at `+=` in the small functions. This is where gradients from several paths are added up. In our example the value `off` is multiplied by itself, so it gets its gradient twice, and the sum is right.

## A network made of these numbers

With this class we can build a network and train it. Here is the XOR problem of the last chapter, with four hidden neurons.

```py run
import random
random.seed(3)

def neuron(inputs):
    return [Value(random.uniform(-1, 1)) for _ in range(inputs + 1)]

hidden = [neuron(2) for _ in range(4)]
last = neuron(4)
weights = [w for n in hidden + [last] for w in n]
print(len(weights), "parameters")

def run(n, xs):
    z = n[-1]
    for w, x in zip(n, xs):
        z = z + w * x
    return z.tanh()

def network(x):
    return run(last, [run(n, x) for n in hidden])

data = [((0, 0), -1), ((0, 1), 1), ((1, 0), 1), ((1, 1), -1)]
for step in range(301):
    loss = Value(0.0)
    for x, y in data:
        off = network(x) + (-y)
        loss = loss + off * off
    for w in weights:
        w.grad = 0.0
    loss.backward()
    for w in weights:
        w.data -= 0.1 * w.grad
    if step % 100 == 0:
        print(f"step {step:3}  loss {loss.data:.4f}")

for x, y in data:
    print(x, y, round(network(x).data, 2))
```

Please read this program slowly, because it contains the whole of deep learning. There is a forward pass that calculates the loss. The old gradients are set to zero, because `+=` would add the new ones on top of them. There is a backward pass. And then every weight takes a small step. The largest models in the world are trained with these same four steps.

## The same thing with matrices

A graph with one box for each number would be far too slow for a real network. So the boxes work with whole matrices. The idea stays the same, and you only have to find the rule for a matrix multiplication.

Suppose $Y = XW$, where $X$ holds the inputs of a batch, one in each row. We are given $G$, the gradient of the loss for every entry of $Y$. The rules are

$$\frac{\partial L}{\partial W} = X^\top G \qquad \frac{\partial L}{\partial X} = G\, W^\top$$

You don't need to learn them by heart. The shapes tell you. If $X$ is $64 \times 784$, $W$ is $784 \times 100$, and $G$ is $64 \times 100$, then the gradient for $W$ must have the shape of $W$, and $X^\top G$ is the only product of the two that gives $784 \times 100$.

Here is a network with one hidden layer, written by hand with NumPy. It reads the handwritten digits that you know from [[logistic-regression]].

```py run
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
a, b, c, d = train_test_split(X / 16, y, random_state=0)
rng = np.random.default_rng(0)
W1 = rng.normal(0, 0.15, (64, 48)); b1 = np.zeros(48)
W2 = rng.normal(0, 0.15, (48, 10)); b2 = np.zeros(10)

for step in range(1501):
    i = rng.integers(0, len(a), 64)
    x, t = a[i], c[i]
    # forward
    z = x @ W1 + b1
    h = np.maximum(0, z)
    s = h @ W2 + b2
    p = np.exp(s - s.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    loss = -np.log(p[np.arange(64), t]).mean()
    # backward
    gs = p.copy()
    gs[np.arange(64), t] -= 1
    gs /= 64
    gW2, gb2 = h.T @ gs, gs.sum(axis=0)
    gz = (gs @ W2.T) * (z > 0)
    gW1, gb1 = x.T @ gz, gz.sum(axis=0)
    # step
    for P, g in ((W1, gW1), (b1, gb1), (W2, gW2), (b2, gb2)):
        P -= 0.3 * g
    if step % 500 == 0:
        print(f"step {step:4}  loss {loss:.3f}")

guess = (np.maximum(0, b @ W1 + b1) @ W2 + b2).argmax(axis=1)
print("test accuracy:", (guess == d).mean().round(3))
```

You can find each line of the backward pass in the table of rules. The first one is the softmax with the cross-entropy, where the gradient is the probability minus the truth. Then comes a matrix multiplication. Then the ReLU stops the gradient where $z$ was negative. Then comes another matrix multiplication.

## What it costs

The backward pass does about as much work as the forward pass, or a little more. So for the price of about three forward passes, you get the gradient for every weight, whether there are a hundred or a hundred billion of them. If we had used the method of small steps from [[gradients]], we would have needed one or two forward passes for every single weight. This difference is what made neural networks possible.

It costs memory, though. To send the gradient back through a multiplication, a box needs to remember its inputs from the forward pass. All these activations have to be kept until the backward pass has used them. This is why training needs several times as much memory as only using a model, and why people run out of memory when they make the batch larger. In [[sharded-training]] we will see a trick that throws some of them away and calculates them again.

::: try
Add a method `relu` to the class `Value`, in the style of `tanh`. Test it with $f = \operatorname{relu}(w \cdot 3 - 2)$ for $w = 1$ and for $w = 0.5$. What should the gradient of $w$ be in the two cases?
---
For $w = 1$, the input of the ReLU is 1, which is positive, so the gradient passes through and is multiplied by 3. For $w = 0.5$, the input is −0.5, so the output is 0 and the gradient is 0.

```py run
def relu(self):
    out = Value(max(0.0, self.data), (self,))
    def send_back():
        self.grad += (out.data > 0) * out.grad
    out.send_back = send_back
    return out
Value.relu = relu

for start in (1.0, 0.5):
    w = Value(start)
    f = (w * 3.0 + (-2.0)).relu()
    f.backward()
    print(start, f.data, w.grad)
```
:::

::: quiz
Q. In which direction does the backward pass go, and what does it start with?
+ From the loss back to the inputs, starting with the number 1 | Yes. If the loss grows by a little, the loss grows by exactly that much.
- From the inputs to the loss, starting with the inputs | This is the forward pass.
- From the loss back to the inputs, starting with the value of the loss | The value of the loss doesn't matter here. We ask how the loss reacts to itself, and that is 1.
Q. A box calculates $c = a \cdot b$ with $a = 4$ and $b = 5$. The gradient at $c$ is 2. What is the gradient at $a$?
+ 10 | Yes. It is the gradient at $c$ times the other input, $2 \cdot 5$.
- 8 | This is the gradient at $b$. Each input gets the value of the other one.
- 2 | Unchanged is the rule for an addition.
Q. A value is used in three places. How do you get its gradient?
+ Add up the gradients that come back from all three | Yes. A change in the value reaches the loss along all three paths.
- Take the largest of the three | All of the effects happen at the same time, so they have to be added.
- Take the last one that arrives | This is the mistake that you make by writing `=` where `+=` is needed.
Q. Why does training need more memory than using a finished model?
+ The results of the forward pass must be kept until the backward pass has used them | Yes. When you only use the model, each layer's result can be thrown away as soon as the next layer has it.
- The model has more weights while it is being trained | The number of weights is the same.
- The training data has to stay in memory all the time | Only one batch at a time has to be there.
:::
