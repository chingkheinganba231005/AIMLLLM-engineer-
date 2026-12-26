---
needs: logistic-regression, matrices
---
In your brain there are about 86 billion nerve cells. Each of them receives signals from thousands of others, and when enough comes in, it sends out a signal of its own. In the 1940s two scientists, Warren McCulloch and Walter Pitts, wrote down a very simple mathematical picture of such a cell. That picture has little to do with real biology, and nobody should believe that a neural network works like a brain. But the idea of putting many simple units together turned out to be one of the best ideas in the history of computers.

You already know the simple unit. It is logistic regression. In this chapter we will see what a single unit can't do, and what happens when we connect a few of them.

## One neuron

A ==neuron== takes some numbers, multiplies each of them by a weight, adds everything up together with a bias, and then sends the result through a function that bends it.

$$z = w_1 x_1 + w_2 x_2 + \dots + b \qquad a = g(z)$$

The function $g$ is called the ==activation function==, and $a$ is the activation of the neuron. If $g$ is the sigmoid, this is exactly logistic regression.

From [[logistic-regression]] we know what such a neuron does. It draws a straight line through the plane and says yes on one side and no on the other. It is a small detector that is looking for one thing: how far does the input lie in the direction of my weights?

## A problem that one line can't solve

Suppose there is a lamp with two switches. The lamp is on when exactly one of the switches is on, and off when both are in the same position. This is called XOR, for "exclusive or".

| switch 1 | switch 2 | lamp |
|---|---|---|
| 0 | 0 | off |
| 0 | 1 | on |
| 1 | 0 | on |
| 1 | 1 | off |

Draw the four cases as points in a square. The two "on" cases lie in opposite corners. Try to separate them from the other two with one straight line. It can't be done.

::: fig xor
Two neurons draw two lines, and a third neuron combines them. Move the lines until all four corners are right.
:::

In 1969 a famous book by Marvin Minsky and Seymour Papert showed that a single layer of such neurons can't solve problems like this one, and many people lost interest in the whole field for years. But look at the figure. Two lines are enough. The first neuron asks "is at least one switch on?" The second one asks "are both of them on?" A third neuron looks at the two answers and says yes if the first is yes and the second is no.

The third neuron still draws only a straight line. But it doesn't draw it through the original square. It draws it through a new space, whose coordinates are the answers of the first two neurons, and in that space the problem is easy. This is the whole secret of deep learning. Each layer describes the input in a new way, until the last layer has an easy job.

## Layers

We arrange neurons in layers. All the neurons of a layer look at the same input, and each has its own weights. Their activations together form a vector, and this vector is the input of the next layer.

::: fig net
A small network with weights that you can read from the colours. Change the inputs and follow the numbers to the output.
:::

The first layer is just the input. The last layer gives the answer. The layers between them are called ==hidden layers==, because you see neither their input nor their output from outside. A network with more than one hidden layer is called deep, and that is all the word "deep" in deep learning means. A network of this kind, where every neuron looks at everything in the layer before, is called a ==multilayer perceptron==, or MLP.

With matrices it can be written very briefly. We put the weights of all neurons of a layer into the rows of a matrix $W$, as in [[matrices]].

$$\mathbf{h} = g(W_1 \mathbf{x} + \mathbf{b}_1) \qquad \hat{\mathbf{y}} = W_2 \mathbf{h} + \mathbf{b}_2$$

```py run
import numpy as np

def relu(z):
    return np.maximum(0, z)

rng = np.random.default_rng(0)
W1, b1 = rng.normal(size=(5, 3)), np.zeros(5)    # 3 in, 5 hidden
W2, b2 = rng.normal(size=(2, 5)), np.zeros(2)    # 5 in, 2 out

x = np.array([1.0, -0.5, 2.0])
h = relu(W1 @ x + b1)
y = W2 @ h + b2
print("hidden:", h.round(2))
print("output:", y.round(2))
print("parameters:", W1.size + b1.size + W2.size + b2.size)
```

This is called the ==forward pass==. Everything that a large language model does when it answers you is a very long version of these few lines.

## Why we need the bend

What if we leave the activation function out? Then the network is $W_2(W_1 \mathbf{x})$, and from [[matrices]] we know that two matrices, one after the other, are the same as a single matrix. A hundred layers without an activation function are no better than one. They can only draw one straight line. It is the bend between the layers that makes it worth having more than one of them.

::: fig acts
The most common activation functions. The bend is what matters, more than its exact shape.
:::

For many years people used the sigmoid or its relative, the ==tanh==, which goes from −1 to 1. Both are flat on the outside, and as you know from [[derivatives]], a flat curve means a gradient near zero and slow learning. Around 2010, people found that something much simpler works better.

$$\operatorname{ReLU}(z) = \max(0, z)$$

It lets positive numbers through and turns negative numbers into zero. It is very quick to calculate, and on the positive side its slope is always 1, so the gradient doesn't fade. It has one weakness. If a neuron gets into a state where its input is negative for all examples, its slope is always zero, and it will never change again. People call this a dead neuron. For this reason there are softer versions such as ==GELU==, which look like a ReLU with a rounded corner. Most language models use GELU or something close to it.

For the last layer, the activation depends on what you want to predict. For a number, use none at all. For yes or no, use a sigmoid. For one of several classes, use a softmax.

## Bending a line into any shape

How much can such a network express? Take one input and one output, and use ReLU. Each hidden neuron gives a line with one bend. The output neuron adds them up with weights. With many bends in the right places, you can follow any curve as closely as you like.

::: fig sum
The thin lines are the hidden neurons, and the thick one is their sum. With more neurons it can follow the curve better.
:::

There is a theorem behind this, which is called the ==universal approximation theorem==. It says that a network with a single hidden layer can come as close as you like to any continuous function, if the layer is wide enough. That sounds as if we were done. But the theorem only says that good weights exist. It doesn't say how many neurons are needed (it may be a gigantic number), and it doesn't say how to find the weights.

In practice, several layers do better than one very wide layer. With each layer, the network can build on what the last one has found. In a network for pictures, the first layers find edges, the next ones put edges together into corners and circles, and later ones put those together into eyes and wheels. A single layer would have to describe every possible wheel from scratch.

## Watching one learn

We have not said yet how the weights are found, and that is the subject of the next chapter. But you can already watch it. This small network runs here in your browser and is trained by gradient descent.

::: fig train
A network with two inputs and one hidden layer. Choose the number of hidden neurons and let it learn.
:::

With one or two neurons it can't surround the points in the middle. With three it just manages, because you need at least three lines to fence something in. With eight it has room to spare. Start it several times. It begins with other random weights each time, and sometimes it gets stuck.

::: try
Find weights for the XOR problem by hand. Use two hidden neurons with a function that gives 1 if $z > 0$ and 0 otherwise, and one output neuron of the same kind. The first hidden neuron should answer "is at least one switch on?", and the second "are both on?"

```py run
def step(z):
    return 1 if z > 0 else 0

def lamp(s1, s2):
    h1 = step(0 * s1 + 0 * s2 + 0)     # change the numbers
    h2 = step(0 * s1 + 0 * s2 + 0)
    return step(0 * h1 + 0 * h2 + 0)

for a in (0, 1):
    for b in (0, 1):
        print(a, b, lamp(a, b))
```
---
```py run
def step(z):
    return 1 if z > 0 else 0

def lamp(s1, s2):
    h1 = step(1 * s1 + 1 * s2 - 0.5)   # at least one
    h2 = step(1 * s1 + 1 * s2 - 1.5)   # both
    return step(1 * h1 - 1 * h2 - 0.5) # one, but not both

for a in (0, 1):
    for b in (0, 1):
        print(a, b, lamp(a, b))
```
:::

::: quiz
Q. What would a deep network be without activation functions?
+ No better than a single linear layer | Yes. All the matrices could be multiplied together into one.
- Faster and just as powerful | It would be a little faster, but it could only draw straight borders.
- Unable to give any output | It would give outputs. They would only be a weighted sum of the inputs.
Q. A layer has 100 inputs and 20 neurons. How many parameters does it have?
+ 2,020 | Yes. Each of the 20 neurons has 100 weights and one bias.
- 2,000 | You have forgotten the biases.
- 120 | Every neuron is connected with every input, so the numbers have to be multiplied.
Q. Why did ReLU replace the sigmoid in hidden layers?
+ Its slope is 1 for all positive inputs, so the gradient doesn't fade | Yes. The sigmoid is nearly flat for large inputs, and then learning becomes very slow.
- It gives probabilities | The sigmoid gives values between 0 and 1. The ReLU can give any positive number.
- It is the function that real nerve cells use | It was chosen because it works well and is quick, not because of biology.
Q. What does the universal approximation theorem promise?
+ That a wide enough network can come close to any continuous function | Yes. It says that good weights exist, and nothing about how to find them.
- That training will always find the best weights | It says nothing at all about training.
- That one hidden layer is the best choice in practice | Several layers usually reach the same quality with far fewer neurons.
:::
