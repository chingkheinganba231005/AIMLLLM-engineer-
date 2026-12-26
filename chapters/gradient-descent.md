---
needs: gradients
---
You are walking in the mountains when thick fog comes in. You want to get down to the village in the valley, but you can only see the ground right at your feet. What can you do? You feel with your foot in which direction the ground goes down most steeply, and you take a step that way. Then you feel again and take another step. You have no map, and still you will probably reach the valley.

This is how nearly all of modern machine learning works. The landscape is the error of the model, your position is the set of numbers inside the model, and the slope under your feet is the gradient. The method is called ==gradient descent==.

## One step

Let $\theta$ (theta) stand for all the numbers in the model, and let $L(\theta)$ be the error, which is usually called the ==loss==. The gradient $\nabla L$ points uphill, so we go the other way.

$$\theta \leftarrow \theta - \eta \, \nabla L(\theta)$$

The arrow means "becomes", like the equals sign in Python. The letter $\eta$ (eta) is the ==learning rate==. It says how large the steps are, and it is the most important number that you have to choose when you train a model.

Look at what the formula does by itself. Where the ground is steep, the gradient is large, and so is the step. Near the bottom the ground gets flatter, and the steps get smaller without anyone telling them to.

::: fig walk
A valley with one unknown. Choose a learning rate and then take one step after another.
:::

Please try three things in the figure. With a very small learning rate, the point creeps along and needs a very long time. With a good one, it reaches the bottom in a few steps. With a large one, it jumps across the valley and lands higher on the other side, then jumps back even higher, and in the end it flies away. When the loss of a real model suddenly becomes gigantic, or turns into `nan` (which means "not a number"), a learning rate that is too large is the first thing to suspect.

## Learning a line

Let us use this to solve a real problem. We have five flats with their sizes and prices, and we look for the line $\hat{y} = wx + b$ that fits them best. The loss is the average of the squared errors.

$$L(w, b) = \frac{1}{n} \sum_{i=1}^{n} (w x_i + b - y_i)^2$$

We found the gradient of one squared error in the last chapter. For the average, we take the average of the gradients.

```py run
import numpy as np
x = np.array([3.0, 4.5, 5.2, 6.0, 8.0])   # size in 10 square metres
y = np.array([3.1, 4.4, 5.6, 6.1, 8.3])   # price

w, b = 0.0, 0.0
rate = 0.02
for step in range(2001):
    off = w * x + b - y
    if step in (0, 1, 2, 10, 100, 2000):
        print(f"step {step:4}  loss {np.mean(off ** 2):8.4f}  w {w:.3f}  b {b:.3f}")
    grad_w = np.mean(2 * off * x)
    grad_b = np.mean(2 * off)
    w = w - rate * grad_w
    b = b - rate * grad_b
```

There is nothing hidden here. We start with a line that is completely wrong, and in every round we ask how far off we are, in which direction the two numbers should move, and then we move them a little. The loss falls quickly in the beginning and then more and more slowly. In [[solving-equations]] we found the same line with a formula. For a line, the formula is quicker. For a neural network there is no formula, but the loop above works almost without a change.

## Using only some of the data

To find the true gradient, we have to look at every example. With a hundred million examples, we would have to go through all of them before we could take a single step. That is like asking every person in the country before you decide where to build one bus stop.

It is much better to ask a small group. We pick, say, 32 examples at random, calculate the gradient from those, and take a step. Then we pick another 32. Such a group is called a ==mini-batch==, and the method is called ==stochastic gradient descent==, or SGD. "Stochastic" is a learned word for "random".

The gradient from a small group isn't quite right. It points roughly downhill, with some wobble. But we can take thousands of these cheap steps in the time that one exact step would need, and on average they go in the right direction. When the whole dataset has been used once, we say that one ==epoch== has passed.

::: fig noisy
The same valley seen from above. The exact gradient walks straight down, and the small batches stumble. Both arrive.
:::

The size of the batch is a compromise. A larger batch gives a calmer direction, but each step costs more, and the graphics card may run out of memory. A smaller batch gives cheap and noisy steps. The noise isn't only bad. It can shake the model out of a poor place and push it on.

## Narrow valleys

In the figure with one unknown everything looked easy. With two or more, there is a new problem. A valley can be steep on two sides and almost flat along its length, like a ditch beside a road. The steepest way down then leads to the opposite wall and hardly at all along the ditch. The path goes zigzag from wall to wall and makes slow progress.

::: fig ditch
A narrow valley. Without momentum, the path swings from side to side. With momentum, the swings cancel each other and the speed along the valley builds up.
:::

You could make the steps smaller to stop the swinging, but then the way along the ditch takes for ever.

A heavy ball that rolls down the ditch does better. It keeps its speed. The pushes to the left and to the right cancel out, and the gentle push along the valley adds up. We can build this into the method by keeping a running average of the gradients, and it is called ==momentum==.

$$\mathbf{v} \leftarrow \beta \mathbf{v} + \nabla L(\theta) \qquad \theta \leftarrow \theta - \eta \, \mathbf{v}$$

The number $\beta$ (beta) is often 0.9, which means that most of the old speed is kept at every step.

There is a simpler thing that you should always do as well. A valley often becomes narrow because the inputs have very different sizes. If one column holds the age in years and another one the income in dollars, then a small change of the second weight has a huge effect, and the landscape is stretched in one direction. If you bring all inputs to a similar size first, the valley becomes rounder, and gradient descent has an easy life. You will find out how to do that in [[features-and-leakage]].

## Will we find the lowest place?

A landscape may have many valleys. If you walk down in the fog, you reach the bottom of the one where you started, and there may be a deeper one behind the next hill. The deepest one is called the ==global minimum==, and the others are called local minima.

For some problems there is only one valley. Fitting a line is one of them, and so is the method in [[logistic-regression]]. Such a loss is called ==convex==, and it looks like a bowl. Wherever you start, you end up in the same place.

The loss of a neural network is not like that at all. For a long time people believed that training would always get stuck in bad local minima. In practice it turned out to be much less of a problem than expected. In a landscape with millions of dimensions, a place where the ground goes up in every single direction is rare. Nearly always there is at least one direction that still leads down. Flat places where some directions go up and others go down are called ==saddle points==, because they look like the saddle of a horse. They can slow the training down, and the noise of the small batches and the momentum help to get past them.

It also turned out that the many good valleys are about equally good. Nobody needs the very lowest point. We need a place where the model works well on new examples, and that is a different question, which we will take up in [[overfitting]].

## When to stop

You can stop when the loss doesn't go down any more, or when the gradient is almost zero. In real projects people usually decide beforehand how many steps they can afford, and they watch the error on examples that the model has not been trained on.

It is a good habit to draw the loss after every hundred steps or so. If the curve goes down quickly and then flattens out, all is well. If it doesn't go down at all, the learning rate is too small or something is broken. If it jumps up and down wildly, the learning rate is too large. We will read such curves like a doctor in [[debugging-training]].

::: try
Use gradient descent to find the square root of 7, without using a square root. Hint: which value of $x$ makes $(x^2 - 7)^2$ as small as possible? With the chain rule, the derivative is $2(x^2 - 7) \cdot 2x$.

```py run
x = 1.0
rate = 0.01
```
---
```py run
x = 1.0
rate = 0.01
for step in range(200):
    gradient = 2 * (x ** 2 - 7) * 2 * x
    x = x - rate * gradient
print(x, x * x)
```

If you change the rate to 0.05, the steps are too large, and the point jumps around for ever without settling down. Try it.
:::

::: quiz
Q. The loss becomes larger with every step until it is `nan`. What do you change first?
+ Make the learning rate smaller | Yes. The steps jump across the valley and land higher each time.
- Make the learning rate larger | This would make the jumps even bigger.
- Train for more steps | More steps with the same rate only take you further away.
Q. Why do we subtract the gradient and don't add it?
+ It points in the direction in which the loss grows, and we want the opposite | Yes. Adding it would be gradient ascent, which climbs to the top.
- The gradient is always negative | It can have either sign. Subtracting is right in both cases.
- The learning rate is always positive | It is, but this isn't the reason. The direction of the gradient is what matters.
Q. What is a mini-batch good for?
+ We get a useful direction without going through all the data | Yes. The steps are a little noisy, but we can take very many of them.
- It gives a more exact gradient than the full data | It is less exact. The gain is that each step is so much cheaper.
- It makes sure that each example is used only once | Examples are normally used many times, once in each epoch.
Q. What does momentum do in a narrow valley?
+ The pushes from side to side cancel, and the pushes along the valley add up | Yes. This is why the path becomes straighter and faster.
- It makes the learning rate smaller near the walls | Momentum doesn't change the learning rate. It remembers the direction of earlier steps.
- It finds the deepest of all valleys | There is no such promise. It only helps to move along the one you are in.
:::
