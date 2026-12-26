---
needs: derivatives, matrices
---
In the last chapter a function had one input. The error of a neural network depends on millions of inputs, one for each of its weights. We want to know how the error reacts to every single one of them. This sounds like a much harder problem, and yet we only need two new ideas. The first is to look at one input at a time. The second is a rule for functions that are built from other functions, and it is called the chain rule.

## One input at a time

Suppose the profit of a tea stall depends on two things: the price $x$ of a cup, and the number of hours $y$ that it is open. To find out what the price does, you leave the hours as they are and change only the price a little. To find out what the hours do, you leave the price alone. Each of these is an ordinary derivative, because only one thing is moving. It is called a ==partial derivative==, and it is written with a rounded d.

$$f(x, y) = x^2 + 3xy \qquad \frac{\partial f}{\partial x} = 2x + 3y \qquad \frac{\partial f}{\partial y} = 3x$$

When we take the derivative for $x$, we treat $y$ as if it were a fixed number such as 5. Then $3xy$ would be $15x$, whose derivative is 15, and that is $3y$. For $y$ it is the other way round, and $x^2$ disappears, because it is now a fixed number.

## The gradient

If you put all the partial derivatives into one vector, you get the ==gradient==. It is written with a triangle that stands on its tip.

$$\nabla f = \left[ \frac{\partial f}{\partial x}, \frac{\partial f}{\partial y} \right]$$

A function with two inputs can be drawn as a landscape. The two inputs tell you where you stand on the map, and the output is the height. On a paper map, heights are shown with lines that join places of equal height, and where the lines are close together, the ground is steep.

::: fig contour
A map of a landscape. The bluer a place is, the lower it lies. The red arrow is the gradient at the point where you stand, and you can drag the point.
:::

The gradient is an arrow on the map, and it has two properties that make it valuable. It points in the direction in which the ground rises most quickly, and its length tells you how steep it is. If you walk in the opposite direction, you go down as quickly as possible. If you walk at a right angle to it, you stay at the same height. At the bottom of a valley the gradient is zero, because the ground is flat in every direction.

Why does it point uphill? If you take a small step $\mathbf{s}$, the height changes by about $\nabla f \cdot \mathbf{s}$, which is the sum of what each input contributes. This is a dot product, and you know from [[vectors]] that a dot product is largest when the two arrows point the same way.

## The chain rule

Imagine three gear wheels. When the first one turns once, the second one turns three times. When the second one turns once, the third one turns twice. How often does the third one turn when you turn the first one once? Six times, because $3 \cdot 2 = 6$.

::: fig gears
Turn the first number and see how the change travels along the chain. Every step multiplies it.
:::

The ==chain rule== says the same thing about derivatives. If $u$ depends on $x$, and $y$ depends on $u$, then

$$\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx}$$

Let us use it for $y = (3x + 1)^2$. The inner part is $u = 3x + 1$, and its derivative is 3. The outer part is $y = u^2$, and its derivative is $2u$. So the derivative of the whole is $2u \cdot 3 = 6(3x + 1)$.

You need to be able to find the inner and the outer part of a function, and with a little practice you will see them at once. It helps to imagine how you would calculate the value on a pocket calculator, one key after another. Each key is one link of the chain.

## When there is more than one way

Sometimes a change can reach the output along several paths. Suppose $x$ influences both $a$ and $b$, and $y$ depends on both of them. Then the contributions of the two paths are added.

$$\frac{dy}{dx} = \frac{\partial y}{\partial a}\frac{da}{dx} + \frac{\partial y}{\partial b}\frac{db}{dx}$$

So there are two simple instructions: multiply along each path, and add up the paths. You will see in [[backpropagation]] that this is all a computer has to do to train a neural network. It does it a few billion times.

## The gradient of a real error

Now let us do one that matters. We have a model that guesses $\hat{y} = wx + b$, we have the true value $y$, and we measure the error with the square of the difference.

$$L = (wx + b - y)^2$$

We want to know how $L$ reacts to $w$ and to $b$. The inner part is $u = wx + b - y$, which is how far we are off, and the outer part is $u^2$. Changing $w$ by a little changes $u$ by $x$ times as much. Changing $b$ changes $u$ by the same amount. So

$$\frac{\partial L}{\partial w} = 2(wx + b - y) \cdot x \qquad \frac{\partial L}{\partial b} = 2(wx + b - y)$$

Read this once more in words. The gradient is large when the guess is far off, and it is zero when the guess is right. It has a sign, so it tells us whether we guessed too high or too low. And the part for $w$ is multiplied by the input $x$, because a weight has more to answer for if the number it was multiplied by is large. If the input was zero, this weight had no influence on the result, and it gets no blame.

```py run
def loss(w, b, x=3.0, y=10.0):
    return (w * x + b - y) ** 2

w, b, x, y = 2.0, 1.0, 3.0, 10.0
off = w * x + b - y
print("by the formula:", 2 * off * x, 2 * off)

h = 1e-6
dw = (loss(w + h, b) - loss(w - h, b)) / (2 * h)
db = (loss(w, b + h) - loss(w, b - h)) / (2 * h)
print("by small steps:", round(dw, 4), round(db, 4))
```

Both ways agree. The first one needs a formula and almost no work. The second one needs no formula, but it has to calculate the loss twice for every single weight. With a million weights that would be two million calculations for one step. This is why we need the chain rule and can't get by with trying things out. The second way is still useful as a check, and it is called a ==gradient check==.

## Many inputs and many outputs

A layer of a network takes a vector and gives back a vector. If there are three inputs and two outputs, then each output can react to each input, and there are six partial derivatives. We arrange them in a table with one row for each output and one column for each input. This table is called the ==Jacobian==.

$$J = \begin{bmatrix} \dfrac{\partial y_1}{\partial x_1} & \dfrac{\partial y_1}{\partial x_2} & \dfrac{\partial y_1}{\partial x_3} \\[2ex] \dfrac{\partial y_2}{\partial x_1} & \dfrac{\partial y_2}{\partial x_2} & \dfrac{\partial y_2}{\partial x_3} \end{bmatrix}$$

For the linear function $\mathbf{y} = W\mathbf{x}$ the Jacobian is the matrix $W$ itself. That makes sense, since $W_{ij}$ says how strongly input $j$ pushes output $i$.

The chain rule looks the same for vectors, except that we now multiply matrices. If a network consists of three steps, the Jacobian of the whole is the product of three Jacobians.

$$J = J_3 \, J_2 \, J_1$$

And now something becomes important that we noted in [[matrices]]: you may choose where to begin with the multiplication. At the end of a network there is only one number, the error, so $J_3$ has a single row. If we begin on the left, with this row, then every step multiplies a row by a matrix, and that is cheap. If we begin on the right, we have to multiply whole matrices with each other, and that is terribly expensive. Starting at the output and working back to the input is called ==backpropagation==. The name sounds mysterious, and it only means that somebody chose the clever order.

::: try
Let $L = (wx - y)^2$ with $w = 0.5$, $x = 4$ and $y = 3$. Work out $\partial L / \partial w$ by hand. Should $w$ become larger or smaller to reduce the error?
---
The guess is $0.5 \cdot 4 = 2$, so we are off by $2 - 3 = -1$. The derivative is $2 \cdot (-1) \cdot 4 = -8$. It is negative, which means that the error goes down when $w$ goes up. So $w$ should become larger. This makes sense, because the guess was too low.
:::

::: quiz
Q. $f(x, y) = 5x + x y^2$. What is $\partial f / \partial y$?
+ $2xy$ | Yes. The letter $x$ is treated as a fixed number, so $5x$ disappears, and $xy^2$ becomes $x \cdot 2y$.
- $5 + y^2$ | That is the partial derivative for $x$, where $y$ is the one that is kept fixed.
- $5 + 2xy$ | The part $5x$ doesn't contain $y$, so it doesn't change when $y$ changes, and its derivative is 0.
Q. You stand on a hill, and the gradient of the height is $[0, -3]$. In which direction does it go down most quickly?
+ In the direction $[0, 3]$ | Yes. The gradient points uphill, so you go exactly the other way.
- In the direction $[0, -3]$ | This is the gradient itself, and it points in the direction of the steepest climb.
- In the direction $[1, 0]$ | This is at a right angle to the gradient, so you would stay at the same height.
Q. $u$ changes 4 times as fast as $x$, and $y$ changes half as fast as $u$. How fast does $y$ change compared with $x$?
+ 2 times as fast | Yes. You multiply along the chain, and $4 \cdot 0.5$ is 2.
- 4.5 times as fast | Adding is for separate paths. Along one chain you multiply.
- 8 times as fast | "Half as fast" is a factor of 0.5, not of 2.
Q. Why is it cheaper to go through a network from the output back to the input?
+ The error is a single number, so each step only multiplies one row by a matrix | Yes. From the other side, we would have to multiply whole matrices.
- The last layers are always the smallest | They often aren't. What matters is that the final result is one number.
- The first layers need no gradient | Every weight in every layer needs its gradient, including the first ones.
:::
