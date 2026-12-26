---
needs: functions-and-graphs
---
Training a neural network means changing its numbers a little, again and again, so that its errors become smaller. For that we have to know one thing about each number: if I make it slightly larger, does the error go up or down, and by how much? The answer to this question is called a derivative. Everything in deep learning stands on it, and the idea is much easier than its reputation.

## How fast are you going?

You drive along a road, and after two hours you have covered 120 kilometres. On average you went 60 kilometres per hour. But the needle in your car did not stand at 60 the whole time. Sometimes it showed 90, and at the traffic lights it showed 0. What does the needle measure?

Suppose you want to know your speed at exactly three o'clock. You could look at how far you go between three o'clock and one second after three, and divide the distance by the time. If one second seems too long, because you might be braking, take a tenth of a second, or a hundredth. As the time gets shorter, the result settles down to one number. That number is your speed at three o'clock.

The derivative does this for any function. We look at what happens to the output when the input changes by a tiny amount.

$$\frac{\text{change of the output}}{\text{change of the input}} = \frac{f(x + h) - f(x)}{h}$$

Then we let the tiny amount $h$ become smaller and smaller.

::: fig secant
The red line goes through two points of the curve. Make the distance h smaller and watch it turn into the line that just touches the curve.
:::

On the graph, the fraction is the slope of the line through two points. When the points move together, the line becomes the ==tangent==, which touches the curve and has the same direction as the curve at this place. So the ==derivative== of a function at a point is the slope of its graph there. We write it as $f'(x)$, or as $\frac{df}{dx}$. You can read the second way as "a tiny change of $f$, divided by the tiny change of $x$ that caused it".

## Let the computer try it

```py run
def f(x):
    return x ** 2

for h in [1, 0.1, 0.01, 0.0001]:
    slope = (f(3 + h) - f(3)) / h
    print(h, round(slope, 6))
```

The numbers get closer and closer to 6. If you do this at other places, you find that the slope of $x^2$ at 1 is 2, at 2 it is 4, and at 5 it is 10. It is always twice the $x$. So the derivative of $x^2$ is $2x$.

We can see why this must be so with a little algebra. Multiply out $(x+h)^2$ and you get $x^2 + 2xh + h^2$. Subtract $x^2$ and divide by $h$, and $2x + h$ is left. When $h$ becomes tiny, only $2x$ remains.

Notice that the derivative is a function too. For every place $x$ it tells you how steep the original curve is there.

## The rules

Nobody goes through the steps with $h$ every time. There is a short list of results, and a few rules for putting them together. These are the ones you need.

| Function | Derivative | In words |
|---|---|---|
| $c$ (a fixed number) | $0$ | something that never changes has no slope |
| $ax + b$ | $a$ | a straight line has the same slope everywhere |
| $x^n$ | $n x^{n-1}$ | the exponent comes to the front and goes down by one |
| $e^x$ | $e^x$ | it is its own derivative |
| $\ln x$ | $1/x$ | the further to the right, the flatter it gets |

If a function is multiplied by a fixed number, so is its derivative. If two functions are added, their derivatives are added. So for $f(x) = 3x^2 + 5x + 7$ you go piece by piece and get $f'(x) = 6x + 5$. The 7 disappears, because lifting the whole curve doesn't change how steep it is.

For the product of two functions there is the ==product rule==: $(fg)' = f'g + fg'$. Each of the two gets its turn to change while the other one stays still.

The line about $e^x$ explains why this number is so popular. Its curve is at every place as steep as it is high. Where it has the height 5, its slope is 5. No other base has this property.

::: fig slope
The upper curve is the function, and the lower one is its derivative. Move the point and compare the slope above with the height below.
:::

## Up, down and flat

The sign of the derivative tells you the direction. If it is positive, the function goes up when you move to the right. If it is negative, it goes down. If it is zero, the curve is flat at this place, and that is where the interesting things are. At the bottom of a valley the curve is flat, and at the top of a hill it is flat too.

So if you are looking for the smallest value of a function, you can look for the places where the derivative is zero. Take $f(x) = x^2 - 6x + 10$. The derivative is $2x - 6$. It is zero when $x$ is 3, and there the function has its lowest value, which is 1.

For a simple function you can solve this with a pencil. For the error of a neural network with a billion numbers, nobody can. But we can still ask for the derivative at the place where we are and take a small step in the direction that goes down. This is the idea of [[gradient-descent]].

You can also take the derivative of the derivative. It is called the ==second derivative==, and it says how the slope itself is changing. If it is positive, the curve bends upwards like a bowl, and a flat place is a valley. If it is negative, the curve bends downwards like an umbrella, and a flat place is a peak. In a car, the first derivative of your position is the speed, and the second one is what pushes you into the seat.

## Two curves that you will see again

Two functions appear all through deep learning, so let us find their derivatives now.

The ==sigmoid== takes any number and squeezes it into the range between 0 and 1. That makes it useful when the output should be a probability.

$$\sigma(x) = \frac{1}{1 + e^{-x}} \qquad \sigma'(x) = \sigma(x)\,(1 - \sigma(x))$$

Its slope is largest in the middle, where it is only 0.25. Far to the left and far to the right the curve is almost flat, so the slope is nearly zero. Keep this in mind, because it will make trouble later. If the slope is zero, the network can't tell in which direction it should change, and it stops learning.

The other one is called ==ReLU==, and it is as simple as a function can be. If the input is negative, the output is 0. If it is positive, it comes out unchanged. So the slope is 0 on the left side and 1 on the right side. At zero itself there is a corner and no proper slope, and in practice people just use 0 there. Nobody has ever run into trouble because of it.

```py run
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def slope(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)

for x in [-6, 0, 2]:
    by_formula = sigmoid(x) * (1 - sigmoid(x))
    print(x, round(slope(sigmoid, x), 6), round(by_formula, 6))
```

The function `slope` steps a little to the right and a little to the left, which is more exact than stepping to one side only. Whenever you work out a derivative by hand, you can check it in this way. Don't make $h$ too small, though. With $h = 10^{-15}$ the two values are so close together that the rounding errors of the computer are larger than their difference.

::: try
Find the derivative of $f(x) = 2x^3 - 4x + 1$ with the rules, and work out its value at $x = 2$. Then check it with the computer.

```py run
def f(x):
    return 2 * x ** 3 - 4 * x + 1
```
---
The rules give $f'(x) = 6x^2 - 4$, and at $x = 2$ this is $24 - 4 = 20$.

```py run
def f(x):
    return 2 * x ** 3 - 4 * x + 1

h = 1e-5
print(round((f(2 + h) - f(2 - h)) / (2 * h), 4))
```
:::

::: quiz
Q. The derivative of the error with respect to one weight is 4. You make the weight larger by 0.01. What happens to the error?
+ It goes up by about 0.04 | Yes. The derivative says how many times larger the change of the output is than the change of the input.
- It goes up by 4 | That would need a change of about 1 in the weight. We changed it by a hundredth.
- It goes down by about 0.04 | The derivative is positive, so the error moves in the same direction as the weight. To bring it down, make the weight smaller.
Q. What is the derivative of $5x^2 + 3x - 8$?
+ $10x + 3$ | Yes. Each part is done on its own, and the fixed number disappears.
- $10x + 3 - 8$ | A fixed number doesn't change, so its derivative is 0.
- $5x + 3$ | For $x^2$ the exponent 2 comes to the front, so $5x^2$ becomes $10x$.
Q. At some place the derivative of a function is zero. What do you know?
+ The curve is flat there | Yes. It may be a valley, a peak, or a flat place on a slope, so you have to look further.
- The function has its smallest value there | It could also be a peak. The second derivative helps you to tell them apart.
- The value of the function is zero there | The derivative says how steep the curve is. It says nothing about how high it is.
Q. Why does the sigmoid cause trouble for very large inputs?
+ It is almost flat there, so its slope tells the network almost nothing | Yes. A slope near zero means that changing the weights seems to make no difference.
- Its value becomes larger than 1 | It never does. It comes close to 1 and stays below it.
- It has no derivative for large inputs | It has one everywhere. The trouble is that it is nearly zero.
:::
