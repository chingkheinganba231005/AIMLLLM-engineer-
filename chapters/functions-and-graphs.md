---
needs: functions
---
Many people decided at school that they are bad at maths. Very often the ideas were not the problem. The problem was the signs, which arrived quickly and were hardly ever explained in ordinary words. A line like $\hat{y}_i = \sum_j w_j x_{ij} + b$ looks frightening, and all it says is "multiply each number by its weight, add everything up, and add a bit more at the end". You could write it as three lines of Python.

This part of the book teaches the maths that machine learning uses, and only that. We will go slowly, we will draw everything that can be drawn, and we will use Python to check our results. In this first chapter we collect the tools: letters, functions, graphs, powers, logarithms, and the signs that you will meet on every page from now on.

## Letters that stand for numbers

A letter in maths is like a variable in Python. If a cup of tea costs 15, then $x$ cups cost $15 \cdot x$, and this is true whatever $x$ is. The advantage of the letter is that you can say something about all numbers at once.

When two letters stand next to each other, they are multiplied, so $ab$ means $a$ times $b$. This is the reason why mathematicians use single letters and not whole words as names. The same goes for a number in front of a letter, and $15x$ means 15 times $x$.

## Functions

You know functions from Python. You put something in, and something comes out. In maths it is the same, and we write

$$f(x) = 2x + 1$$

This says: there is a function called $f$, it takes a number that we call $x$, and it gives back two times that number plus one. So $f(3)$ is 7. In Python it would be `def f(x): return 2 * x + 1`.

You can make a table with a few inputs and outputs. And you can draw a picture of the function, which usually tells you more than the table does. Take the input as the distance to the right, and the output as the height. Each pair of input and output is then a point, and all the points together form the ==graph== of the function.

::: fig line
The graph of $f(x) = ax + b$. Change the two numbers and see what each of them does.
:::

The graph of $ax + b$ is always a straight line. The number $b$ tells you how high the line is where $x$ is zero. The number $a$ tells you how much the line goes up when you take one step to the right, and we call it the ==slope==. If $a$ is negative, the line goes down. You will need the slope again and again, so play with the figure until you can guess the line before you move the slider.

A great deal of machine learning is about lines like this one. If $x$ is the size of a flat and $f(x)$ is its price, then $a$ says how much one more square metre costs. When a machine "learns" the price of flats, it is looking for good values of $a$ and $b$.

## Powers

A power is a short way of writing a repeated multiplication. So $2^5$ is $2 \cdot 2 \cdot 2 \cdot 2 \cdot 2$, which is 32. The small number is called the ==exponent==.

If you multiply $2^3$ by $2^4$, you have three twos and four twos in a row, and that makes seven twos. So the exponents are added:

$$2^3 \cdot 2^4 = 2^{3+4} = 2^7$$

From this rule we can work out what other exponents should mean. What is $2^0$? If we multiply something by $2^0$, the exponent doesn't change, so nothing changes, and therefore $2^0$ must be 1. What is $2^{-1}$? Multiplied by $2^1$ it must give $2^0 = 1$, so it is one half. In the same way, $10^{-3}$ is one thousandth. And $9^{1/2}$ must be a number that gives 9 when it is multiplied by itself, so it is the square root of 9, which is 3.

You will see very small numbers written like $3 \cdot 10^{-4}$, or in Python `3e-4`. The 4 says that the decimal point moves four places to the left, so this is 0.0003. It is a popular learning rate for neural networks.

## Growth by multiplying

When the variable is in the exponent, as in $2^x$, we have an ==exponential function==. Each step to the right multiplies the height by the same number. At first almost nothing seems to happen, and then the curve shoots up. The savings in the bank from [[decisions-and-loops]] grew like this, and so do diseases and debts.

There is one special number that is used for this more than any other. It is called $e$, and it is about 2.718. You will see in [[derivatives]] why everybody likes it: the curve $e^x$ is at every point as steep as it is high. People also write it as $\exp(x)$. For now, just remember that it is always positive, that it is 1 when $x$ is 0, and that it gets close to zero when $x$ goes far to the left.

## Logarithms

A logarithm asks the opposite question. A power says "multiply 2 by itself five times, and what do you get?" The ==logarithm== says "how many times do I have to multiply 2 by itself to get 32?" The answer is 5, and we write $\log_2 32 = 5$.

You have met it already. In [[speed-of-programs]] we asked how often you can halve a million numbers until one is left, and the answer was about 20, because $2^{20}$ is about a million.

::: fig log
The logarithm turns "times ten" into "one more". Move the slider and compare the number with its logarithm.
:::

You can use other numbers in place of the 2. In machine learning we nearly always use $e$, and then we write $\ln x$ or simply $\log x$. The choice makes little difference, because the results are all the same up to a fixed factor.

There are two reasons why logarithms are so useful for us. The first is that they make huge ranges manageable, because a thousand, a million and a billion become 3, 6 and 9. The second is a rule that follows directly from adding exponents.

$$\log(a \cdot b) = \log a + \log b$$

A logarithm turns a multiplication into an addition. Now think about a language model that gives every word in a text a probability. The probability of the whole text is the product of a thousand numbers, each smaller than one. The result is so tiny that a computer can't store it and rounds it to zero. If you add the logarithms, you get an ordinary number such as −3,200, and nothing is lost.

```py run
import math

p = 0.05
product = 1.0
total = 0.0
for word in range(1000):
    product = product * p
    total = total + math.log(p)
print(product)
print(round(total, 1))
```

## Adding up many things

If we have many numbers, we don't give each of them its own letter. We use one letter and put a small number beside it, so $x_1$ is the first, $x_2$ is the second, and $x_i$ is number $i$, whichever that may be. It is the same as `x[i]` in Python, except that mathematicians usually start counting at 1.

To add them all up, we use the sign $\sum$, which is a large Greek S and stands for "sum".

$$\sum_{i=1}^{n} x_i = x_1 + x_2 + \dots + x_n$$

Below the sign you see the name of the counter and where it starts, and above it you see where it ends. It is a `for` loop with a running total. The sign $\prod$ is the same for multiplication. With this we can write down the average, which is the sum divided by how many there are.

$$\bar{x} = \frac{1}{n} \sum_{i=1}^{n} x_i$$

```py run
x = [4, 8, 15, 9]
total = 0
for value in x:
    total += value
mean = total / len(x)
print(mean)
```

## Largest value, and where it is

Two short words are used all the time and are easy to confuse. $\max$ is the largest value. $\operatorname{argmax}$ is the place where it is found. If the marks of four students are 60, 85, 70 and 40, then the max is 85 and the argmax is "the second student". When a program looks at a picture and gives the scores cat 0.1, dog 0.7, bird 0.2, we don't care much about the 0.7. We want to know that it belongs to "dog", so we ask for the argmax. For the smallest value there are $\min$ and $\operatorname{argmin}$, and training a model means finding an argmin.

## The signs in one place

You can come back to this table whenever a formula looks strange.

| Sign | How to read it |
|---|---|
| $x_i$ | the i-th of many values |
| $x_{ij}$ | the value in row i and column j |
| $\bar{x}$ | the average of the x values ("x bar") |
| $\hat{y}$ | a guess for y made by a model ("y hat") |
| $\sum$, $\prod$ | add them all up, multiply them all |
| $\lvert x \rvert$ | the size of x without its sign, so $\lvert -3 \rvert$ is 3 |
| $\approx$ | about equal to |
| $\propto$ | grows in step with |
| $x \in S$ | x is one of the things in S |
| $\mathbb{R}$ | all ordinary numbers, with $\mathbb{R}^3$ for lists of three of them |
| $\alpha, \beta, \gamma$ | alpha, beta, gamma |
| $\epsilon, \eta, \theta, \lambda$ | epsilon, eta, theta, lambda |
| $\mu, \sigma, \rho, \phi$ | mu, sigma, rho, phi |

The Greek letters are only letters. By habit, $\eta$ is often a learning rate, $\theta$ is often the whole set of numbers inside a model, $\mu$ is a mean, and $\epsilon$ is something very small.

::: try
Take the formula from the beginning of the chapter, $\hat{y}_i = \sum_j w_j x_{ij} + b$. Suppose there are two weights, $w = [3, 2]$, and $b = 5$. Work out $\hat{y}_i$ for the row $x_i = [4, 10]$ by hand, and then write a function in Python that does it for any row.

```py run
w = [3, 2]
b = 5

def predict(row):
    return 0

print(predict([4, 10]))
```
---
By hand it is $3 \cdot 4 + 2 \cdot 10 + 5 = 37$.

```py run
w = [3, 2]
b = 5

def predict(row):
    total = b
    for weight, value in zip(w, row):
        total += weight * value
    return total

print(predict([4, 10]))
```
:::

::: quiz
Q. A line goes through the height 4 where $x = 0$, and it drops by 2 with every step to the right. Which function is it?
+ $f(x) = -2x + 4$ | Yes. The slope is −2, because it goes down, and the height at zero is 4.
- $f(x) = 4x - 2$ | Here the two numbers have changed places. The slope is the number that is multiplied by $x$.
- $f(x) = 2x + 4$ | This line goes up. For a line that goes down, the slope has to be negative.
Q. What is $\log_{10} 100{,}000$?
+ 5 | Yes. You have to multiply ten by itself five times to get a hundred thousand.
- 10,000 | That is a hundred thousand divided by ten. The logarithm counts how many times you multiply.
- 6 | Count the zeros. A hundred thousand has five of them.
Q. Why do we add logarithms of probabilities and don't multiply the probabilities?
+ The product of many small numbers becomes too small for a computer to store | Yes. The sum of the logarithms holds the same information and stays an ordinary number.
- Adding gives a more exact probability in theory | In theory the two are the same. The trouble is only in the limits of the computer.
- Probabilities can't be multiplied | They can, and that is what the rule for independent events says. It only goes wrong for very many of them.
Q. The scores are cat 0.2, dog 0.5, bird 0.3. What is the argmax?
+ dog | Yes. The argmax is the place where the largest value is found.
- 0.5 | That is the max, which is the value itself.
- 1.0 | That is the sum of the three scores.
:::
