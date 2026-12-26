---
needs: probability, derivatives
---
How tall is the next person who will come through the door? You can't know, but you can say something sensible. It is unlikely to be more than two metres, and it will probably be somewhere between 1.50 and 1.80. If you write down for every possible height how likely it is, you have a ==distribution==. Distributions are the way we describe things that we can't predict exactly, and in this chapter you will meet the few that come up all the time.

## A number that depends on chance

A ==random variable== is a number that depends on chance, like the result of a die, the height of a person, or the time until the next bus comes. We usually write it with a capital letter such as $X$.

If it can only take certain values, we can list them with their probabilities, and all of these add up to 1. If you guess blindly on a test with ten yes-or-no questions, the number of right answers is a random variable with the values 0 to 10. Five is the most likely value, and ten happens only once in 1024 tries.

If it can take any value in a range, like a height or a time, we need a different picture. The probability that somebody is exactly 1.7000000 metres tall is zero, because there are infinitely many possible heights. What makes sense is to ask for the probability of a range, for example from 1.70 to 1.75. So we draw a curve, and the area under the curve between two points is the probability of landing between them. The whole area is 1. The height of the curve is called the ==probability density==, and it can be larger than 1, because only the area is a probability.

## The middle

Suppose a game costs nothing and you win 10 dollars with a probability of 0.2, and otherwise you win nothing. In the long run, you win 10 dollars in every fifth game, so on average you get 2 dollars per game. This average is called the ==expected value== or the mean. You multiply each value by its probability and add everything up.

$$E[X] = \sum_x x \cdot P(X = x)$$

The name is a little unfortunate, because the expected value may be something that never happens. The expected value of a die is 3.5. What it tells you is where the average settles down if you repeat the thing very often.

When we train a model, the loss that we really want to make small is an expected value. It is the average error over everything that the model will ever see. Since we can't look at everything, we use the average over the examples that we have.

## The spread

Two cities can have the same average temperature, and still in one of them it is mild all year round, and in the other one there are hot summers and freezing winters. So we also need a number for the spread. Take the distance of each value from the mean, square it, and take the average. This is the ==variance==. Because of the square it has a strange unit, such as "squared degrees", so we often take the square root, and this is called the ==standard deviation==.

$$\operatorname{Var}(X) = E\left[(X - \mu)^2\right] \qquad \sigma = \sqrt{\operatorname{Var}(X)}$$

```py run
import numpy as np
mild = np.array([18, 20, 21, 22, 21, 18])
wild = np.array([-5, 8, 25, 38, 34, 20])
for name, t in [("mild", mild), ("wild", wild)]:
    print(f"{name}: mean {t.mean():.1f}, standard deviation {t.std():.1f}")
```

You can read the standard deviation as the typical distance from the mean. In the mild city a typical month is one or two degrees away from the average, and in the wild city it is about fifteen.

## The bell curve

One shape appears so often that it has several names. It is called the ==normal distribution==, the Gaussian, or simply the bell curve. Heights look like this, and so do measuring errors, and the numbers inside a freshly made neural network are usually drawn from it. It has two settings. The mean $\mu$ says where the middle is, and the standard deviation $\sigma$ says how wide it is.

$$p(x) = \frac{1}{\sigma \sqrt{2\pi}} \; e^{-\frac{(x - \mu)^2}{2\sigma^2}}$$

You don't need to learn this formula by heart. Look at the part that matters, which is the exponent. It contains the squared distance from the mean. When $x$ moves away from the mean, the value drops, slowly at first and then very quickly.

::: fig normal
The bell curve. The shaded part is the probability of landing within a certain distance of the mean.
:::

It is useful to remember three numbers. About 68 percent of the values lie within one standard deviation of the mean, about 95 percent within two, and about 99.7 percent within three. So if the average height in a group is 165 centimetres with a standard deviation of 7, then somebody with 180 is rare, and somebody with 190 would be very unusual.

If you subtract the mean from a value and divide by the standard deviation, you get the number of standard deviations it is away from the middle. This is called the ==z-score==, or the standardised value. It lets you compare things that are measured in different units, and it is also how we usually prepare numbers for a neural network.

## Why the bell curve is everywhere

Throw one die, and all six results are equally likely, so there is no bell at all. Now throw two dice and add them. There is only one way to get 12, but there are six ways to get 7, so the middle becomes more likely. With ten dice, the shape is a bell that you can hardly tell from the real one.

::: fig clt
Each result is the average of several dice. Take more dice and watch the shape change.
:::

This is no accident. The ==central limit theorem== says that if you add up many independent random things, the sum has a bell shape, whatever the single things looked like. A person's height is the result of many small influences, from hundreds of genes to what they ate as a child, and that is why heights form a bell.

The figure shows a second thing that is just as important. The more dice you average, the narrower the bell becomes. If you average $n$ values, the spread shrinks by the square root of $n$. To make an average ten times more exact, you need a hundred times as many values. This rule decides how many examples you need for a test and how many people you need for a survey, and we will use it in [[statistics]].

## A few others that you should know

A ==Bernoulli distribution== has only two outcomes, like one coin toss or one yes-or-no answer. It has a single number $p$, which is the probability of yes. Its mean is $p$ and its variance is $p(1-p)$.

A ==binomial distribution== counts how many times you get "yes" if you repeat that $n$ times. The number of right answers in the test above is an example.

A ==uniform distribution== gives the same chance to everything in a range. A random number generator in a computer produces numbers like that, and all the other distributions are made out of them.

A ==categorical distribution== is a die with unequal sides. There are several possible outcomes, and each has its own probability. This is what a model gives you when it decides between cat, dog and bird, and what a language model gives you for the next word, where there may be a hundred thousand possible outcomes.

Not everything is a bell. The incomes of people, the number of followers on social media and the number of times a word appears in a book all have a ==long tail==. Most values are small, and a few are gigantic. For such data the mean can be misleading. If a billionaire walks into a café, the average person in the café becomes a millionaire. The ==median==, which is the value in the middle when you put all of them in order, hardly changes.

## Turning scores into probabilities

A model often ends with a list of raw scores, for example 2.0 for cat, 1.0 for dog and −1.0 for bird. To make probabilities out of them, they have to be positive and add up to one. The usual way is to raise $e$ to the power of each score, and then to divide by the sum. This function is called ==softmax==.

$$p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

::: fig softmax
Change the scores and see what happens to the probabilities. If one goes up, all the others must go down.
:::

The raw scores are called ==logits==. You will meet softmax in almost every chapter from [[logistic-regression]] on, so it is worth playing with the figure for a minute. Notice that adding the same number to all the scores changes nothing, because only the differences count.

## Two things that go together

Tall people are usually heavier than short people. When two random variables tend to go up and down together, we say that they are correlated. The ==covariance== is the average product of their distances from their means. If you divide it by both standard deviations, you get the ==correlation==, which lies between −1 and 1. This is the cosine from [[vectors]] in a new dress, taken after the means have been subtracted.

::: fig corr
A hundred points with a chosen correlation. A value near 1 or −1 gives a thin line, and 0 gives a cloud.
:::

There are two things that a correlation can't tell you. It only sees straight lines. If the points lie on a perfect circle, the correlation is zero, although there is a very clear pattern. And it doesn't tell you why. In summer, more ice cream is sold and more people drown, so the two are correlated, but ice cream doesn't drown anybody. The heat is behind both.

::: try
Check the central limit theorem yourself. Draw 20,000 averages of $n$ uniform random numbers for $n = 1, 4, 16, 64$, and look at how the standard deviation shrinks. What happens to it each time $n$ is multiplied by four?

```py run
import numpy as np
rng = np.random.default_rng(0)
```
---
```py run
import numpy as np
rng = np.random.default_rng(0)
for n in [1, 4, 16, 64]:
    averages = rng.random((20_000, n)).mean(axis=1)
    print(n, round(averages.std(), 4))
```

It is cut in half each time, because the square root of four is two.
:::

::: quiz
Q. A bus arrives after 4 minutes with a probability of 0.5 and after 10 minutes with a probability of 0.5. What is the expected waiting time?
+ 7 minutes | Yes. It is $0.5 \cdot 4 + 0.5 \cdot 10$, although you will never wait exactly 7 minutes.
- 4 or 10 minutes, one can't say | For a single day that is true. The expected value is the average over many days.
- 14 minutes | You have added the two times without multiplying them by their probabilities.
Q. The marks in an exam are roughly normal, with mean 60 and standard deviation 10. About how many students have more than 80?
+ About 2 or 3 percent | Yes. 80 is two standard deviations above the mean. About 5 percent are further away than that, and half of them are on the upper side.
- About 5 percent | This counts both sides, the very good and the very bad ones.
- About 20 percent | This would be close for one standard deviation, where it is about 16 percent.
Q. You want an average that is three times more exact. How many more values do you need?
+ 9 times as many | Yes. The error shrinks with the square root of the number of values.
- 3 times as many | This makes it only 1.7 times more exact.
- 6 times as many | The rule is a square root, so you have to square the factor: three times three.
Q. The incomes in a town are 20, 22, 25, 30 and 900 thousand. Which number describes a typical person better?
+ The median, 25 | Yes. One very large value doesn't move it.
- The mean, about 199 | Nobody in the town earns anything close to this. The one large income has pulled it up.
- The standard deviation | This describes the spread, not the typical value.
:::
