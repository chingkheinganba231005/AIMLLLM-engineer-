---
needs: statistics
---
A friend says that she can taste whether the milk was poured into the cup before the tea or after it. You don't believe her. So you prepare eight cups, four of each kind, put them in front of her in a random order, and ask her to sort them. She gets all of them right. Was it luck?

There are 70 ways to choose four cups out of eight, and only one of them is completely right. So somebody who is only guessing would manage this once in 70 tries. That is possible, but it is rare enough to make you think again. This experiment really took place, in England in the 1920s, and the man who thought about it, Ronald Fisher, turned the idea into a method that is now used in every science. Companies use it too, thousands of times a day, to decide which version of a website is better.

## Suppose that nothing is going on

The method has a slightly strange logic. We begin by assuming the boring thing: she can't taste any difference, the new medicine does nothing, the new website is as good as the old one. This assumption is called the ==null hypothesis==. Then we ask: if this were true, how often would we see a result as extreme as ours, just by chance? That number is the ==p-value==.

If the p-value is large, our result is nothing special, and we have no reason to give up the boring assumption. If it is very small, then either something rare has happened, or the assumption is wrong. In many fields people have agreed to draw the line at 0.05, which is 1 in 20. Below that they call the result ==statistically significant==. There is nothing sacred about this number, and Fisher himself only suggested it as convenient.

You can find a p-value without any formula, by playing through the boring world many times. Somebody tosses a coin 100 times and gets 61 heads. Is the coin fair?

```py run
import numpy as np
rng = np.random.default_rng(0)

heads = rng.binomial(n=100, p=0.5, size=100_000)
as_extreme = (heads >= 61) | (heads <= 39)
print("p-value:", as_extreme.mean())
```

::: fig pvalue
What a fair coin does in 100 tosses. The red part is as far from 50 as your result, or further.
:::

With a fair coin, a result at least this far from 50 comes up in about 3.5 percent of all cases. That is below 0.05, so you have some reason to doubt the coin. We counted both ends, 61 and more and also 39 and fewer, because a surprise in either direction would have made us suspicious.

## What a p-value is not

The p-value is misunderstood more often than any other number in science, so let us be careful. It is not the probability that the boring assumption is true. It is the probability of the data, if the assumption is true. You know from [[bayes-and-likelihood]] that these two are quite different things. If your friend claims that she can see the future, and she guesses a coin right five times in a row, the p-value is 0.03. You would still not believe that she sees the future.

It also doesn't tell you how large or how important an effect is. With ten million visitors, a website can find a difference of 0.01 percent and call it significant. It is probably real, and it is probably not worth the trouble.

And if the p-value is large, this doesn't prove that there is no effect. Perhaps the test was too small to see it.

## Two ways to be wrong

You can make two kinds of mistakes. A false alarm means that you see an effect where there is none. It is called a ==type I error==, and by choosing the line at 0.05 you accept that it happens in 5 percent of the cases where nothing is going on. The other mistake is to overlook an effect that is really there, and it is called a ==type II error==.

You can't make both of them small at the same time, unless you collect more data. It is like a smoke detector. If you make it more sensitive, it goes off every time somebody makes toast, and if you make it less sensitive, it may stay silent when there is a fire. The chance to discover an effect that really exists is called the ==power== of a test, and people usually want at least 80 percent.

## An A/B test

Now let us use this for the most common case in industry. The button on a website is grey, and somebody believes that a green one would bring more sales. We let chance decide for each visitor which of the two versions they see, and then we count who buys. Because the choice was random, the two groups are alike in everything except the colour. If they differ, the colour is the reason. This is called an ==A/B test==, and it is a proper experiment.

Suppose we get these numbers. Version A was seen by 5000 people and 400 of them bought something, which is 8 percent. Version B was seen by 5000 people and 460 bought something, which is 9.2 percent. Is this a real difference?

Under the boring assumption, both groups have the same chance of buying, and the best guess for it is 860 out of 10,000. The difference between two shares has a standard error too, and we can divide the difference that we saw by it.

$$z = \frac{p_B - p_A}{\sqrt{p(1-p)\left(\frac{1}{n_A} + \frac{1}{n_B}\right)}}$$

```py run
import math

def ab_test(buy_a, n_a, buy_b, n_b):
    a, b = buy_a / n_a, buy_b / n_b
    p = (buy_a + buy_b) / (n_a + n_b)
    error = math.sqrt(p * (1 - p) * (1 / n_a + 1 / n_b))
    z = (b - a) / error
    p_value = math.erfc(abs(z) / math.sqrt(2))
    return z, p_value

z, p_value = ab_test(400, 5000, 460, 5000)
print(f"z = {z:.2f}, p-value = {p_value:.3f}")
```

The difference is a little more than two standard errors, and the p-value is about 0.03. So the green button is probably better. The best thing to report is the range for the difference, because it tells people how much they may gain. Here it goes from about 0.1 to 2.3 percentage points. The gain may be large, and it may be almost nothing.

## How many people do you need?

You should answer this question before the test begins. It depends on how small an effect you want to be able to see. A tiny difference needs a huge number of visitors.

::: fig sample
How many visitors each version needs, for a power of 80 percent. The smaller the difference, the steeper the price.
:::

There is a rule of thumb that is easy to remember. If $p$ is the share of buyers and $\delta$ (delta) is the difference that you want to see, each group needs about

$$n \approx \frac{16 \, p(1-p)}{\delta^2}$$

For $p = 0.08$ and a difference of one percentage point, this gives about 12,000 visitors for each version. Because of the square, half the difference needs four times as many. If the number is larger than what your website can reach in a month, you should test a bolder change, because you will not be able to see a small one.

## How people fool themselves

The method is sound, and it is easy to misuse. These are the mistakes that you will see most often.

The first is to look at the result every day and to stop as soon as it is significant. The p-value wanders up and down while the data comes in, and if you look often enough, it will dip below 0.05 at some moment, even when there is no difference at all.

::: fig peeking
Twelve tests in which the two versions are exactly the same. Each line is a p-value that changes as visitors arrive. Red lines went below 0.05 at some moment.
:::

Decide in advance how long the test will run, and look at the result at the end. There are also special methods that allow you to look earlier, but then you have to use a stricter line.

The second mistake is to test many things at once. If you try twenty colours of a button, one of them will look significant by chance, because 1 in 20 is what 0.05 means. The same happens when a test shows no effect and somebody then searches for a group where it did, such as women over 50 on Tuesdays. If you run many tests, the line must be stricter. The simplest rule is to divide 0.05 by the number of tests, and it is called the ==Bonferroni correction==.

The third one is to measure the wrong thing. A louder headline may bring more clicks and more disappointed readers who never come back. So companies choose one main number before the test, and in addition a few numbers that must not get worse.

The fourth is to forget that people are not independent. If the same person comes ten times, that isn't ten people. You should assign the version to the person and not to the visit.

## And what about models?

When you change a machine learning model, you want to know the same thing: is the new one really better, or was it luck? Everything in this chapter applies. Use the same test examples for both models, and compare them example by example, because then the difficult examples are difficult for both. Train each model several times with different random numbers, since the luck of the start alone can make a difference of one percent. And before a new model gets all the users, give it to a small random part of them and run an A/B test. Many models that looked better on the test data turned out to be worse for real people.

::: try
Show with a simulation that looking every day leads to false alarms. Take two versions with the same chance of 10 percent, let 200 people a day see each version for 30 days, and calculate the p-value after every day. In how many of 500 such tests does it go below 0.05 at least once?

```py run
import math
import numpy as np
rng = np.random.default_rng(0)
```
---
```py run
import math
import numpy as np
rng = np.random.default_rng(0)

def p_value(a, b, n):
    p = (a + b) / (2 * n)
    error = math.sqrt(p * (1 - p) * 2 / n)
    return math.erfc(abs(a - b) / n / error / math.sqrt(2))

alarms = 0
for test in range(500):
    a = rng.binomial(200, 0.1, size=30).cumsum()
    b = rng.binomial(200, 0.1, size=30).cumsum()
    days = [p_value(a[d], b[d], 200 * (d + 1)) for d in range(30)]
    alarms += min(days) < 0.05
print(f"{alarms / 5:.0f} percent of the tests gave a false alarm")
```

If we had looked only once, at the end, it would have been about 5 percent.
:::

::: quiz
Q. A test gives a p-value of 0.02. What does this mean?
+ If there were no real difference, a result like this would come up about 2 times in 100 | Yes. It is a statement about the data in a world where nothing is going on.
- There is a 2 percent chance that there is no real difference | This turns the question around. To answer it, you would also need to know how likely the effect was before the test.
- The effect is 2 percent large | The p-value says nothing about the size of the effect.
Q. Why do we let chance decide who sees which version?
+ So that the two groups are alike in everything else | Yes. Then the version is the only thing that can explain a difference.
- So that both groups have the same number of people | They will be about equal in size, but that is not the reason. Equal groups can still be quite different.
- So that visitors don't notice that there is a test | They usually don't notice, but this has nothing to do with chance.
Q. A team tests 40 small changes, and two of them have a p-value below 0.05. What should you think?
+ This is what chance alone would produce | Yes. With 40 tests and a line at 0.05, you expect about two false alarms.
- Both changes certainly work | With so many tests, some will pass by luck. The team should test these two once more.
- The other 38 changes certainly don't work | The tests may have been too small to see a real effect.
Q. You want to be able to see a difference that is half as large as before. How many more visitors do you need?
+ Four times as many | Yes. The difference is squared in the formula.
- Twice as many | This would be enough to see a difference about 1.4 times smaller.
- The same number, with a stricter line for the p-value | A stricter line makes it even harder to see a small difference.
:::
