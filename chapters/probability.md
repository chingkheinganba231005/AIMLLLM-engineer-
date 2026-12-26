---
needs: functions-and-graphs
---
A machine learning model is hardly ever certain. A spam filter doesn't know that a message is spam. It says that the chance is 97 percent. A language model doesn't know which word comes next. It gives every word in its dictionary a chance and then picks one. So before we can talk about learning, we need a clear way to talk about chance, and that is what probability is for.

## What a probability means

We write probabilities as numbers between 0 and 1. Zero means that something never happens, and one means that it always happens. If somebody says that a coin has the probability 0.5 of showing heads, what do they mean by it?

One coin toss tells you nothing. It is either heads or tails. But if you toss the coin a thousand times, about half of the tosses will be heads, and if you toss it a million times, the share will be very close to a half. So a probability describes what happens in the long run.

::: fig coin
The share of heads after more and more tosses. In the beginning it jumps around, and later it settles down.
:::

This settling down is called the ==law of large numbers==. Please notice what it doesn't say. It doesn't say that after five heads in a row, tails is "due". The coin has no memory. The five heads are not balanced by extra tails later. They only become unimportant, because five tosses count for little among ten thousand.

Sometimes we use the same numbers for things that happen only once. "The chance of rain tomorrow is 70 percent" can't be repeated a thousand times. Here the probability says how strongly we believe something. It still has a meaning that can be checked. If you look at all the days for which a forecaster said 70 percent, it should have rained on about 70 of every 100 of them.

## Counting

In simple cases you find the probability by counting. If all outcomes are equally likely, divide the number of outcomes that you are interested in by the number of all outcomes. A die has six sides, and two of them show more than four, so $P(\text{more than } 4) = 2/6$. The letter $P$ stands for probability, and in the brackets you say what you are asking about.

There are only a few rules, and they follow from common sense.

The probability that something does not happen is one minus the probability that it does. This is more useful than it looks. Suppose you want to know the chance of at least one six in four throws. There are many ways to get that. The opposite is simple: no six in all four throws. So the answer is one minus that.

If two things can't happen at the same time, the probability that one or the other happens is the sum. If they can happen together, you have counted that case twice, so you subtract it once.

$$P(A \text{ or } B) = P(A) + P(B) - P(A \text{ and } B)$$

## Things that don't influence each other

You throw a die and toss a coin. The chance of a six is $1/6$, and in half of those cases the coin shows heads. So the chance of both is $\frac{1}{6} \cdot \frac{1}{2} = \frac{1}{12}$. Two events are ==independent== if knowing about one tells you nothing about the other, and then you may multiply.

$$P(A \text{ and } B) = P(A) \cdot P(B)$$

With this we can finish the question from above. The chance of no six in one throw is $5/6$. In four throws it is $(5/6)^4 \approx 0.48$. So the chance of at least one six is about 0.52.

```py run
import random
random.seed(1)

def at_least_one_six(throws):
    return any(random.randint(1, 6) == 6 for _ in range(throws))

n = 100_000
hits = sum(at_least_one_six(4) for _ in range(n))
print("simulated:", hits / n)
print("exact:    ", 1 - (5 / 6) ** 4)
```

This program shows you a very good way to check your thinking. If you are not sure about a probability, let the computer try it a hundred thousand times and count. People call this a simulation, and it has settled many arguments.

Be careful with the word "independent". People assume it too easily, and it can lead to terrible mistakes. If the chance that one server fails is 1 in 1000, the chance that two servers fail together is 1 in a million, but only if they fail for separate reasons. If both hang on the same power cable, it is 1 in 1000 again.

## When you know something already

Most interesting questions have an "if" in them. What is the chance of rain, if the sky is dark? What is the chance that a customer buys, if she has already put something in the basket? This is called a ==conditional probability==. It is written with an upright line, and $P(\text{rain} \mid \text{dark sky})$ is read as "the probability of rain, given a dark sky".

::: fig given
A hundred days. Knowing that the sky is dark means that we look only at the dark days and forget about the others.
:::

You get it by looking only at the cases where the condition is true, and then asking how many of those have the thing you want.

$$P(A \mid B) = \frac{P(A \text{ and } B)}{P(B)}$$

The order matters a great deal here. $P(\text{rain} \mid \text{dark sky})$ and $P(\text{dark sky} \mid \text{rain})$ are two different things. When it rains, the sky is almost always dark. When the sky is dark, it often doesn't rain. Mixing up the two is one of the most common mistakes that people make with numbers, and it happens to doctors, judges and journalists as well. In [[bayes-and-likelihood]] you will learn how to get from one to the other.

If you turn the formula around, you get a rule for "and" that is always true, whether things are independent or not.

$$P(A \text{ and } B) = P(B) \cdot P(A \mid B)$$

You can use it again and again for a longer chain, and this is how a language model works. The probability of a whole sentence is the probability of the first word, times the probability of the second word given the first, times the probability of the third word given the first two, and so on.

$$P(\text{the cat sat}) = P(\text{the}) \cdot P(\text{cat} \mid \text{the}) \cdot P(\text{sat} \mid \text{the cat})$$

If you have a program that can tell you the chances of the next word, given all the words before it, you can give a probability to any text, and you can also write new text, one word at a time. All of part 5 is about building such a program.

## Making a table

When two things are involved, it helps to write all the combinations into a table. Suppose a shop looked at 1000 messages.

| | contains "prize" | doesn't | total |
|---|---|---|---|
| spam | 180 | 120 | 300 |
| not spam | 20 | 680 | 700 |
| total | 200 | 800 | 1000 |

From this table you can read everything. The probability of spam is 300 of 1000, which is 0.3. Given that a message contains the word "prize", we look only at the first column, and there 180 of 200 are spam, which is 0.9. Given that a message is spam, we look only at the first row, and the word appears in 180 of 300, which is 0.6. You see again that the two conditional probabilities are not the same.

The step from the inner numbers to the totals at the edge has a name. It is called ==marginalising==, because the totals stand in the margin of the table. If you know the probability for every combination and you only care about one of the things, you add up over all the values of the other.

::: try
There are 23 people in a room. How likely is it that at least two of them have their birthday on the same day? Make a guess first. Then calculate it by asking for the opposite: how likely is it that all 23 birthdays are different? The second person has 364 free days out of 365, the third has 363, and so on.

```py run
different = 1.0
# your code here
print(1 - different)
```
---
```py run
different = 1.0
for person in range(23):
    different *= (365 - person) / 365
print(round(1 - different, 3))
```

It is a little more than one half. Most people guess far too low, because they think of their own birthday. But any two people will do, and among 23 people there are 253 pairs.
:::

::: quiz
Q. A fair coin has shown heads six times in a row. What is the chance of heads in the next toss?
+ One half | Yes. The coin doesn't know what happened before.
- Less than one half, because tails is due | Nothing makes up for the heads. They only become unimportant when many more tosses follow.
- More than one half, because heads is on a run | For a fair coin, each toss is independent of the others. Six heads in a row happen now and then.
Q. 80 percent of the people who bought a tent also bought a sleeping bag. What is this number?
+ P(sleeping bag, given tent) | Yes. We look only at the people who bought a tent.
- P(tent, given sleeping bag) | This would be the share of tent buyers among those who bought a sleeping bag, and it may be quite different.
- P(tent and sleeping bag) | This would be the share of both among all customers. Here we count only those who bought a tent.
Q. When may you multiply $P(A)$ and $P(B)$ to get the chance of both?
+ When $A$ and $B$ are independent | Yes. Otherwise you need $P(B) \cdot P(A \mid B)$.
- When $A$ and $B$ can't happen together | Then the chance of both is zero, and multiplying would give a wrong answer.
- Always | It is right only if knowing one of them tells you nothing about the other.
Q. Each of 100 parts works with a probability of 0.99, and the machine needs all of them. How likely is it that the machine works, if the parts are independent?
+ About 0.37 | Yes. It is $0.99^{100}$. Many small risks add up to a big one.
- 0.99 | That is the chance for a single part. All of them have to work at the same time.
- 0 | It is not impossible at all. In more than a third of the cases, everything works.
:::
