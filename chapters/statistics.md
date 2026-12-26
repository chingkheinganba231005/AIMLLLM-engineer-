---
needs: distributions
---
You are cooking soup for a hundred people, and you want to know whether there is enough salt in it. You don't drink the whole pot. You stir it well, take one spoon, and taste. This is all that statistics is about. We look at a small part, and we want to say something about the whole. The questions are how far we can trust the spoon, and how to make sure that the soup was stirred.

## The whole and the part

The whole group that you care about is called the ==population==, and the part that you look at is called the ==sample==. All the voters of a country are a population, and the 1000 people who were called on the phone are a sample. In machine learning, the population is everything that your model will ever see, and the sample is your dataset.

You want to know something about the population, like the average, and you calculate the same thing for the sample. This is called an ==estimate==. It will not be exactly right, and if somebody else takes another sample, they will get a slightly different number.

::: fig polls
In truth, 40 percent of the people like the new bridge. Each dot is the result of asking a different group of people.
:::

Try the figure with 25 people in each group and then with 400. With small groups the results are all over the place. With large groups they crowd around the true value.

## How far off will we be?

From the central limit theorem in [[distributions]] we already know the answer. If you ask $n$ people, the estimates form a bell curve around the true value, and its standard deviation is

$$\text{standard error} = \frac{\sigma}{\sqrt{n}}$$

Here $\sigma$ is the spread of the single values. The spread of an estimate is called the ==standard error==, so that nobody mixes it up with the spread of the people themselves. For a yes-or-no question, $\sigma$ is $\sqrt{p(1-p)}$, which is about one half.

If you ask 400 people, the standard error is $0.5 / 20 = 0.025$. So your result will usually be within two or three percentage points of the truth.

There is a surprise in this formula. The size of the population doesn't appear in it. To find out what people think, you need about 1000 of them, whether you are asking in a city or in all of India. It is the same with the soup. If it is well stirred, one spoon is enough for a small pot and for a very large one.

## Saying how sure you are

If you only say "42 percent like the bridge", you hide how uncertain this is. It is more honest to give a range. Take the estimate and go about two standard errors to each side. This is a ==95 percent confidence interval==.

$$\text{estimate} \pm 1.96 \cdot \text{standard error}$$

What does the 95 percent mean? People often say "the true value is in this range with a probability of 95 percent". That isn't quite it. The true value is what it is, and it doesn't move. The range is what changes from sample to sample. If you repeated the whole survey a hundred times and made a range each time, about 95 of the ranges would contain the true value, and about 5 would miss it. You only have one of them, and you don't know which kind it is.

::: fig intervals
Forty surveys and their ranges. The red ones miss the true value.
:::

In machine learning you should do this for your results as well. If a model gets 87 of 100 test examples right, its accuracy is 87 percent, but the range goes from about 80 to 94. If another model gets 89, you can't say that it is better. With 10,000 test examples, a difference of two percent would mean something.

```py run
import math

def interval(right, n):
    p = right / n
    error = math.sqrt(p * (1 - p) / n)
    return round(p - 1.96 * error, 3), round(p + 1.96 * error, 3)

print(interval(87, 100))
print(interval(8700, 10_000))
```

## Letting the computer do it

For the average there is a formula. For other things, like the median, or the difference between two complicated scores, there is often none. But there is a simple method that works for almost everything, and it is called the ==bootstrap==.

The idea is a little cheeky. We would like to take many samples from the population, to see how much our result changes. We can't, because we only have one sample. So we pretend that our sample is the population, and we draw new samples from it. We put all the values into a bag, draw one, write it down, and put it back. We do this until we have as many as before. Some values will appear twice, and others not at all. We calculate our result for this new sample, and then we repeat the whole thing a few thousand times.

```py run
import numpy as np
rng = np.random.default_rng(0)

waiting = np.array([2, 3, 3, 4, 5, 5, 6, 7, 9, 12, 15, 31])
medians = []
for _ in range(5000):
    again = rng.choice(waiting, size=len(waiting), replace=True)
    medians.append(np.median(again))

print("median:", np.median(waiting))
print("range:", np.percentile(medians, [2.5, 97.5]))
```

The range from the 2.5th to the 97.5th percentile holds the middle 95 percent of the results. A percentile says how many percent of the values lie below. I use this method whenever I compare two models, because it needs no formula and hardly any thinking.

## A sample can be wrong in two ways

Everything so far was about chance. A sample may be a bit off because of bad luck, and a larger one is better. But there is another kind of error, and it doesn't get smaller when the sample grows. If you ask about the new bridge on the road that leads to the bridge, you will only meet people who drive. You could ask a million of them and still be wrong. This is called ==bias==. The soup was not stirred.

The most famous example is from 1936. An American magazine sent out ten million cards to ask who would be the next president. More than two million came back, and the magazine announced the winner with great confidence. It was the wrong one, by a wide margin. The addresses had come from telephone books and lists of car owners, and in 1936 only richer people had telephones and cars. A young man called George Gallup asked far fewer people, chose them with care, and was right.

The same thing happens in machine learning every day. A model for skin diseases that was trained mostly on photos of light skin works badly on dark skin. A model that was trained on last year's customers may be wrong about this year's. A speech recogniser that has heard only news readers can't understand your grandmother. Before you ask how much data you have, ask where it came from and who is missing.

::: fig bias
Chance and bias are two different kinds of error. More data helps against the first one only.
:::

## Two words that confuse everybody

When you calculate the variance of a sample, you will see that some programs divide by $n$ and others by $n - 1$. Both are right for their purpose. If you use the average of your own sample, the values are on average a little closer to it than to the true mean, because the average was made from them. Dividing by $n - 1$ makes up for that. For large samples it makes no difference. NumPy divides by $n$ and pandas divides by $n - 1$, and this has puzzled many people who compared the two.

The other one is "significant". In everyday language it means important. In statistics it only means that something is probably not an accident. A tiny and quite unimportant difference can be significant, if the sample is large enough. We will talk about this in the next chapter.

## Cause and effect

People who eat breakfast are healthier than people who don't. Does breakfast make you healthy? Perhaps. But people who have time for breakfast may also have more money, more regular working hours and more sleep, and those things may be what keeps them healthy. A hidden thing that influences both sides is called a ==confounder==.

You can't solve this by collecting more data of the same kind. The only safe way is an experiment. You let chance decide who eats breakfast and who doesn't. Then the two groups are alike in everything else, including all the things you haven't thought of, and if they differ afterwards, breakfast must be the reason. That is what an A/B test does, and it is where we go next.

::: try
You test a model on 50 examples and it gets 40 right. Use the bootstrap to find a 95 percent range for its accuracy, and compare it with the formula.

```py run
import numpy as np
rng = np.random.default_rng(0)
results = np.array([1] * 40 + [0] * 10)
```
---
```py run
import numpy as np
rng = np.random.default_rng(0)
results = np.array([1] * 40 + [0] * 10)
means = [rng.choice(results, size=50).mean() for _ in range(5000)]
print("bootstrap:", np.percentile(means, [2.5, 97.5]))
error = np.sqrt(0.8 * 0.2 / 50)
print("formula:  ", (0.8 - 1.96 * error).round(3), (0.8 + 1.96 * error).round(3))
```

Both say that it lies somewhere between about 0.69 and 0.91. Fifty examples are not many.
:::

::: quiz
Q. A survey of 1000 people has an error of about 3 points. How many people do you need for an error of about 1.5 points?
+ 4000 | Yes. To cut the error in half, you need four times as many people, because of the square root.
- 2000 | Twice as many people make the error only 1.4 times smaller.
- 1500 | The error shrinks much more slowly than this.
Q. A website asks its visitors, "Do you use the internet every day?" 98 percent say yes. What is wrong?
+ The sample is biased, because only people on the internet could answer | Yes. And no larger number of answers would repair it.
- The sample is too small | It could have a million answers and still say nothing about people who are not online.
- Nothing, if there were enough answers | More answers only make you more certain of a wrong number.
Q. What does a 95 percent confidence interval promise?
+ Ranges made in this way contain the true value about 95 times out of 100 | Yes. It is a promise about the method, not about the one range that you have in front of you.
- 95 percent of the people lie inside the range | The range is about the average. The people themselves are spread much more widely.
- The estimate is 95 percent correct | An estimate can't be right to a percentage. The range tells you how far off it may be.
Q. What does the bootstrap do?
+ It draws new samples from your own sample to see how much a result varies | Yes. It works for almost any number that you can calculate.
- It creates new data and so makes your sample larger | No new information appears. You only find out how uncertain your result is.
- It removes the bias from a sample | If the sample is biased, all the new samples are biased as well.
:::
