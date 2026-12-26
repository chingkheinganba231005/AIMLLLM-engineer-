---
needs: distributions
---
A woman has a medical test for a rare disease, and the result is positive. The test is good. It finds 90 percent of the people who are ill, and it gives a false alarm for only 9 percent of the healthy ones. Is she ill?

Most people say "almost certainly". Many doctors have said the same when they were asked in studies. The right answer depends on something that wasn't mentioned, which is how common the disease is. If 1 person in 100 has it, then the chance that she is ill is only about 9 percent. In this chapter you will see why, and you will learn the rule that tells us how to change our mind when new facts arrive. The second half turns this rule around and uses it to find the numbers inside a model, and that is the foundation of machine learning.

## A thousand people

The easiest way to understand the puzzle is to stop thinking in percentages and to imagine a crowd. Take a thousand people. Ten of them are ill, and nine of those get a positive test. The other 990 are healthy, and 9 percent of them, which is about 89 people, get a false alarm. So there are 98 people with a positive test, and only 9 of them are really ill. That is 9 out of 98, or about 9 percent.

::: fig crowd
A thousand people. Red means ill, and a dark ring means a positive test. Change the three numbers and watch the answer.
:::

The healthy people are so many that even a small share of them is a larger group than all the ill people together. Now raise the first slider in the figure and make the disease common. The same test suddenly becomes very convincing. A test result has no meaning by itself. It changes what you believed before.

## The rule of Bayes

In the language of [[probability]], we know $P(\text{positive} \mid \text{ill})$, and we want to know $P(\text{ill} \mid \text{positive})$. We can write the chance of "ill and positive" in two ways, starting from either side.

$$P(\text{ill}) \cdot P(\text{positive} \mid \text{ill}) = P(\text{positive}) \cdot P(\text{ill} \mid \text{positive})$$

Divide by $P(\text{positive})$, and you have ==Bayes' rule==. It was found by Thomas Bayes, an English minister of the 18th century. In general letters it is

$$P(H \mid D) = \frac{P(D \mid H) \; P(H)}{P(D)}$$

$H$ is something that you wonder about, a hypothesis, and $D$ is the data that you have seen. Every part of the formula has a name. $P(H)$ is the ==prior==, which is what you believed before. $P(D \mid H)$ is the ==likelihood==, and it says how well the data fits the hypothesis. $P(H \mid D)$ is the ==posterior==, which is what you should believe afterwards. The part at the bottom only makes sure that all the probabilities add up to one.

```py run
def update(prior, if_true, if_false):
    top = if_true * prior
    return top / (top + if_false * (1 - prior))

belief = 0.01
for test in range(1, 4):
    belief = update(belief, 0.90, 0.09)
    print(f"positive tests: {test}, chance: {belief:.3f}")
```

The old posterior becomes the new prior, and so you can go on learning, one fact at a time. After a second positive test the chance is one half, and after a third one it is above 90 percent. This assumes that the tests are independent. If the first alarm came from something in the woman's blood that confuses the test every time, a second test of the same kind tells you nothing new.

You use this rule in daily life without noticing it. If you hear a noise at night, you don't think of a burglar first, although burglars make noise. You think of the cat, because the cat is there every night.

A spam filter can be built on it as well. You start with the share of messages that are spam, and then every word in the message moves the belief a little up or down. We will build one in [[three-more-models]].

## Turning the question around

So far we knew how the world works, and we asked about one case. In machine learning it is usually the other way round. We have the data, and we want to find out how the world works.

Here is the simplest example. Somebody gives you a bent coin. You toss it ten times and get seven heads. What is the probability $p$ of heads for this coin?

You would probably say 0.7, and you would be right in a sense that we can make precise. For every possible $p$, ask how likely it is that such a coin gives exactly what we have seen. The chance of seven heads and three tails, in a given order, is

$$L(p) = p^7 (1 - p)^3$$

::: fig likelihood
How well does each possible coin explain what we have seen? The highest point of the curve is the best explanation.
:::

This function is called the likelihood. It is made of probabilities, but we read it in a new way. The data is fixed, and the unknown number $p$ is what we move. If $p$ were 0.1, seven heads would be a small miracle. If $p$ is 0.7, what we saw is as unsurprising as it can be. Choosing the value that makes the data most likely is called ==maximum likelihood==. For the coin it always gives the share of heads.

With only ten tosses, the curve is wide. A coin with 0.5 could also have given seven heads, and it wouldn't be very strange. With a thousand tosses the curve becomes a narrow peak, and then we can be quite sure.

## Why everybody works with logarithms

The likelihood of many examples is a product with one factor for each example, and you know from [[functions-and-graphs]] what happens to such products. They become so small that the computer rounds them to zero. So we take the logarithm, and the product becomes a sum.

$$\log L(p) = 7 \log p + 3 \log (1 - p)$$

The logarithm always goes up when its input goes up, so the highest point stays in the same place. And because people like to make things smaller, and not larger, they put a minus sign in front and look for the lowest point. The result is called the ==negative log-likelihood==. If a machine learning paper talks about its loss, there is a good chance that it is this.

Let us check that the lowest point is at 0.7. The derivative of $-7\log p - 3\log(1-p)$ is $-7/p + 3/(1-p)$. It is zero when $7(1-p) = 3p$, and that gives $p = 0.7$.

## Where the squared error comes from

In [[gradient-descent]] we fitted a line by making the squared errors small. Why the square? Why not the plain distance, or the fourth power? Now we can give an answer.

Suppose that the true price of a flat is the price on the line plus some random noise, and that the noise has the shape of a bell curve. Then the probability of seeing a price $y$, when the line says $\hat{y}$, is

$$p(y) \propto e^{-\frac{(y - \hat{y})^2}{2\sigma^2}}$$

Take the negative logarithm, and the $e$ disappears.

$$-\log p(y) = \frac{(y - \hat{y})^2}{2\sigma^2} + \text{something that doesn't change}$$

There is the square. So whoever makes the squared errors small is doing maximum likelihood, and is assuming that the noise is a bell curve, whether they know it or not. If you expect a few wild errors, for example because somebody typed a zero too many, the bell curve is a bad description, and the squared error will be pulled around by them. In that case the plain distance is a better choice.

In the same way, if the answer is yes or no, maximum likelihood gives us another loss, which is called cross-entropy. You will meet it in [[information]] and then use it in almost every chapter after that.

## Bringing in what you knew before

Maximum likelihood trusts the data completely. If you toss a coin three times and get three heads, it tells you that this coin will always show heads. Nobody believes that. We know something about coins before we begin, and most of them are close to fair.

Bayes' rule tells us how to use this knowledge. Multiply the likelihood by the prior, and look for the highest point of the product. With logarithms, this means that a second part is added to the loss, and it becomes large when the model takes on values that we find hard to believe. If the prior says "the weights of my model are probably small", then the extra part is the sum of the squared weights. This is the most common way to keep a model from learning nonsense, and in [[overfitting]] you will see that it works very well. It is nice to know that it isn't a trick that somebody found by accident. It is Bayes' rule.

::: try
A factory has two machines. Machine A makes 60 percent of the screws, and 1 percent of them are bad. Machine B makes the other 40 percent, and 4 percent of them are bad. You find a bad screw. How likely is it that it came from machine B? First imagine 1000 screws.
---
Of 1000 screws, 600 come from A, and 6 of those are bad. The other 400 come from B, and 16 of those are bad. So there are 22 bad screws, and 16 of them come from B. That is about 73 percent. Before you saw that the screw was bad, you would have said 40.
:::

::: quiz
Q. A test for a very rare disease is positive. Why is the person still probably healthy?
+ There are so many healthy people that their false alarms outnumber the real cases | Yes. The rarer the disease is, the stronger this effect becomes.
- The test is wrong more often than it is right | It is right for more than 90 percent of the people. The trouble comes from the large number of healthy ones.
- A positive result tells you nothing | It tells you a lot. In our example the chance rose from 1 percent to 9 percent.
Q. What is the prior in Bayes' rule?
+ What you believed before you saw the data | Yes. The data then moves this belief up or down.
- The probability of the data | This stands at the bottom of the formula and makes everything add up to one.
- What you believe after you have seen the data | That is the posterior.
Q. You see 3 heads in 12 tosses. What does maximum likelihood say about the coin?
+ The chance of heads is 0.25 | Yes. For a coin it is always the share of heads that was seen.
- The chance of heads is 0.5 | This is what your experience with coins tells you, and maximum likelihood doesn't use any experience.
- One can't say anything after so few tosses | It does give an answer. You would be right not to trust it too much, though.
Q. What do you assume when you fit a line with squared errors?
+ That the noise around the line has the shape of a bell curve | Yes. The square in the exponent of the bell curve is where the squared error comes from.
- That there is no noise at all | Then all the points would lie on the line, and any method would find it.
- That all prices are equally likely | This would be a uniform distribution, and it would not lead to a square.
:::
