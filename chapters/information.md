---
needs: bayes-and-likelihood
---
"The sun rose this morning." You learn nothing from this sentence, because you knew it already. "It snowed in Imphal this morning." Now you sit up. The second sentence tells you a lot, because it was so unlikely. In 1948 an engineer named Claude Shannon turned this feeling into a number, and the theory he built is behind every phone call, every compressed file, and the loss function of every language model. This chapter is short, and you will need it more often than any other from this part.

## How surprising is it?

We want a number for the surprise of an event with the probability $p$. What should it be like? If something is certain, there is no surprise, so $p = 1$ should give 0. The less likely it is, the larger the surprise. And if two things happen that have nothing to do with each other, the surprises should add up. There is only one kind of function that does all this, and it is the logarithm.

$$\text{surprise} = -\log_2 p$$

The minus sign is there because the logarithm of a number below 1 is negative. If you use the logarithm to the base 2, the unit is the ==bit==. A coin toss has $p = 1/2$, so the surprise is 1 bit. Three heads in a row have $p = 1/8$, and that is 3 bits. Something with a chance of one in a million has about 20 bits.

You can think of a bit as one question with the answer yes or no. If I have picked one of eight cards, you can find it with three questions, because each good question cuts the number of cards in half. So the number of bits is the number of good questions you need.

## The average surprise

A weather station in a desert reports "sunny" almost every day. A station in the mountains reports sun, rain, snow and fog, and you never know what comes next. The reports from the mountains tell you more. To measure this, we take the average surprise. Each outcome contributes its surprise, multiplied by how often it happens.

$$H(p) = -\sum_i p_i \log_2 p_i$$

This is called the ==entropy== of the distribution. It is large when anything can happen, and it is zero when the outcome is certain.

::: fig entropy
Four kinds of weather. Change how likely each one is, and watch the entropy.
:::

Play with the figure until you have found the largest value. It is reached when all four are equally likely, and then it is 2 bits, because two questions are enough to find one of four things. As soon as one kind of weather becomes more likely than the others, you can guess better, and the entropy goes down.

Shannon showed that the entropy is also a limit. If you want to send the weather reports with as few zeros and ones as possible, you give the common reports a short code and the rare ones a long code, as in Morse code, where the letter E is a single dot. The entropy tells you how many bits per report you need on average, even with the best code. Nobody can do better. A zip file is an attempt to come close to this limit.

## Expecting the wrong thing

Now suppose that you made your code for the desert, where "sunny" gets the shortest code, and then you move to the mountains and keep using it. It rains and snows all the time, and for each of those reports you have to use a very long code. You pay for having the wrong expectations.

Let $p$ be how often things really happen, and let $q$ be what you believed. The surprise that you feel is $-\log q_i$, because you go by your own beliefs. But the events come as often as $p_i$ says. The average is called the ==cross-entropy==.

$$H(p, q) = -\sum_i p_i \log q_i$$

If your beliefs are right, this is the same as the entropy. If they are wrong, it is larger. It can never be smaller. So if somebody asks you to make the cross-entropy as small as possible, and you may only change $q$, the best you can do is to make $q$ equal to $p$. You have to learn how the world really is.

This is exactly how we train a classifier. The model gives a probability to each possible answer, and that is $q$. The truth is $p$, and it is very simple. The right answer has the probability 1 and all the others have 0. So in the long sum only one part remains.

$$\text{loss} = -\log q_{\text{right answer}}$$

The loss is the surprise of the model when it hears the right answer. If it had given the right answer a probability of 0.9, the loss is small. If it had given it 0.01, the loss is large.

::: fig xent
The loss for one example, depending on the probability that the model gave to the right answer. In machine learning we use the natural logarithm.
:::

Look at the left side of the curve. If the model is completely sure of something and it is wrong, the loss goes to infinity. This teaches the model a kind of modesty. It is all right not to know something, but it is very expensive to be sure and wrong.

This is also what we found in [[bayes-and-likelihood]] from quite another direction. The average of $-\log q$ over all examples is the negative log-likelihood. So "make the data as likely as possible" and "be surprised as little as possible" are the same advice.

```py run
import numpy as np

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

scores = np.array([2.0, 1.0, -1.0])     # cat, dog, bird
q = softmax(scores)
print("probabilities:", q.round(3))
for i, name in enumerate(["cat", "dog", "bird"]):
    print(f"if it is a {name:4} the loss is {-np.log(q[i]):.3f}")
```

## How different are two distributions?

The cross-entropy has two parts. One part is the entropy of the world itself, and you can't do anything about it, because even a perfect forecaster is sometimes surprised. The rest is the price of your wrong beliefs. It is called the ==KL divergence==, after Solomon Kullback and Richard Leibler.

$$D_{KL}(p \,\|\, q) = H(p, q) - H(p) = \sum_i p_i \log \frac{p_i}{q_i}$$

It is zero when the two distributions are the same, and otherwise it is positive. People often call it a distance, but it isn't quite one, because it depends on the direction. The price of believing $q$ when $p$ is true is not the same as the price of believing $p$ when $q$ is true.

::: fig kl
Two distributions over the same five outcomes. Move the second one and compare the price in both directions.
:::

You can see from the formula where it hurts most. If something happens often, so that $p_i$ is large, and you believed that it is nearly impossible, so that $q_i$ is almost zero, then the fraction is gigantic. If $p_i$ is zero, you don't pay anything, whatever you believed.

You will meet the KL divergence whenever one model is supposed to stay close to another one. In [[distillation]] a small model learns to give the same probabilities as a large one. In [[preferences]] we change a language model with rewards, and we use it to keep the model from drifting too far away from what it was.

## How good is a language model?

A language model gives a probability to every next word. Take a text that the model has never seen, go through it word by word, and note how surprised the model is each time. The average is the cross-entropy, and it is the most common way to measure how good the model is. If it is lower, the model has understood more about the language.

People like to turn it into something that is easier to imagine. Raise $e$ to the power of the average loss, and you get the ==perplexity==.

$$\text{perplexity} = e^{\text{average loss}}$$

A perplexity of 20 means that the model is as unsure as if it had to choose among 20 equally likely words at every step. A model that knows nothing and has a dictionary of 50,000 words has a perplexity of 50,000, and its loss is $\ln 50{,}000 \approx 10.8$. This is a number worth knowing. When you start to train a model, the loss should begin at about this value. If it begins at 30, something is wrong before you have even started.

::: try
A model gives the next word these probabilities: "mat" 0.5, "sofa" 0.3, "moon" 0.2. What is the entropy of its belief in bits? What is its loss, with the natural logarithm, if the next word is "moon"?

```py run
import numpy as np
q = np.array([0.5, 0.3, 0.2])
```
---
```py run
import numpy as np
q = np.array([0.5, 0.3, 0.2])
print("entropy:", -(q * np.log2(q)).sum().round(3), "bits")
print("loss for moon:", -np.log(q[2]).round(3))
```

With three equally likely words the entropy would be $\log_2 3 \approx 1.58$ bits. The model is a little less unsure than that.
:::

::: quiz
Q. Which message has the largest surprise?
+ One that had a probability of 0.01 | Yes. The less likely something is, the more it tells you when it happens.
- One that had a probability of 0.5 | This is one bit, the same as a coin toss.
- One that had a probability of 0.99 | You almost knew it already, so you learn next to nothing.
Q. When is the entropy of a distribution largest?
+ When all outcomes are equally likely | Yes. Then you have no way to guess better than by chance.
- When one outcome is certain | Then the entropy is zero, because nothing can surprise you.
- When there are only two outcomes | More outcomes allow more uncertainty. Two can never give more than one bit.
Q. A classifier gives the right answer a probability of 0.001. What happens to the cross-entropy loss?
+ It is large, about 6.9 | Yes. It is $-\ln 0.001$. Being sure and wrong is expensive.
- It is small, about 0.001 | The loss is the logarithm of the probability with a minus sign. Small probabilities give large losses.
- It is 1, because the answer was wrong | The loss doesn't only count right and wrong. It looks at how sure the model was.
Q. A new language model has a dictionary of 32,000 words, and its loss at the start of training is about 10.4. Is this a good sign?
+ Yes, because a model that knows nothing should start near $\ln 32{,}000$ | Right. It gives every word about the same chance, and that is what we expect at the beginning.
- No, it should start near zero | A loss near zero means that the model already knows every next word.
- No, it should start at 32,000 | This would be the perplexity. The loss is its logarithm.
:::
