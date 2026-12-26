---
needs: metrics, bayes-and-likelihood
---
There are three more classical methods that you should know. You won't use them every day, but each of them is built on one idea that comes back later in another form. Looking for the nearest examples is how modern systems search through millions of documents. Counting words and multiplying probabilities was the beginning of language models. And keeping a safe distance from the border is an idea that shaped the field for twenty years.

## Ask the neighbours

You want to rent out your flat and you don't know what to ask for it. So you find out what the five most similar flats nearby cost, and you take the average. This is a complete machine learning method, and it is called ==k-nearest neighbours==, or kNN. The $k$ is the number of neighbours that you ask.

For classification, the neighbours vote. There is no training at all. The model just keeps all the examples, and the work begins when a question arrives.

::: fig knn
Move the white point around. The lines lead to its nearest neighbours, and the colour of the area shows how the vote would go.
:::

With $k = 1$ the model trusts a single neighbour, and the map is full of small islands around points that landed on the wrong side. That is overfitting. With a very large $k$ everybody gets a vote, even the ones who live far away, and all the details are washed out. That is underfitting. You choose $k$ with cross-validation, as always.

What counts as near depends on the distance, so the features must have the same scale. This matters more here than in almost any other method. For texts and other long vectors, people use the cosine from [[vectors]] in place of the distance.

The method has two weaknesses. The first is time. To answer one question, you have to compare with every example, and with ten million examples this is slow. There are clever ways to find nearly the nearest ones without looking at all of them, and we will need them in [[rag]].

The second is deeper. With many features, there are no near neighbours any more. Imagine that you want to cover a tenth of the range of every feature. With one feature, this little stretch contains a tenth of the examples. With two features it is a small square with a hundredth of them. With ten features it is a ten-billionth, and you won't find a single example there. Everything is far away from everything else. This is known as the ==curse of dimensionality==. It is the reason why we first want to find good short descriptions of things before we measure distances.

```py run
from sklearn.datasets import load_digits
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier

X, y = load_digits(return_X_y=True)
for k in [1, 5, 50, 300]:
    s = cross_val_score(KNeighborsClassifier(k), X, y, cv=5)
    print(f"k = {k:3}: {s.mean():.3f}")
```

On the small pictures of digits, this simple idea is right in more than 96 percent of all cases, which is as good as logistic regression.

## Counting words

Now for a spam filter that you could build with paper and pencil. We use Bayes' rule. Before we read a message, we know what share of all messages is spam. Then we look at the words one by one, and each word changes our belief.

For that we need to know how often each word appears in spam and how often in normal messages, and we find this out by counting. If "winner" is in 20 percent of the spam and in 0.1 percent of the normal messages, it is a strong hint. If "the" appears equally often in both, it tells us nothing.

To combine the hints, we do something quite bold. We pretend that the words are independent of each other, once we know whether the message is spam. Then we can multiply their probabilities.

$$P(\text{spam} \mid \text{words}) \propto P(\text{spam}) \cdot \prod_i P(\text{word}_i \mid \text{spam})$$

This is plainly wrong. A message with "Hong" is much more likely to contain "Kong" as well. For this reason the method is called ==naive Bayes==. In spite of this, it works well, because we only need to know which of the two sides is larger, and for that a rough calculation is often enough.

```py run
import math
from collections import Counter

spam = ["win money now", "free money win prize",
        "claim your free prize now"]
ham = ["lunch at noon", "are you free for lunch",
       "the meeting is at noon now"]

def counts(messages):
    return Counter(w for m in messages for w in m.split())

S, H = counts(spam), counts(ham)
words = set(S) | set(H)

def score(message, c, prior):
    total = sum(c.values()) + len(words)
    s = math.log(prior)
    for w in message.split():
        if w in words:
            s += math.log((c[w] + 1) / total)
    return s

for m in ["free prize", "free for lunch", "meeting now"]:
    a, b = score(m, S, 0.5), score(m, H, 0.5)
    p = 1 / (1 + math.exp(b - a))
    print(f"{m:16} spam with probability {p:.2f}")
```

Two details are worth noticing. We add logarithms and don't multiply small numbers, for the reason you know. And we add 1 to every count. Without this, a word that never appeared in spam would have the probability zero, and a single such word would make the whole product zero, however much the rest smells of spam. This trick is called ==smoothing==.

Because the independence is only pretended, the probabilities are usually far too extreme. Use the method to decide, and don't believe its percentages.

It trains in the time it takes to count, it works with very little data, and it is an excellent baseline for sorting texts. If your large neural network is only one percent better than this, ask yourself whether it is worth it.

## Keeping a safe distance

Look at two groups of points that can be separated by a line. There are many lines that do it. Which one is the best? If a line passes very close to one of the points, a new point that lies a little further over would already be on the wrong side. So we should choose the line that stays as far away as possible from both groups. Think of a road between two villages, and make it as wide as you can.

::: fig margin
Turn and move the road, and try to make it as wide as possible without touching a house.
:::

This is the idea of the ==support vector machine==, or SVM. The width of the road is called the ==margin==. The points that lie at the edge of the road are the only ones that matter, and they are called the support vectors. You could remove all the others, and the road would stay where it is.

Real data usually overlaps, so no clean road exists. In that case some points are allowed to stand on the road or even on the wrong side, but each of them costs something. The loss for this is called the ==hinge loss==.

$$L = \max(0,\; 1 - y \cdot z)$$

Here $z$ is the score and $y$ is $+1$ or $-1$. A point that is on the right side and far enough away costs nothing at all. This is the difference from logistic regression, which always wants every point to be a little further away.

What if the groups can't be separated by a straight line? Suppose that the red points lie in a circle and the blue ones lie around them. We can add a new feature, the distance from the middle. In this third direction, the red points are low and the blue ones are high, and a flat sheet separates them easily. SVMs have an elegant way to do this without ever calculating the new features. The whole method only needs the dot products between pairs of points, and there are functions, called ==kernels==, that give you directly what the dot product would be in the larger space. This is called the ==kernel trick==, and it even works for spaces with infinitely many dimensions.

```py run
from sklearn.datasets import make_circles
from sklearn.svm import SVC

X, y = make_circles(400, noise=0.1, factor=0.5, random_state=0)
for kernel in ["linear", "rbf"]:
    model = SVC(kernel=kernel).fit(X[:300], y[:300])
    print(f"{kernel:7} accuracy {model.score(X[300:], y[300:]):.2f},",
          f"support vectors {len(model.support_)}")
```

Between about 1995 and 2010, SVMs were the best method for many problems. They are still a good choice when you have only a few hundred or a few thousand examples with many features, as in some medical studies. With hundreds of thousands of examples they become too slow, because they compare pairs of points.

## Which one, when?

| Method | Its idea | Good when | Not good when |
|---|---|---|---|
| Linear and logistic regression | a weighted sum | you need to explain it, or want a baseline | the truth has strong curves |
| Random forest | many trees vote | you want a good result without tuning | you need very quick answers |
| Boosted trees | each tree corrects the last ones | you want the best result on a table | there is very little data |
| k-nearest neighbours | similar things have similar answers | good distances are available | there are many features or examples |
| Naive Bayes | count and multiply | texts, very little data | you need honest probabilities |
| Support vector machine | the widest road | few examples, many features | there are very many examples |

::: try
Take the spam filter from above and add a word that appears in neither list to a message. What happens to it, and is that right? Then change the prior to 0.9 for spam and 0.1 for normal messages, and look at how the answer for "meeting now" changes.
---
A word that we have never seen is skipped by the line `if w in words`. That is reasonable, because we don't know anything about it. With the changed prior, "meeting now" becomes more suspicious, since we now expect nine out of ten messages to be spam before we have read a single word. It is the same effect as with the rare disease in [[bayes-and-likelihood]], only in the other direction.
:::

::: quiz
Q. What does kNN do during the training?
+ Almost nothing, it only stores the examples | Yes. The work is done when a question comes in, and this is why it can be slow to answer.
- It finds the best weight for each neighbour | There are no weights to find in the simple version. All of the $k$ neighbours have one vote.
- It sorts the examples into $k$ groups | That is k-means, which you will meet in the next chapter. The two are often mixed up because of the $k$.
Q. Why do we add 1 to all the counts in naive Bayes?
+ So that a word that was never seen in one class doesn't make the whole product zero | Yes. One missing word should not outweigh everything else.
- So that the probabilities add up to one | They add up to one because we divide by the total.
- So that rare words count more than common ones | It pulls all words a little towards the same value. It has nothing to do with preferring rare words.
Q. You remove a point that lies far away from the border and train the SVM again. What changes?
+ Nothing | Yes. Only the points at the edge of the road decide where it lies.
- The border moves towards the place where the point was | This would happen with logistic regression, where every point has a little influence.
- The margin gets smaller | Taking points away can't make the road narrower.
Q. Why does kNN get into trouble with 200 features?
+ In so many dimensions, no example is really near to another one | Yes. Then "nearest" doesn't mean "similar" any more.
- It can only handle numbers, and 200 features are usually words | The type of the features is a separate question.
- It needs one neighbour for each feature | There is no such rule. You choose $k$ freely.
:::
