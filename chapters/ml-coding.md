---
needs: problem-patterns, numpy, build-a-gpt
---
A question from LeetCode shows that you can program. It doesn't show that you know what happens inside a neural network. So many companies have one more round, in which you write a small piece of machine learning yourself. "Please write k-means." "Write attention with several heads, and then add a cache." "Here is a small transformer with three mistakes in it. Find them."

This chapter has 70 tasks of this kind, and you can solve them right here. They work like the questions on LeetCode. Tap on a task, write the function and press Run. The page tries your function on a few examples and shows you the first one that goes wrong. What you have written stays in this browser, so you can go on tomorrow. Each task stands on its own, and there is an answer under each of them, with a few words about what the interviewer wants to hear.

## What such a round is like

You often have less than an hour, and sometimes only 20 minutes. Ask at the beginning which libraries you may use. Usually NumPy or PyTorch is fine, but not the one function that would do the whole task for you, such as a ready-made softmax or attention.

A few habits help more than anything else.

1. Before you write a line, write down the shape of what comes out of it, for example `# (words, size)`. Most mistakes in this round are wrong shapes.
2. Write the plain version first, with loops if you like. When it works, take the loops out.
3. Try it on a tiny example whose answer you know. If all the scores are equal, softmax has to give equal shares.
4. Say what happens with very large numbers, with an empty input and with zeros, before somebody asks you.

Shapes are worth some extra practice, because NumPy doesn't complain when it can stretch one of them. Write the two shapes under each other so that their right ends meet. Two sizes fit if they are equal or if one of them is 1, and a missing size counts as 1.

::: fig shapes
What shape comes out? Tap on your answer.
:::

If you have only a few days, begin with the tasks that people report most often. These are [softmax](#softmax), [cross-entropy](#cross-entropy), [attention with several heads](#heads), [the KV cache](#cache), [top-k and top-p](#choose), [k-means](#kmeans), [logistic regression](#logistic), [convolution](#conv), [precision and recall](#f1), and the attention with mistakes in it at the end of the list.

::: progress tasks
:::

## Data and simple models

::: task standardise | The same scale for every column | easy
Change every column of the table `train` so that its average is 0 and its standard deviation is 1. Then change the table `test` with the same numbers, because you must not learn anything from the test data. If all the values in a column of `train` are equal, only subtract the average there. Give back two new tables.

```py start
import numpy as np

def standardise(train, test):
    return train, test
```
```py test
import numpy as np
a = np.array([[1.0, 10, 5], [3, 30, 5]])
b = np.array([[2.0, 50, 6]])
test("standardise(a, b)[0]", [[-1, -1, 0], [1, 1, 0]])
test("standardise(a, b)[1]", [[0, 3, 1]])
check("a[0, 0] == 1 and b[0, 0] == 2", "Your function has changed the tables that it was given. Make new ones.")
```
---
```py answer
import numpy as np

def standardise(train, test):
    mean, std = train.mean(axis=0), train.std(axis=0)
    std = np.where(std == 0, 1, std)
    return (train - mean) / std, (test - mean) / std
```

The interviewer wants to see that the average and the spread come from the training data only. Otherwise something about the test data leaks into the model, as you saw in [[features-and-leakage]].
:::

::: task loader | Shuffled batches | easy
Write a generator that goes once through the rows of `X` and `y` in a random order and hands them out in batches of `size` rows. The last batch may be smaller. Use `rng` for the random order. A row of `X` and its label must stay together.

```py start
import numpy as np

def batches(X, y, size, rng):
    yield X, y
```
```py test
import numpy as np
X = np.arange(20).reshape(10, 2)
y = np.arange(10)
got = list(batches(X, y, 4, np.random.default_rng(0)))
test("[len(b[1]) for b in got]", [4, 4, 2])
test("sorted(np.concatenate([b[1] for b in got]))", list(range(10)))
check("all((b[0][:, 0] == 2 * b[1]).all() for b in got)", "Some rows of X have lost their labels.")
check("list(np.concatenate([b[1] for b in got])) != list(range(10))", "The rows come out in their old order.")
```
---
```py answer
import numpy as np

def batches(X, y, size, rng):
    order = rng.permutation(len(X))
    for start in range(0, len(X), size):
        rows = order[start:start + size]
        yield X[rows], y[rows]
```

Shuffle the numbers of the rows and not the data. In a real training you do this again for every epoch, so that the batches are different each time.
:::

::: task distances | All the distances without a loop | medium
`A` is a table with n points and `B` is one with m points, and each row is a point. Give back a table with n rows and m columns that holds the squared distance between every point of `A` and every point of `B`. Don't use any loop.

```py start
import numpy as np

def distances(A, B):
    pass
```
```py test
import numpy as np
A = np.array([[0.0, 0], [3, 4]])
B = np.array([[0.0, 0], [3, 0], [3, 5]])
test("distances(A, B)", [[0, 9, 34], [25, 16, 1]])
test("distances(B, A).shape", (3, 2))
rng = np.random.default_rng(0)
P, Q = rng.normal(size=(50, 8)), rng.normal(size=(40, 8))
right = [[((p - q) ** 2).sum() for q in Q] for p in P]
check("np.allclose(distances(P, Q), right)", "The result is wrong for a larger table with random numbers.")
```
---
```py answer
import numpy as np

def distances(A, B):
    a = (A ** 2).sum(axis=1)[:, None]      # (n, 1)
    b = (B ** 2).sum(axis=1)[None, :]      # (1, m)
    return np.maximum(a + b - 2 * A @ B.T, 0)
```

This uses $(a-b)^2 = a^2 + b^2 - 2ab$. The `maximum` is there because a rounding error can turn a zero into a tiny negative number, and a square root would make a nan out of it. You could also write `((A[:, None] - B[None]) ** 2).sum(-1)`. It is shorter, but it builds a table with n times m times d numbers on the way, and this may not fit into the memory.
:::

::: task nearest | The nearest neighbours decide | easy
`X` holds the known points, `y` their labels as whole numbers from 0, and `new` some new points. For each new point, find the `k` known points that are closest, and give back the label that most of them have. If two labels have equally many votes, take the smaller one.

```py start
import numpy as np

def nearest(X, y, new, k):
    pass
```
```py test
import numpy as np
X = np.array([[0.0, 0], [0, 1], [1, 0], [5, 5], [5, 6]])
y = np.array([0, 0, 1, 2, 2])
new = np.array([[0.2, 0.2], [5, 5.4], [0.9, 0.1]])
test("nearest(X, y, new, 1)", [0, 2, 1])
test("nearest(X, y, new, 3)", [0, 2, 0])
test("nearest(X, y, new, 2)", [0, 2, 0])
```
---
```py answer
import numpy as np

def nearest(X, y, new, k):
    d = ((new[:, None] - X[None]) ** 2).sum(-1)     # (new, known)
    close = np.argsort(d, axis=1)[:, :k]            # (new, k)
    return np.array([np.bincount(y[row]).argmax() for row in close])
```

`argmax` takes the first of several equal values, so ties go to the smaller label. If you say that `np.argpartition` finds the k smallest without sorting everything, you get an extra point. More about the method is in [[three-more-models]].
:::

::: task kmeans | K-means | medium
Write k-means. `X` holds the points and `centres` the centres at the start. In each of the `steps` rounds, give every point to its nearest centre, and then move every centre to the average of its points. A centre without any points stays where it is. At the end, give back the centres and the number of the nearest centre for every point.

```py start
import numpy as np

def kmeans(X, centres, steps):
    return centres, None
```
```py test
import numpy as np
X = np.array([[0.0, 0], [0, 2], [8, 8], [10, 8]])
start = np.array([[0, 1], [1, 1]])
test("kmeans(X, start, 1)[0]", [[0, 1], [9, 8]])
test("kmeans(X, start, 5)[1]", [0, 0, 1, 1])
far = np.array([[0, 0], [9, 9], [99, 99]])
test("kmeans(X, far, 5)[0]", [[0, 1], [9, 8], [99, 99]])
check("start[1, 0] == 1", "Your function has changed the centres that it was given. Make a copy first.")
```
---
```py answer
import numpy as np

def kmeans(X, centres, steps):
    centres = centres.astype(float)               # this also makes a copy

    def groups():
        d = ((X[:, None] - centres[None]) ** 2).sum(-1)
        return d.argmin(axis=1)

    for _ in range(steps):
        g = groups()
        for j in range(len(centres)):
            if (g == j).any():
                centres[j] = X[g == j].mean(axis=0)
    return centres, groups()
```

The usual follow-up questions are how you choose the first centres, how you choose their number, and what one round costs. You find the answers in [[clustering]]. One round costs the number of points times the number of centres times the number of columns.
:::

::: task cut | The best cut of a decision tree | medium
A decision tree asks "Is x smaller than t?". Here `x` holds one number for each example and `y` its class, 0 or 1. Try every place that is halfway between two different neighbouring values, and find the one with the lowest Gini impurity. The impurity of a group in which a share $p$ has the class 1 is $2p(1-p)$. The two groups count in proportion to their sizes. Give back the place and the impurity. If two places are equally good, take the smaller one.

```py start
import numpy as np

def best_cut(x, y):
    return None, None
```
```py test
import numpy as np
test("best_cut(np.array([1, 2, 8, 9]), np.array([0, 0, 1, 1]))", (5, 0))
x, y = np.array([3, 1, 4, 2]), np.array([1, 0, 1, 1])
test("best_cut(x, y)", (1.5, 0))
u, v = np.array([1, 1, 2, 2, 3]), np.array([0, 1, 1, 1, 0])
test("best_cut(u, v)", (2.5, 0.3))
```
---
```py answer
import numpy as np

def best_cut(x, y):
    order = np.argsort(x)
    x, y = x[order], y[order]
    n, ones = len(x), np.cumsum(y)
    best = None, np.inf
    for i in range(1, n):                       # i examples go to the left
        if x[i] == x[i - 1]:
            continue
        p = ones[i - 1] / i
        q = (ones[-1] - ones[i - 1]) / (n - i)
        g = (i * 2 * p * (1 - p) + (n - i) * 2 * q * (1 - q)) / n
        if g < best[1] - 1e-12:
            best = (x[i] + x[i - 1]) / 2, g
    return best
```

If you count the ones again for every place, the method is $O(n^2)$. The running sum in `ones` makes it $O(n)$ after the sorting. This is the heart of [[decision-trees]], and a real tree does it for every column.
:::

::: task line | A line through points | easy
Find the line $y = wx + b$ with gradient descent. The loss is the average of $(wx + b - y)^2$. Begin with $w = 0$ and $b = 0$, do `steps` steps with the learning rate `rate`, and give back `w` and `b`.

```py start
import numpy as np

def fit_line(x, y, rate, steps):
    return 0, 0
```
```py test
import numpy as np
x, y = np.array([0.0, 1, 2]), np.array([1.0, 3, 5])
test("fit_line(x, y, 0.1, 1)", (0.8667, 0.6))
test("fit_line(x, y, 0.1, 2)", (1.3244, 0.9067))
test("fit_line(x, y, 0.1, 2000)", (2, 1))
```
---
```py answer
import numpy as np

def fit_line(x, y, rate, steps):
    w = b = 0.0
    for _ in range(steps):
        error = w * x + b - y
        dw, db = 2 * (error * x).mean(), 2 * error.mean()
        w, b = w - rate * dw, b - rate * db
    return w, b
```

A common mistake is to change `w` first and to use the new `w` for the gradient of `b`. Calculate both gradients before you change anything. Be ready to derive them on paper, as in [[linear-regression]].
:::

::: task logistic | Logistic regression | medium
Train a logistic regression with gradient descent. `X` is a table with one example in each row, and `y` holds the classes 0 and 1. The loss is the average cross-entropy. Begin with zeros, do `steps` steps with the learning rate `rate`, and give back the weights and the bias.

```py start
import numpy as np

def fit(X, y, rate, steps):
    return None, None
```
```py test
import numpy as np
X, y = np.array([[1.0, 2], [3, 0], [0, 1]]), np.array([1, 0, 1])
test("fit(X, y, 1.0, 1)", ([-0.3333, 0.5], 0.1667))
test("fit(X, y, 0.5, 100)", ([-1.8434, 2.7505], 1.0935))
rng = np.random.default_rng(0)
Z = rng.normal(size=(300, 2)); t = (Z @ [2, -1] + 0.5 > 0) * 1
w, b = fit(Z, t, 1.0, 500)
check("(((Z @ w + b) > 0) == t).mean() > 0.97", "After 500 steps on easy data, the model is still often wrong.")
```
---
```py answer
import numpy as np

def fit(X, y, rate, steps):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ w + b)))       # (examples,)
        error = p - y
        w -= rate * X.T @ error / len(y)
        b -= rate * error.mean()
    return w, b
```

The gradient has the same simple form as in linear regression, namely the error times the input. Say this aloud, and explain that the slope of the sigmoid cancels against the slope of the logarithm. You find the calculation in [[logistic-regression]].
:::

::: task spam | Is this message spam? | medium
`spam` and `normal` are two lists of messages, and every message is a list of words. Calculate for a new `message` how much naive Bayes believes in spam, as $\log P(\text{spam} \mid \text{message}) - \log P(\text{normal} \mid \text{message})$. Add 1 to the count of every word in both classes, so that no probability is zero. The chance of a word is its count plus 1, divided by the number of all words in this class plus the number of different words in both classes together. Ignore words that are in neither list.

```py start
import math

def spam_score(spam, normal, message):
    return 0
```
```py test
spam = [["win", "money"], ["money", "now"], ["win", "win"]]
normal = [["see", "you", "now"]]
test("spam_score(spam, normal, [])", 1.0986)
test("spam_score(spam, normal, ['win'])", 2.1665)
test("spam_score(spam, normal, ['see', 'you', 'hello'])", -0.9246)
```
---
```py answer
import math
from collections import Counter

def spam_score(spam, normal, message):
    a = Counter(w for m in spam for w in m)
    b = Counter(w for m in normal for w in m)
    words = a.keys() | b.keys()
    score = math.log(len(spam) / len(normal))
    for w in message:
        if w in words:
            score += math.log((a[w] + 1) / (sum(a.values()) + len(words)))
            score -= math.log((b[w] + 1) / (sum(b.values()) + len(words)))
    return score
```

We add logarithms because the product of many small chances would become zero in the computer. The method is called naive because it pretends that the words don't depend on each other, as you read in [[three-more-models]].
:::

::: task pca | PCA | medium
Squeeze the table `X` into `k` columns with principal component analysis. Subtract the average of every column first. Give back the new table and the share of the variance that it keeps. The sign of a component doesn't matter.

```py start
import numpy as np

def pca(X, k):
    return None, None
```
```py test
import numpy as np
X = np.array([[1.0, 1], [2, 2], [3, 3], [4, 4]])
test("abs(pca(X, 1)[0])", [[2.1213], [0.7071], [0.7071], [2.1213]])
test("pca(X, 1)[1]", 1)
rng = np.random.default_rng(1)
Y = rng.normal(size=(40, 3)) * [3, 1, 0.2] + 7
test("pca(Y, 2)[0].shape", (40, 2))
test("pca(Y, 1)[1]", 0.9021)
test("pca(Y, 3)[1]", 1)
```
---
```py answer
import numpy as np

def pca(X, k):
    Z = X - X.mean(axis=0)
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    return Z @ Vt[:k].T, (S[:k] ** 2).sum() / (S ** 2).sum()
```

You could also take the eigenvectors of the covariance matrix, which gives the same directions. In both cases, be able to say why you subtract the average. Without it, the first direction would only point from zero to the middle of the cloud. See [[pca]].
:::

::: task folds | Folds for cross-validation | easy
Divide the numbers from 0 to `n` - 1 into `k` folds, without changing their order. The sizes may differ by at most one, and the larger folds come first. Give back a list of pairs `(train, check)`, in which `check` is one of the folds and `train` is everything else.

```py start
def folds(n, k):
    return []
```
```py test
test("folds(4, 2)", [([2, 3], [0, 1]), ([0, 1], [2, 3])])
test("[c for t, c in folds(5, 3)]", [[0, 1], [2, 3], [4]])
test("folds(5, 3)[1][0]", [0, 1, 4])
```
---
```py answer
def folds(n, k):
    pairs, start = [], 0
    for i in range(k):
        end = start + n // k + (i < n % k)
        train = list(range(start)) + list(range(end, n))
        pairs.append((train, list(range(start, end))))
        start = end
    return pairs
```

Mention that you would shuffle the rows first, except when they are ordered in time, and that all the rows of one person have to be in the same fold. Both are in [[overfitting]] and [[features-and-leakage]].
:::

::: task f1 | Precision, recall and F1 | easy
`truth` and `guess` are lists of zeros and ones. Give back the precision, the recall and the F1 score. Whenever you would have to divide by zero, the value is 0.

```py start
def scores(truth, guess):
    return 0, 0, 0
```
```py test
test("scores([1, 1, 0, 0, 1], [1, 0, 1, 0, 1])", (0.6667, 0.6667, 0.6667))
test("scores([1, 1, 1, 1], [1, 0, 0, 0])", (1, 0.25, 0.4))
test("scores([1, 0], [0, 0])", (0, 0, 0))
test("scores([0, 0], [1, 0])", (0, 0, 0))
```
---
```py answer
def scores(truth, guess):
    hits = sum(t and g for t, g in zip(truth, guess))
    precision = hits / sum(guess) if sum(guess) else 0
    recall = hits / sum(truth) if sum(truth) else 0
    both = precision + recall
    return precision, recall, 2 * precision * recall / both if both else 0
```

After this, you will be asked when you would care more about precision and when about recall. Have one example ready for each, such as a filter for spam and a test for a dangerous illness. See [[metrics]].
:::

::: task auc | The area under the ROC curve | medium
Calculate the AUC for the labels `truth`, which are 0 or 1, and the scores `score`. It is the chance that a random positive example has a higher score than a random negative one. If the two scores are equal, this counts as one half. Your method should still be quick for 100,000 examples.

```py start
import numpy as np

def auc(truth, score):
    pass
```
```py test
import numpy as np
test("auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])", 0.75)
test("auc([1, 0], [0.3, 0.3])", 0.5)
test("auc([0, 1, 1, 0, 1], [1, 2, 2, 2, 5])", 0.8333)
rng = np.random.default_rng(0)
many = rng.integers(0, 2, 100_000)
test("auc(many, many + rng.normal(size=100_000))", 0.7591)
```
---
```py answer
import numpy as np

def auc(truth, score):
    truth, score = np.asarray(truth), np.asarray(score)
    good, bad = score[truth == 1], np.sort(score[truth == 0])
    below = np.searchsorted(bad, good, side="left")
    up_to = np.searchsorted(bad, good, side="right")
    return ((below + up_to) / 2).mean() / len(bad)
```

Comparing every pair is $O(n^2)$. If the negative scores are sorted, binary search tells you for each positive one how many negative ones lie below it. What the number means, and when it misleads you, is in [[metrics]].
:::

::: task ndcg | How good is this order? | medium
A search engine shows some results in an order, and `useful` says how useful each of them is, from the first place to the last. The DCG of an order is the sum of `useful / log2(place + 1)`, where the first place is 1. The NDCG is the DCG divided by the DCG of the best possible order. Look only at the first `k` places in both cases. If nothing is useful at all, the answer is 0.

```py start
import math

def ndcg(useful, k):
    return 0
```
```py test
test("ndcg([3, 2, 1], 3)", 1)
test("ndcg([0, 0, 3], 3)", 0.5)
test("ndcg([1, 3, 0, 2], 2)", 0.6787)
test("ndcg([0, 0], 2)", 0)
```
---
```py answer
import math

def ndcg(useful, k):
    def dcg(order):
        return sum(u / math.log2(i + 2) for i, u in enumerate(order[:k]))
    best = dcg(sorted(useful, reverse=True))
    return dcg(useful) / best if best else 0
```

The logarithm makes a useful result count less when it comes later, because people look at the first places and seldom at the others. Some people use $2^{\text{useful}} - 1$ on top of the fraction, so ask which version is meant.
:::

## Neural networks

::: task softmax | Softmax that survives large numbers | easy
Turn scores into probabilities along the last axis. `scores` may be a single row or a table with many rows. It has to work for scores such as 1000 too, where `np.exp` alone gives infinity.

```py start
import numpy as np

def softmax(scores):
    pass
```
```py test
import numpy as np
test("softmax(np.array([1.0, 2.0, 3.0]))", [0.0900, 0.2447, 0.6652])
test("softmax(np.array([1000.0, 1001.0]))", [0.2689, 0.7311])
test("softmax(np.array([[0.0, 0.0], [-1000.0, 0.0]]))", [[0.5, 0.5], [0, 1]])
```
---
```py answer
import numpy as np

def softmax(scores):
    s = scores - scores.max(axis=-1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=-1, keepdims=True)
```

If you subtract the same number from all the scores, the result stays the same, because the factor cancels in the fraction. So we subtract the largest one, and then no exponent is above zero. Don't forget `keepdims=True`, or the division goes wrong as soon as there is more than one row.
:::

::: task cross-entropy | Cross-entropy and its gradient | medium
`scores` has one row for each example, with a raw score for every class, and `right` holds the number of the right class for each example. Give back the average cross-entropy, and also its gradient with respect to `scores`, which has the same shape as `scores`. Large scores must not break it.

```py start
import numpy as np

def cross_entropy(scores, right):
    return None, None
```
```py test
import numpy as np
scores, right = np.array([[2.0, 1.0, 0.0], [0.0, 0.0, 0.0]]), np.array([0, 2])
test("cross_entropy(scores, right)[0]", 0.7531)
test("cross_entropy(scores, right)[1]", [[-0.1674, 0.1224, 0.0450], [0.1667, 0.1667, -0.3333]])
large = np.array([[1000.0, 0.0]])
test("cross_entropy(large, np.array([1]))", (1000, [[1, -1]]))
```
---
```py answer
import numpy as np

def cross_entropy(scores, right):
    n = len(scores)
    s = scores - scores.max(axis=1, keepdims=True)
    log_p = s - np.log(np.exp(s).sum(axis=1, keepdims=True))
    gradient = np.exp(log_p)
    gradient[np.arange(n), right] -= 1
    return -log_p[np.arange(n), right].mean(), gradient / n
```

The gradient is the probability minus the truth, and you should be able to say this without calculating. The other point is that you never take the logarithm of a probability that may have become zero. That is why the function works with the raw scores, and why the loss in PyTorch wants them as well. See [[information]] and [[backpropagation]].
:::

::: task binary | Yes or no, from a raw score | easy
Here there are only two classes. `score` is an array of raw scores, before the sigmoid, and `truth` holds zeros and ones. Give back the average of the cross-entropy. A score of 1000 or of -1000 must not lead to infinity unless the loss really is that large.

```py start
import numpy as np

def binary_loss(score, truth):
    pass
```
```py test
import numpy as np
test("binary_loss(np.array([0.0, 2.0]), np.array([1, 1]))", 0.4100)
test("binary_loss(np.array([1000.0, -1000.0]), np.array([1, 0]))", 0)
test("binary_loss(np.array([1000.0]), np.array([0]))", 1000)
```
---
```py answer
import numpy as np

def binary_loss(score, truth):
    s = score
    return (np.maximum(s, 0) - s * truth + np.log1p(np.exp(-abs(s)))).mean()
```

For the class 1 the loss is $\log(1 + e^{-s})$, and for the class 0 it is $\log(1 + e^{s})$. The formula in the program is the same thing, written so that the exponent is never positive. `np.log1p(x)` is an exact way to calculate $\log(1 + x)$ when x is tiny.
:::

::: task gradients | The gradients of a small network | hard
A network calculates `h = relu(X @ W1 + b1)` and then `out = h @ W2 + b2`. The loss is the average of `(out - Y) ** 2` over all the numbers in the table. Give back the loss and the gradients for `W1`, `b1`, `W2` and `b2`, in this order. Use nothing but NumPy.

```py start
import numpy as np

def gradients(X, Y, W1, b1, W2, b2):
    h = np.maximum(X @ W1 + b1, 0)
    out = h @ W2 + b2
    loss = ((out - Y) ** 2).mean()
    return loss, None, None, None, None
```
```py test
import numpy as np
rng = np.random.default_rng(3)
X, Y = rng.normal(size=(5, 3)), rng.normal(size=(5, 2))
P = [rng.normal(size=(3, 4)), rng.normal(size=4), rng.normal(size=(4, 2)), rng.normal(size=2)]
def by_small_steps(i, h=1e-5):
    g = np.zeros_like(P[i])
    for at in np.ndindex(g.shape):
        old = P[i][at]
        P[i][at] = old + h; up = gradients(X, Y, *P)[0]
        P[i][at] = old - h; down = gradients(X, Y, *P)[0]
        P[i][at] = old; g[at] = (up - down) / (2 * h)
    return g
dW1, db1, dW2, db2 = [by_small_steps(i) for i in range(4)]
test("gradients(X, Y, *P)[1]", dW1, 1e-4)
test("gradients(X, Y, *P)[2]", db1, 1e-4)
test("gradients(X, Y, *P)[3]", dW2, 1e-4)
test("gradients(X, Y, *P)[4]", db2, 1e-4)
```
---
```py answer
import numpy as np

def gradients(X, Y, W1, b1, W2, b2):
    z = X @ W1 + b1                       # (examples, hidden)
    h = np.maximum(z, 0)
    out = h @ W2 + b2                     # (examples, outputs)
    loss = ((out - Y) ** 2).mean()

    d_out = 2 * (out - Y) / Y.size        # (examples, outputs)
    d_W2, d_b2 = h.T @ d_out, d_out.sum(axis=0)
    d_z = d_out @ W2.T * (z > 0)          # (examples, hidden)
    d_W1, d_b1 = X.T @ d_z, d_z.sum(axis=0)
    return loss, d_W1, d_b1, d_W2, d_b2
```

Go backwards and give every intermediate result its own name. The gradient of a weight matrix is always "what came in, turned on its side, times what comes back". If you are unsure about the order of a product, the shapes tell you. The whole story is in [[backpropagation]].
:::

::: task value | A small engine for gradients | hard
Complete the class `Value`, so that it can add and multiply, and so that `backward()` calculates the gradient of the result with respect to every value that was used. A value may be used more than once.

```py start
class Value:
    def __init__(self, data):
        self.data = data
        self.grad = 0.0

    def __add__(self, other):
        return Value(self.data + other.data)

    def __mul__(self, other):
        return Value(self.data * other.data)

    def relu(self):
        return Value(max(0.0, self.data))

    def backward(self):
        pass
```
```py test
def grads(f, *numbers):
    v = [Value(float(n)) for n in numbers]
    out = f(*v)
    out.backward()
    return [out.data] + [x.grad for x in v]
def simple(a, b):
    return a * b + a
def twice(a):
    b = a + a
    return b * b
def long_way(a, b):
    c = a * b
    d = c + a
    e = (c + d).relu()
    return e * d
def asleep(a):
    return a.relu() * a
test("grads(simple, 2, -3)", [-4, -2, 2])
test("grads(twice, 3)", [36, 24])
test("grads(long_way, 2, 3)", [112, 112, 60])
test("grads(asleep, -2)", [0, 0])
```
---
```py answer
class Value:
    def __init__(self, data, parents=(), back=lambda grad: ()):
        self.data = data
        self.grad = 0.0
        self.parents = parents
        self.back = back            # the gradient for each parent

    def __add__(self, other):
        return Value(self.data + other.data, (self, other),
                     lambda g: (g, g))

    def __mul__(self, other):
        return Value(self.data * other.data, (self, other),
                     lambda g: (g * other.data, g * self.data))

    def relu(self):
        return Value(max(0.0, self.data), (self,),
                     lambda g: (g * (self.data > 0),))

    def backward(self):
        order, seen = [], set()
        def visit(v):
            if v not in seen:
                seen.add(v)
                for p in v.parents:
                    visit(p)
                order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):
            for p, g in zip(v.parents, v.back(v.grad)):
                p.grad += g
```

There are two traps. The gradients have to be added up with `+=`, because a value can have an influence in several ways. And a value may pass its gradient on only when all of it has arrived, which is why we need the topological order. You built the same thing step by step in [[backpropagation]].
:::

::: task numeric | Check a gradient | easy
`f` takes an array and gives back one number. Calculate its gradient at `x` with two small steps for every entry, that is $(f(x + h) - f(x - h)) / 2h$. The array may have any shape, and it must be unchanged at the end.

```py start
import numpy as np

def numeric_gradient(f, x, h=1e-5):
    pass
```
```py test
import numpy as np
def cubes(x):
    return (x ** 3).sum()
def mixed(x):
    return x[0, 0] * x[1, 1] + 5 * x[0, 1]
p, q = np.array([1.0, 2.0, -1.0]), np.array([[2.0, 0.0], [1.0, 3.0]])
test("numeric_gradient(cubes, p)", [3, 12, 3])
test("numeric_gradient(mixed, q)", [[3, 5], [0, 2]])
test("p", [1, 2, -1], 0)
```
---
```py answer
import numpy as np

def numeric_gradient(f, x, h=1e-5):
    g = np.zeros_like(x)
    for at in np.ndindex(x.shape):
        old = x[at]
        x[at] = old + h
        up = f(x)
        x[at] = old - h
        down = f(x)
        x[at] = old
        g[at] = (up - down) / (2 * h)
    return g
```

This is much too slow for training, because every weight needs two runs of the whole model. But it is the best way to find out whether a backward pass that you have written is right. Offer it in an interview without being asked.
:::

::: task adam | One step of Adam | medium
Do one step of Adam for the weights `w` with the gradient `g`. `m` is the moving average of the gradients and `v` the one of their squares, and both begin with zeros. `t` is the number of the step and begins with 1. Give back the new `w`, `m` and `v`, and don't forget the correction for the first steps.

```py start
import numpy as np

def adam(w, g, m, v, t, rate=0.001, b1=0.9, b2=0.999, eps=1e-8):
    return w, m, v
```
```py test
import numpy as np
w, g, zero = np.array([1.0, 1.0]), np.array([10.0, -0.1]), np.zeros(2)
test("adam(w, g, zero, zero, 1)", ([0.999, 1.001], [1, -0.01], [0.1, 0.00001]), 1e-6)
def three_steps():
    a, m, v = np.array([1.0]), np.zeros(1), np.zeros(1)
    for t in (1, 2, 3):
        a, m, v = adam(a, 2 * a, m, v, t, rate=0.1)
    return a
test("three_steps()", [0.7016])
```
---
```py answer
import numpy as np

def adam(w, g, m, v, t, rate=0.001, b1=0.9, b2=0.999, eps=1e-8):
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g ** 2
    m_fair = m / (1 - b1 ** t)
    v_fair = v / (1 - b2 ** t)
    return w - rate * m_fair / (np.sqrt(v_fair) + eps), m, v
```

Both averages start at zero, so they are much too small in the beginning, and the two divisions repair this. Look at the first test. One gradient is 10 and the other is -0.1, and still both weights move by the same 0.001. If you are asked about AdamW, it also makes the weights a little smaller in each step, but separately from the gradient. See [[optimisers]].
:::

::: task schedule | Warm up, then slow down | easy
Write a function for the learning rate at a given `step`. During the first `warm` steps it grows in a straight line from 0 to `top`. After that it falls along half a cosine wave, and at the step `total` it reaches 0.

```py start
import math

def rate(step, top, warm, total):
    pass
```
```py test
test("[rate(s, 1.0, 10, 110) for s in (0, 5, 10)]", [0, 0.5, 1])
test("[rate(s, 1.0, 10, 110) for s in (35, 60, 110)]", [0.8536, 0.5, 0])
test("rate(60, 0.003, 10, 110)", 0.0015, 1e-6)
```
---
```py answer
import math

def rate(step, top, warm, total):
    if step < warm:
        return top * step / warm
    done = (step - warm) / (total - warm)       # from 0 to 1
    return top * (1 + math.cos(math.pi * done)) / 2
```

You may be asked why the warm-up is there. At the beginning the weights are random and the averages inside Adam are still unreliable, so large steps can do damage that is hard to repair. See [[optimisers]].
:::

::: task dropout | Dropout | easy
During the training, set each number of `x` to zero with the chance `p`, and make the numbers that are left larger, so that the average stays the same. When the model is in use, `training` is False and nothing may change. Take your random numbers from `rng`.

```py start
import numpy as np

def dropout(x, p, training, rng):
    return x
```
```py test
import numpy as np
ones, rng = np.ones((200, 200)), np.random.default_rng(0)
test("dropout(np.array([1.0, 2.0]), 0.5, False, rng)", [1, 2])
check("abs((dropout(ones, 0.2, True, rng) == 0).mean() - 0.2) < 0.02", "The share of the zeros should be close to p.")
check("abs(dropout(ones, 0.2, True, rng).mean() - 1) < 0.02", "The average has changed. Make the numbers that are left larger.")
test("np.unique(dropout(ones, 0.2, True, rng))", [0, 1.25])
```
---
```py answer
import numpy as np

def dropout(x, p, training, rng):
    if not training or p == 0:
        return x
    stays = rng.random(x.shape) >= p
    return x * stays / (1 - p)
```

If you divide by `1 - p` already during the training, there is nothing to do later when the model is in use. The famous mistake in practice is to forget `model.eval()` in PyTorch, and then dropout is still active while you test.
:::

::: task norms | Layer norm and RMS norm | easy
Write two functions that bring the numbers of each word to a similar size. Both work along the last axis. `layer_norm` subtracts the average, divides by the square root of the variance plus `eps`, multiplies by `gain` and adds `shift`. `rms_norm` subtracts nothing. It divides by the square root of the average of the squares plus `eps`, and multiplies by `gain`.

```py start
import numpy as np

def layer_norm(x, gain, shift, eps=1e-5):
    return x

def rms_norm(x, gain, eps=1e-5):
    return x
```
```py test
import numpy as np
x = np.array([[1.0, 2, 3], [10, 10, 40]])
one, zero = np.ones(3), np.zeros(3)
test("layer_norm(x, one, zero)", [[-1.2247, 0, 1.2247], [-0.7071, -0.7071, 1.4142]])
test("layer_norm(x, 2 * one, one)[0]", [-1.4495, 1, 3.4495])
test("rms_norm(x, one)", [[0.4629, 0.9258, 1.3887], [0.4082, 0.4082, 1.6330]])
test("layer_norm(np.zeros((2, 5, 3)), one, one).shape", (2, 5, 3))
```
---
```py answer
import numpy as np

def layer_norm(x, gain, shift, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return gain * (x - mean) / np.sqrt(var + eps) + shift

def rms_norm(x, gain, eps=1e-5):
    size = np.sqrt((x ** 2).mean(axis=-1, keepdims=True) + eps)
    return gain * x / size
```

Say along which axis you calculate, because this is the whole difference to batch norm. Each word is treated on its own, so the result doesn't depend on the other examples in the batch. Most new language models use the RMS version, since it is cheaper and works just as well. See [[healthy-training]] and [[modern-llms]].
:::

::: task batch-norm | Batch norm | medium
Write a layer that remembers. During the training it uses the average and the variance of every column of the batch, and it also updates its own `mean` and `var`, so that the new value is `(1 - momentum)` times the old one plus `momentum` times the one of the batch. When `training` is False, it uses its own `mean` and `var`. Divide by the square root of the variance plus `eps`. Leave out the gain and the shift.

```py start
import numpy as np

class BatchNorm:
    def __init__(self, size, momentum=0.1, eps=1e-5):
        self.mean, self.var = np.zeros(size), np.ones(size)
        self.momentum, self.eps = momentum, eps

    def __call__(self, x, training):
        return x
```
```py test
import numpy as np
x, layer = np.array([[1.0, 0.0], [3.0, 4.0]]), BatchNorm(2)
test("layer(x, True)", [[-1, -1], [1, 1]])
test("(layer.mean, layer.var)", ([0.2, 0.2], [1, 1.3]))
test("layer(x, False)", [[0.8, -0.1754], [2.8, 3.3328]])
test("(layer.mean, layer.var)", ([0.2, 0.2], [1, 1.3]))
```
---
```py answer
import numpy as np

class BatchNorm:
    def __init__(self, size, momentum=0.1, eps=1e-5):
        self.mean, self.var = np.zeros(size), np.ones(size)
        self.momentum, self.eps = momentum, eps

    def __call__(self, x, training):
        mean, var = self.mean, self.var
        if training:
            mean, var, m = x.mean(axis=0), x.var(axis=0), self.momentum
            self.mean = (1 - m) * self.mean + m * mean
            self.var = (1 - m) * self.var + m * var
        return (x - mean) / np.sqrt(var + self.eps)
```

The interviewer usually wants to hear what goes wrong. With very small batches the average of the batch is unreliable, and if you forget to switch from training to use, the answer for one example depends on the others. This is one reason why language models don't use it.
:::

::: task conv | Convolution | medium
Slide some filters over a picture, as a convolutional layer does. `image` has the shape (channels, height, width) and `filters` has the shape (number, channels, h, w). First put `pad` zeros around the picture on every side. Then move each filter by `stride` places at a time, multiply it with the piece under it, and add everything up. Give back an array with the shape (number, new height, new width).

```py start
import numpy as np

def conv(image, filters, stride=1, pad=0):
    pass
```
```py test
import numpy as np
image = np.arange(16.0).reshape(1, 4, 4)
edge, total = np.array([[[[1.0, -1.0]]]]), np.ones((1, 1, 3, 3))
test("conv(image, edge)", [-np.ones((4, 3))])
test("conv(image, total)", [[[45, 54], [81, 90]]])
test("conv(image, total, stride=2, pad=1)", [[[10, 24], [51, 90]]])
colour, two = np.ones((3, 5, 5)), np.ones((2, 3, 2, 2))
test("conv(colour, two, stride=2)", 12 * np.ones((2, 2, 2)))
```
---
```py answer
import numpy as np

def conv(image, filters, stride=1, pad=0):
    image = np.pad(image, ((0, 0), (pad, pad), (pad, pad)))
    n, _, h, w = filters.shape
    rows = (image.shape[1] - h) // stride + 1
    cols = (image.shape[2] - w) // stride + 1
    out = np.zeros((n, rows, cols))
    for i in range(rows):
        for j in range(cols):
            a, b = i * stride, j * stride
            piece = image[:, a:a + h, b:b + w]       # (channels, h, w)
            out[:, i, j] = (filters * piece).sum(axis=(1, 2, 3))
    return out
```

The formula for the new size, (size + 2 pad - filter) // stride + 1, is worth learning by heart. If you have time left, say how you would get rid of the loops. You collect all the pieces in one large table and do a single matrix product. See [[cnn]].
:::

::: task rnn | A simple recurrent layer | easy
Read the rows of `x` one after another, and keep a memory `h` that begins with zeros. For each row, the new memory is `tanh(row @ Wx + h @ Wh + b)`. Give back a table with the memory after every row.

```py start
import numpy as np

def rnn(x, Wx, Wh, b):
    pass
```
```py test
import numpy as np
x, Wx, Wh, b = np.array([[1.0], [0.0], [0.0]]), np.array([[1.0, 0.5]]), np.eye(2), np.zeros(2)
test("rnn(x, Wx, Wh, b)", [[0.7616, 0.4621], [0.6420, 0.4318], [0.5663, 0.4068]])
test("rnn(x, Wx, 0 * Wh, b + 1)[2]", [0.7616, 0.7616])
```
---
```py answer
import numpy as np

def rnn(x, Wx, Wh, b):
    h, out = np.zeros(len(b)), []
    for row in x:
        h = np.tanh(row @ Wx + h @ Wh + b)
        out.append(h)
    return np.array(out)
```

Look at the first test. Only the first input is not zero, and its trace gets weaker with every step. This is the short memory of [[rnn]]. The steps have to be done one after another, and that is the main reason why the transformer has replaced this layer.
:::

::: task clip | Gradients that are too long | easy
`grads` is a list of arrays with different shapes. Calculate the length of all of them together, as if they were one long arrow. If it is larger than `limit`, multiply all of them by the same factor so that their length becomes `limit`. Give back the new list and the old length.

```py start
import numpy as np

def clip(grads, limit):
    return grads, 0
```
```py test
import numpy as np
g = [np.array([3.0, 0.0]), np.array([[4.0]])]
test("clip(g, 1.0)", ([[0.6, 0], [[0.8]]], 5))
test("clip(g, 10.0)", ([[3, 0], [[4]]], 5))
test("clip([np.zeros(2)], 1.0)", ([[0, 0]], 0))
```
---
```py answer
import numpy as np

def clip(grads, limit):
    length = np.sqrt(sum((g ** 2).sum() for g in grads))
    factor = min(1.0, limit / (length + 1e-6))
    return [g * factor for g in grads], length
```

If you clip each array on its own, the arrow points in another direction afterwards. With one common factor, it only gets shorter. The small number in the fraction prevents a division by zero. In a training, also write down the old length, because it is the first thing to look at when something goes wrong, as in [[debugging-training]].
:::

::: task nms | Throw away the double boxes | medium
A detector often finds the same thing several times. `boxes` has one row `x1, y1, x2, y2` for each box, and `scores` says how sure the detector is. Take the box with the best score, throw away all the others that overlap with it by more than `limit`, and go on with those that are left. The overlap of two boxes is the area that they share, divided by the area that they cover together. Give back the numbers of the boxes that you keep, with the best one first.

```py start
import numpy as np

def keep(boxes, scores, limit):
    return []
```
```py test
import numpy as np
boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30], [0, 0, 10, 4]])
scores = np.array([0.8, 0.9, 0.5, 0.7])
test("keep(boxes, scores, 0.5)", [1, 3, 2])
test("keep(boxes, scores, 0.2)", [1, 2])
test("keep(boxes, scores, 0.85)", [1, 0, 3, 2])
```
---
```py answer
import numpy as np

def keep(boxes, scores, limit):
    x1, y1, x2, y2 = boxes.T
    area = (x2 - x1) * (y2 - y1)
    order, kept = np.argsort(-scores), []
    while len(order):
        i, rest = order[0], order[1:]
        kept.append(int(i))
        wide = np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest])
        high = np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest])
        shared = np.maximum(wide, 0) * np.maximum(high, 0)
        overlap = shared / (area[i] + area[rest] - shared)
        order = rest[overlap <= limit]
    return kept
```

Two boxes that don't touch give a negative width or height, and both `maximum` calls are needed because two negative numbers would give a positive area. The overlap is called IoU, and the whole method is called non-maximum suppression. It is asked in nearly every interview for work with cameras.
:::

::: task contrastive | Which text belongs to which picture? | medium
Row `i` of `images` and row `i` of `texts` belong together. Bring every row to the length 1, and calculate the scores between all the pictures and all the texts as dot products, divided by `temperature`. The loss is the average of two cross-entropies. In one of them each picture has to find its text, and in the other each text has to find its picture.

```py start
import numpy as np

def contrastive_loss(images, texts, temperature):
    pass
```
```py test
import numpy as np
a, b = np.eye(3), 5 * np.eye(3)
test("contrastive_loss(a, b, 1.0)", 0.5514)
test("contrastive_loss(a, b, 0.05)", 0)
c, d = np.array([[1.0, 0], [1, 1]]), np.array([[2.0, 1], [0, 3]])
test("contrastive_loss(c, d, 0.5)", 0.5212)
```
---
```py answer
import numpy as np

def contrastive_loss(images, texts, temperature):
    a = images / np.linalg.norm(images, axis=1, keepdims=True)
    b = texts / np.linalg.norm(texts, axis=1, keepdims=True)
    s = a @ b.T / temperature                  # (pictures, texts)

    def loss(s):                               # the right one is on the diagonal
        s = s - s.max(axis=1, keepdims=True)
        log_p = s - np.log(np.exp(s).sum(axis=1, keepdims=True))
        return -np.diag(log_p).mean()

    return (loss(s) + loss(s.T)) / 2
```

CLIP was trained with this loss, and models for searching by meaning are trained in nearly the same way. All the other rows of the batch serve as wrong answers, so larger batches make the task harder and the model better.
:::

::: task kl | How different are two distributions? | easy
Calculate the KL divergence $\sum p \log(p / q)$ of two lists of probabilities. Where `p` is 0, the term counts as 0. If somewhere `q` is 0 and `p` isn't, the answer is infinity.

```py start
import math

def kl(p, q):
    return 0
```
```py test
test("kl([0.5, 0.5], [0.5, 0.5])", 0)
test("kl([0.5, 0.5], [0.9, 0.1])", 0.5108)
test("kl([1.0, 0.0], [0.5, 0.5])", 0.6931)
test("kl([0.5, 0.5], [1.0, 0.0])", float("inf"))
```
---
```py answer
import math

def kl(p, q):
    total = 0
    for a, b in zip(p, q):
        if a > 0:
            if b == 0:
                return math.inf
            total += a * math.log(a / b)
    return total
```

The last two tests show that the order matters. The number asks how surprised you are if you expect q and the world does p. You need it for distillation, for learning from preferences and for watching whether the data has changed. See [[information]].
:::

::: task noise | Make a picture noisy | easy
In a diffusion model, a picture `x` gets noisier with every step. `keep` holds a number for each step that says which part of the picture survives this step, and the number for the step `t` counts as well (the first step is 0). Multiply all of them up to `t`, and call the result $a$. Then the noisy picture is $\sqrt{a}\,x + \sqrt{1 - a}\,\varepsilon$, where $\varepsilon$ is the given `noise`. Do it without a loop over the steps.

```py start
import numpy as np

def make_noisy(x, t, keep, noise):
    return x
```
```py test
import numpy as np
x, noise, part = np.array([1.0, -1.0]), np.array([0.5, 0.5]), np.array([0.9, 0.8, 0.5])
test("make_noisy(x, 0, part, noise)", [1.1068, -0.7906])
test("make_noisy(x, 2, part, noise)", [1.0, -0.2])
test("make_noisy(x, 1, part, 0 * noise)", [0.8485, -0.8485])
```
---
```py answer
import numpy as np

def make_noisy(x, t, keep, noise):
    a = np.prod(keep[:t + 1])
    return np.sqrt(a) * x + np.sqrt(1 - a) * noise
```

The point is that you can jump to any step at once. Otherwise the training would have to add the noise a thousand times for every picture. The model then learns to guess the noise from the noisy picture and the step. See [[diffusion]].
:::

## Language models

::: task merges | Learn the merges of a tokeniser | medium
Byte pair encoding begins with single letters. It finds the pair of neighbours that appears most often, joins it wherever it appears, and does the same again. Do this `n` times for `text`, and give back the list of the pairs in the order in which they were joined. If two pairs appear equally often, take the one that comes first in the alphabet. Stop earlier if there are no pairs left. A space counts as a letter.

```py start
from collections import Counter

def learn_merges(text, n):
    parts = list(text)
    return []
```
```py test
test("learn_merges('hug hug pug hugs', 1)", [("u", "g")])
test("learn_merges('hug hug pug hugs', 3)", [("u", "g"), ("h", "ug"), (" ", "hug")])
test("learn_merges('aaaa', 5)", [("a", "a"), ("aa", "aa")])
```
---
```py answer
from collections import Counter

def join(parts, pair):
    out, i = [], 0
    while i < len(parts):
        if tuple(parts[i:i + 2]) == pair:
            out.append(parts[i] + parts[i + 1])
            i += 2
        else:
            out.append(parts[i])
            i += 1
    return out

def learn_merges(text, n):
    parts, merges = list(text), []
    for _ in range(n):
        pairs = Counter(zip(parts, parts[1:]))
        if not pairs:
            break
        best = min(pairs, key=lambda p: (-pairs[p], p))
        merges.append(best)
        parts = join(parts, best)
    return merges
```

A real tokeniser counts each different word only once and remembers how often it appears, which is much faster. If the interviewer asks for more speed, this is the first thing to say. The method is explained in [[tokenisation]].
:::

::: task encode | Cut a word with the merges | medium
Now `merges` is a list of pairs, in the order in which they were learned. Cut `word` into tokens. Begin with its letters. As long as there are neighbours that form a known pair, take the pair that was learned first and join it everywhere in the word.

```py start
def encode(word, merges):
    return list(word)
```
```py test
rules = [("u", "g"), ("h", "ug"), ("n", "a"), ("na", "na")]
test("encode('hugs', rules)", ["hug", "s"])
test("encode('banana', rules)", ["b", "a", "nana"])
test("encode('abc', [('b', 'c'), ('a', 'b')])", ["a", "bc"])
test("encode('', rules)", [])
```
---
```py answer
def encode(word, merges):
    rank = {pair: i for i, pair in enumerate(merges)}
    parts = list(word)
    while True:
        known = [p for p in zip(parts, parts[1:]) if p in rank]
        if not known:
            return parts
        pair = min(known, key=rank.get)
        out, i = [], 0
        while i < len(parts):
            if tuple(parts[i:i + 2]) == pair:
                out.append(parts[i] + parts[i + 1])
                i += 2
            else:
                out.append(parts[i])
                i += 1
        parts = out
```

The order of the merges is the important part. In the third test, `ab` is a known pair too, but `bc` was learned earlier, so it comes first.
:::

::: task attention | Attention | medium
Write attention. `q` has the shape (words, size), `k` has (others, size) and `v` has (others, any size). `mask` is None or a table with the shape (words, others), in which False means that this word must not look there. Give back the result and the weights. It should also work when all the arrays have more axes in front, for example one for the batch.

```py start
import numpy as np

def attention(q, k, v, mask=None):
    return None, None
```
```py test
import numpy as np
q, k = np.array([[1.0, 0.0], [0.0, 2.0]]), np.array([[1.0, 0.0], [0.0, 1.0]])
v = np.array([[10.0], [20.0]])
test("attention(q, k, v)[1]", [[0.6698, 0.3302], [0.1956, 0.8044]])
test("attention(q, k, v)[0]", [[13.3024], [18.0444]])
low = np.array([[True, False], [True, True]])
test("attention(q, k, v, low)[1]", [[1, 0], [0.1956, 0.8044]])
b = np.random.default_rng(0).normal(size=(3, 2, 5, 4))
test("attention(b, b, b)[1].sum(axis=-1)", np.ones((3, 2, 5)))
```
---
```py answer
import numpy as np

def attention(q, k, v, mask=None):
    s = q @ k.swapaxes(-1, -2) / np.sqrt(k.shape[-1])   # (..., words, others)
    if mask is not None:
        s = np.where(mask, s, -np.inf)
    s = s - s.max(axis=-1, keepdims=True)
    weights = np.exp(s)
    weights /= weights.sum(axis=-1, keepdims=True)
    return weights @ v, weights
```

Three things will be asked. We divide by the root of the size because the dot products grow with it, and then the softmax would give nearly everything to one word. The mask has to be applied before the softmax, or else the weights don't add up to 1. And the softmax runs along the last axis, over the words that are looked at. See [[attention]].
:::

::: task mask | Who may look at whom? | easy
Several texts have been filled up at the end to `size` tokens, and `lengths` says how many real tokens each of them has. Give back a table of True and False with the shape (texts, size, size). A token may look at itself and at everything before it, but nobody may look at the filling.

```py start
import numpy as np

def make_mask(lengths, size):
    pass
```
```py test
import numpy as np
test("make_mask([3], 3)", [[[True, False, False], [True, True, False], [True, True, True]]])
test("make_mask([1, 2], 2)", [[[True, False], [True, False]], [[True, False], [True, True]]])
test("make_mask([4, 2, 3], 5).shape", (3, 5, 5))
```
---
```py answer
import numpy as np

def make_mask(lengths, size):
    before = np.tril(np.ones((size, size), dtype=bool))     # (size, size)
    real = np.arange(size) < np.array(lengths)[:, None]     # (texts, size)
    return before & real[:, None, :]
```

`real[:, None, :]` has the shape (texts, 1, size), so it is stretched over all the rows. It belongs to the columns, because the columns are the tokens that are looked at. If you put the new axis at the end, the wrong tokens are hidden, and no error tells you so.
:::

::: task heads | Attention with several heads | medium
`x` has the shape (words, size), and the four weight matrices all have the shape (size, size). Calculate `q`, `k` and `v`, and cut each of them into `heads` equal parts along the last axis. Every head does its own attention. Put the results next to each other again and multiply them by `Wo`. No word may look at a later one.

```py start
import numpy as np

def multi_head(x, Wq, Wk, Wv, Wo, heads):
    pass
```
```py test
import numpy as np
rng = np.random.default_rng(0)
x = rng.normal(size=(5, 8))
W = [rng.normal(size=(8, 8)) for _ in range(4)]
def slowly(x, Wq, Wk, Wv, Wo, heads):
    q, k, v, d = x @ Wq, x @ Wk, x @ Wv, x.shape[1] // heads
    out = np.zeros_like(x)
    for h in range(heads):
        part = slice(h * d, (h + 1) * d)
        for i in range(len(x)):
            e = np.exp([q[i, part] @ k[j, part] / d ** 0.5 for j in range(i + 1)])
            out[i, part] = sum(e[j] / e.sum() * v[j, part] for j in range(i + 1))
    return out @ Wo
one_head, two_heads, eight_heads = [slowly(x, *W, n) for n in (1, 2, 8)]
test("multi_head(x, *W, 1)", one_head)
test("multi_head(x, *W, 2)", two_heads)
test("multi_head(x, *W, 8)", eight_heads)
```
---
```py answer
import numpy as np

def multi_head(x, Wq, Wk, Wv, Wo, heads):
    T, C = x.shape
    d = C // heads

    def split(a):                                     # (heads, T, d)
        return a.reshape(T, heads, d).transpose(1, 0, 2)

    q, k, v = split(x @ Wq), split(x @ Wk), split(x @ Wv)
    s = q @ k.transpose(0, 2, 1) / np.sqrt(d)         # (heads, T, T)
    s = np.where(np.tril(np.ones((T, T))) == 1, s, -np.inf)
    w = np.exp(s - s.max(axis=-1, keepdims=True))
    w /= w.sum(axis=-1, keepdims=True)
    out = (w @ v).transpose(1, 0, 2).reshape(T, C)    # side by side again
    return out @ Wo
```

This is probably the task that is asked most often. The typical mistake is to write `reshape(heads, T, d)` in one step. This gives the right shape and mixes up the words. You have to cut the last axis first and then change the order of the axes. In PyTorch, `view` can fail after `transpose`, because the numbers are no longer next to each other in memory, and `reshape` makes a copy in this case. You find the PyTorch version in [[transformer]].
:::

::: task few-keys | Fewer keys than questions | medium
Many new models save memory by letting several heads share the same keys and values. There are `heads` heads for the questions but only `groups` heads for the keys and values, so `Wk` and `Wv` have the shape (size, groups times the size of a head). With 4 heads and 2 groups, the first two heads use the first group. Everything else is as in the task before, with a mask and with `Wo` at the end.

```py start
import numpy as np

def grouped(x, Wq, Wk, Wv, Wo, heads, groups):
    pass
```
```py test
import numpy as np
rng = np.random.default_rng(1)
x = rng.normal(size=(4, 8))
Wq, Wk, Wv, Wo = [rng.normal(size=s) for s in [(8, 8), (8, 4), (8, 4), (8, 8)]]
def slowly(x, Wq, Wk, Wv, Wo, heads, groups):
    d = x.shape[1] // heads
    q, k, v, out = x @ Wq, x @ Wk, x @ Wv, np.zeros_like(x)
    for h in range(heads):
        g = h // (heads // groups)
        a, b = slice(h * d, (h + 1) * d), slice(g * d, (g + 1) * d)
        for i in range(len(x)):
            e = np.exp([q[i, a] @ k[j, b] / d ** 0.5 for j in range(i + 1)])
            out[i, a] = sum(e[j] / e.sum() * v[j, b] for j in range(i + 1))
    return out @ Wo
two_groups = slowly(x, Wq, Wk, Wv, Wo, 4, 2)
one_group = slowly(x, Wq, Wk[:, :2], Wv[:, :2], Wo, 4, 1)
test("grouped(x, Wq, Wk, Wv, Wo, 4, 2)", two_groups)
test("grouped(x, Wq, Wk[:, :2], Wv[:, :2], Wo, 4, 1)", one_group)
```
---
```py answer
import numpy as np

def grouped(x, Wq, Wk, Wv, Wo, heads, groups):
    T, C = x.shape
    d = C // heads

    def split(a, n):                                  # (n, T, d)
        return a.reshape(T, n, d).transpose(1, 0, 2)

    q = split(x @ Wq, heads)
    k = np.repeat(split(x @ Wk, groups), heads // groups, axis=0)
    v = np.repeat(split(x @ Wv, groups), heads // groups, axis=0)
    s = q @ k.transpose(0, 2, 1) / np.sqrt(d)
    s = np.where(np.tril(np.ones((T, T))) == 1, s, -np.inf)
    w = np.exp(s - s.max(axis=-1, keepdims=True))
    w /= w.sum(axis=-1, keepdims=True)
    return (w @ v).transpose(1, 0, 2).reshape(T, C) @ Wo
```

Use `repeat` and not `tile`, because the heads that share a group have to stand next to each other. The saving is in the KV cache, which has to store only the few groups. That is why you repeat the keys after you have taken them out of the cache. See [[modern-llms]].
:::

::: task rope | Turning the pairs | medium
Rotary positions turn every pair of numbers by an angle that depends on the place of the word. `x` has the shape (words, size), and the pairs are the columns 0 and 1, 2 and 3, and so on. In the word at place $p$, the pair number $i$ is turned by the angle $p / \text{base}^{2i / \text{size}}$. Both counts begin with 0. A pair $(a, b)$ that is turned by $t$ becomes $(a \cos t - b \sin t,\; a \sin t + b \cos t)$.

```py start
import numpy as np

def rotate(x, base=10000):
    pass
```
```py test
import numpy as np
x = np.array([[1.0, 0, 1, 0], [1, 0, 1, 0], [0, 1, 0, 1]])
test("rotate(x)", [[1, 0, 1, 0], [0.5403, 0.8415, 0.99995, 0.0100], [-0.9093, -0.4161, -0.0200, 0.9998]])
y = np.random.default_rng(0).normal(size=(6, 8))
test("(rotate(y) ** 2).sum(axis=1)", (y ** 2).sum(axis=1))
same = np.tile(y[0], (6, 1))
check("abs(rotate(same)[1] @ rotate(same)[3] - rotate(same)[2] @ rotate(same)[4]) < 1e-6", "The product of two words should depend only on the distance between them.")
```
---
```py answer
import numpy as np

def rotate(x, base=10000):
    T, C = x.shape
    speed = base ** (-np.arange(0, C, 2) / C)         # (C / 2,)
    t = np.arange(T)[:, None] * speed                 # (T, C / 2)
    a, b = x[:, 0::2], x[:, 1::2]
    out = np.empty_like(x)
    out[:, 0::2] = a * np.cos(t) - b * np.sin(t)
    out[:, 1::2] = a * np.sin(t) + b * np.cos(t)
    return out
```

Only the questions and the keys are turned, and not the values. If two arrows are turned by p and by q, their dot product depends only on the difference of the angles, and so attention sees how far apart two words are. The last test checks exactly this. See [[embeddings-and-position]].
:::

::: task cache | Writing with a KV cache | hard
The function `full` calculates attention with one head for a whole text. Write a class whose method `step` gets one word at a time and gives back the row that `full` would give for this word. The key and the value of each word may be calculated only once.

```py start
import numpy as np

def full(x, Wq, Wk, Wv):
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    s = q @ k.T / np.sqrt(k.shape[1])
    s = np.where(np.tril(np.ones(s.shape)) == 1, s, -np.inf)
    w = np.exp(s - s.max(axis=1, keepdims=True))
    return w / w.sum(axis=1, keepdims=True) @ v

class Cached:
    def __init__(self, Wq, Wk, Wv):
        self.Wq, self.Wk, self.Wv = Wq, Wk, Wv

    def step(self, row):              # row has the shape (size,)
        pass
```
```py test
import numpy as np
rng = np.random.default_rng(0)
x = rng.normal(size=(6, 4))
class Counting(np.ndarray):
    used = 0
    def __rmatmul__(self, other):
        Counting.used += len(np.atleast_2d(other))
        return np.asarray(other) @ np.asarray(self)
Wq, Wk, Wv = [rng.normal(size=(4, 3)) for _ in range(3)]
right = full(x, Wq, Wk, Wv)
def write():
    c = Cached(Wq, Wk, Wv)
    return np.array([c.step(row) for row in x])
test("write()", right)
def keys_calculated():
    Counting.used = 0
    c = Cached(Wq, Wk.view(Counting), Wv)
    for row in x:
        c.step(row)
    return Counting.used
check("keys_calculated() <= len(x)", "Some of the keys are calculated more than once.")
```
---
```py answer
import numpy as np

def full(x, Wq, Wk, Wv):
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    s = q @ k.T / np.sqrt(k.shape[1])
    s = np.where(np.tril(np.ones(s.shape)) == 1, s, -np.inf)
    w = np.exp(s - s.max(axis=1, keepdims=True))
    return w / w.sum(axis=1, keepdims=True) @ v

class Cached:
    def __init__(self, Wq, Wk, Wv):
        self.Wq, self.Wk, self.Wv = Wq, Wk, Wv
        self.k, self.v = [], []

    def step(self, row):
        self.k.append(row @ self.Wk)
        self.v.append(row @ self.Wv)
        k, v = np.array(self.k), np.array(self.v)     # (words so far, d)
        s = k @ (row @ self.Wq) / np.sqrt(k.shape[1])
        w = np.exp(s - s.max())
        return w / w.sum() @ v
```

We don't need a mask any more, because the later words aren't there yet. Say what the cache costs, which is one key and one value for each word, each layer and each head. And say why it is allowed at all. A new word at the end never changes the keys and values of the earlier ones. See [[generating-text]].
:::

::: task choose | Temperature, top-k and top-p | medium
Give back the probabilities from which the next token is drawn. First divide the `scores` by the `temperature` and turn them into probabilities. If `k` is given, keep only the `k` most likely tokens and bring the rest back to the sum 1. After that, if `p` is given, keep the smallest number of the most likely tokens that have at least `p` together, and bring them back to the sum 1.

```py start
import numpy as np

def chances(scores, temperature=1.0, k=None, p=None):
    pass
```
```py test
import numpy as np
s = np.array([1.0, 3.0, 0.0, 2.0])
test("chances(s)", [0.0871, 0.6439, 0.0321, 0.2369])
test("chances(s, temperature=0.5)", [0.0158, 0.8650, 0.0021, 0.1171])
test("chances(s, k=2)", [0, 0.7311, 0, 0.2689])
test("chances(s, p=0.8)", [0, 0.7311, 0, 0.2689])
test("chances(s, p=0.5)", [0, 1, 0, 0])
test("chances(s, k=3, p=0.9)", [0, 0.7311, 0, 0.2689])
```
---
```py answer
import numpy as np

def chances(scores, temperature=1.0, k=None, p=None):
    s = scores / temperature
    prob = np.exp(s - s.max())
    prob /= prob.sum()
    order = np.argsort(-prob)
    if k is not None:
        prob[order[k:]] = 0
        prob /= prob.sum()
    if p is not None:
        before = np.cumsum(prob[order]) - prob[order]
        prob[order[before >= p]] = 0
        prob /= prob.sum()
    return prob
```

For top-p, look at what has been collected before each token. As long as this is less than `p`, the token is still needed. In this way the first token always stays, even if it alone has more than `p`. After this step you draw with `rng.choice(len(prob), p=prob)`. See [[generating-text]].
:::

::: task beam | Beam search | medium
`model(tokens)` gives back a dictionary with the probability of every possible next token, for a list of the tokens so far. In each step, keep the `width` most likely beginnings. A text is finished when its last token is `"."`. Finished texts stay in the race with the probability that they have. Stop when all the texts that you keep are finished, or after `longest` steps. Give back the best text as a list, and its probability.

```py start
import math

def beam(model, width, longest):
    return [], 0
```
```py test
table = {(): {"It": 0.5, "The": 0.4, "A": 0.1}, ("It",): {"rains": 0.3, "snows": 0.25, "helps": 0.25, "works": 0.2}, ("The",): {"end": 0.9, "sun": 0.1}}
def model(tokens):
    return table.get(tuple(tokens), {".": 1.0})
def short(tokens):
    return {(): {"Yes": 0.6, "No": 0.4}, ("Yes",): {".": 0.55, "please": 0.45}}.get(tuple(tokens), {".": 1.0})
def for_ever(tokens):
    return {"a": 0.5, "b": 0.5 - 1e-6}
test("beam(model, 1, 10)", (["It", "rains", "."], 0.15))
test("beam(model, 2, 10)", (["The", "end", "."], 0.36))
test("beam(short, 2, 10)", (["No", "."], 0.4))
test("beam(for_ever, 3, 4)", (["a"] * 4, 0.0625))
```
---
```py answer
import math

def beam(model, width, longest):
    kept = [([], 0.0)]
    for _ in range(longest):
        new = []
        for tokens, score in kept:
            if tokens and tokens[-1] == ".":
                new.append((tokens, score))
                continue
            for t, p in model(tokens).items():
                new.append((tokens + [t], score + math.log(p)))
        kept = sorted(new, key=lambda b: -b[1])[:width]
        if all(tokens[-1] == "." for tokens, _ in kept):
            break
    tokens, score = kept[0]
    return tokens, math.exp(score)
```

The logarithms are added because the product of hundreds of probabilities would become zero. Mention that a longer text always has a smaller probability, and so real programs divide the score by the length or by a power of it. Otherwise the search prefers short answers.
:::

::: task perplexity | Perplexity | easy
`probs` holds the probability that a model gave to each token that really came. Calculate the perplexity, which is $e$ to the power of the average of $-\log p$. It has to work for a text with many thousands of tokens as well.

```py start
import math

def perplexity(probs):
    return 0
```
```py test
test("perplexity([0.25, 0.25, 0.25])", 4)
test("perplexity([0.5, 0.125])", 4)
test("perplexity([1.0, 1.0])", 1)
long = [0.01] * 10000
test("perplexity(long)", 100)
```
---
```py answer
import math

def perplexity(probs):
    return math.exp(-sum(math.log(p) for p in probs) / len(probs))
```

If you multiply all the probabilities first, the last test fails, because the product is far too small for the computer. The number has a nice meaning. A perplexity of 4 means that the model was as unsure as if it had to choose between four equally likely tokens each time. See [[evals]].
:::

::: task lora | A LoRA layer | medium
Write a layer with a large matrix `W` that never changes and a small addition that can be trained. `A` has the shape (inputs, r) and begins with small random numbers from `rng`. `B` has the shape (r, outputs) and begins with zeros. The result is `x @ W` plus `x @ A @ B` times `alpha / r`. The method `merged` gives back a single matrix that does the same as the whole layer.

```py start
import numpy as np

class LoRA:
    def __init__(self, W, r, alpha, rng):
        self.W = W

    def __call__(self, x):
        return x @ self.W

    def merged(self):
        return self.W
```
```py test
import numpy as np
rng = np.random.default_rng(0)
W, x = rng.normal(size=(6, 4)), rng.normal(size=(3, 6))
layer = LoRA(W, 2, 8, rng)
test("(layer.A.shape, layer.B.shape)", ((6, 2), (2, 4)))
test("layer(x)", x @ W)
check("(layer.A != 0).any()", "If A and B are both zero, neither of them ever gets a gradient.")
layer.B = np.ones((2, 4))
test("layer(x)", x @ W + x @ layer.A @ np.ones((2, 4)) * 4)
test("x @ layer.merged()", x @ W + x @ layer.A @ np.ones((2, 4)) * 4)
```
---
```py answer
import numpy as np

class LoRA:
    def __init__(self, W, r, alpha, rng):
        self.W = W
        self.A = rng.normal(size=(W.shape[0], r)) * 0.01
        self.B = np.zeros((r, W.shape[1]))
        self.scale = alpha / r

    def __call__(self, x):
        return x @ self.W + x @ self.A @ self.B * self.scale

    def merged(self):
        return self.W + self.A @ self.B * self.scale
```

Because `B` is zero, the layer begins by doing exactly what the old model did. Calculate `x @ A` first and never `A @ B` during the training, since that would build a matrix as large as `W`. Have the numbers ready. For a matrix of 4096 by 4096 with r = 8, you train 65,536 weights in place of 16.8 million. See [[fine-tuning]].
:::

::: task dpo | The DPO loss | medium
For each question there is a good answer and a bad one. `good` and `bad` hold the logarithm of the probability that the model gives to these answers, and `old_good` and `old_bad` hold the same for the model before the training. Let $d$ be the difference between good and bad now, minus the same difference in the old model. The loss is the average of $-\log \sigma(\text{beta} \cdot d)$. It must not overflow for large differences.

```py start
import numpy as np

def dpo_loss(good, bad, old_good, old_bad, beta=0.1):
    pass
```
```py test
import numpy as np
a, b, c, d = np.array([-10.0, -12.0]), np.array([-11.0, -10.0]), np.array([-11.0, -12.0]), np.array([-11.0, -12.0])
test("dpo_loss(a, b, c, d, beta=1.0)", 1.2201)
test("dpo_loss(a, b, a, b)", 0.6931)
big, zero = np.array([20000.0]), np.zeros(1)
test("dpo_loss(zero, big, zero, zero, beta=0.1)", 2000)
test("dpo_loss(big, zero, zero, zero, beta=0.1)", 0)
```
---
```py answer
import numpy as np

def dpo_loss(good, bad, old_good, old_bad, beta=0.1):
    d = beta * ((good - bad) - (old_good - old_bad))
    return np.logaddexp(0, -d).mean()
```

$-\log \sigma(d)$ is the same as $\log(1 + e^{-d})$, and `np.logaddexp(0, -d)` calculates this without overflow. In PyTorch you would use `F.logsigmoid`. Explain the idea in words as well. The model should prefer the good answer more clearly than the old model did, and beta says how close it has to stay to the old one. See [[preferences]].
:::

::: task experts | A mixture of experts | medium
`x` has the shape (words, size), `gate` has (size, number of experts), and `experts` is a list of functions that take a table of words and give back a table of the same shape. The scores are `x @ gate`. For every word, take the `k` experts with the highest scores, and turn only these k scores into weights with softmax. The result for the word is the weighted sum of what its experts say. Each expert should be called at most once, and only with the words that have chosen it.

```py start
import numpy as np

def mixture(x, gate, experts, k):
    pass
```
```py test
import numpy as np
seen = []
def expert(factor):
    def work(rows):
        seen.append((factor, len(rows)))
        return rows * factor
    return work
three = [expert(1), expert(10), expert(100)]
x = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
gate = np.array([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0]])
test("mixture(x, gate, three, 1)", [[1, 0], [0, 10], [1, 0]])
check("sorted(seen) == [(1, 2), (10, 1)]", "An expert was called with the wrong words, or without any.")
test("mixture(x, gate, three, 2)", [[3.4205, 0], [0, 20.7283], [3.4205, 0]])
```
---
```py answer
import numpy as np

def mixture(x, gate, experts, k):
    scores = x @ gate                                      # (words, experts)
    chosen = np.argsort(-scores, axis=1)[:, :k]            # (words, k)
    s = np.take_along_axis(scores, chosen, axis=1)
    w = np.exp(s - s.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    out = np.zeros_like(x)
    for e, expert in enumerate(experts):
        rows, place = np.where(chosen == e)
        if len(rows):
            out[rows] += w[rows, place][:, None] * expert(x[rows])
    return out
```

The model has many weights, but each word uses only a few of them. If you are asked what can go wrong, say that a few experts may get nearly all the words. Then the others learn nothing, and one GPU has to wait for another. So the training adds a small penalty that keeps the load even. See [[modern-llms]].
:::

::: task accept | Speculative decoding | hard
A small model has proposed some `tokens`. `small[i]` holds the probabilities that the small model had at place `i`, and `large[i]` holds those of the large one. `large` has one more row, for the place after the last proposal. `u` has a random number between 0 and 1 for each proposal. Go through the proposals from left to right. Accept token `t` at place `i` if `u[i]` is smaller than `large[i][t] / small[i][t]`, and stop at the first one that you refuse. Give back how many were accepted, and the probabilities from which the next token has to be drawn. After a refusal, these are the parts by which `large` is above `small`, brought to the sum 1. If everything was accepted, they are the last row of `large`.

```py start
import numpy as np

def accept(tokens, small, large, u):
    return 0, None
```
```py test
import numpy as np
small = np.array([[0.5, 0.3, 0.2], [0.2, 0.7, 0.1]])
large = np.array([[0.6, 0.2, 0.2], [0.5, 0.35, 0.15], [0.1, 0.1, 0.8]])
test("accept([0, 1], small, large, [0.99, 0.4])", (2, [0.1, 0.1, 0.8]))
test("accept([0, 1], small, large, [0.99, 0.6])", (1, [0.8571, 0, 0.1429]))
test("accept([1, 1], small, large, [0.7, 0.1])", (0, [1, 0, 0]))
rng = np.random.default_rng(0)
def first_tokens(n=20000):
    count = np.zeros(3)
    for _ in range(n):
        t = rng.choice(3, p=small[0])
        yes, rest = accept([t], small, large, rng.random(1))
        count[t if yes else rng.choice(3, p=rest)] += 1
    return count / n
check("abs(first_tokens() - large[0]).max() < 0.02", "Over many tries, the tokens don't come as often as the large model wants.")
```
---
```py answer
import numpy as np

def accept(tokens, small, large, u):
    for i, t in enumerate(tokens):
        if u[i] >= large[i][t] / small[i][t]:
            rest = np.maximum(large[i] - small[i], 0)
            return i, rest / rest.sum()
    return len(tokens), large[len(tokens)]
```

The last test shows why people trust this method. In the end every token appears as often as if the large model had written alone, and only the time is different. After a refusal you must not draw from `large` itself, because the tokens that the small model likes have already had their chance. See [[speculative-decoding]].
:::

::: task quantise | Weights in eight bits | easy
Store the numbers of `x` as whole numbers between -127 and 127. Use one scale for the whole array, so that the number with the largest absolute value becomes 127 or -127, and round the others to the nearest whole number. Give back the whole numbers with the type `int8`, and the scale by which you have to multiply them to get the old numbers back. If all the numbers are 0, the scale should be 1.

```py start
import numpy as np

def quantise(x):
    return None, None
```
```py test
import numpy as np
x = np.array([0.5, -1.27, 0.004, 0.016])
test("quantise(x)", ([50, -127, 0, 2], 0.01))
check("quantise(x)[0].dtype == np.int8", "The whole numbers should have the type int8.")
test("quantise(np.zeros(2))", ([0, 0], 1))
many = np.random.default_rng(0).normal(size=1000)
check("abs(quantise(many)[0] * quantise(many)[1] - many).max() <= quantise(many)[1] / 2 + 1e-9", "Some numbers are further away than half a step.")
```
---
```py answer
import numpy as np

def quantise(x):
    largest = abs(x).max()
    scale = largest / 127 if largest > 0 else 1.0
    return np.round(x / scale).astype(np.int8), scale
```

A single very large number makes the steps wide for all the others. So real methods use a scale for each row or for each small group of weights, and this is usually the next question. See [[quantisation]].
:::

::: task pad | Texts of different lengths in one table | easy
`texts` is a list of lists with token numbers. Give back a table in which each text is a row, filled up at the end with `fill` to the length of the longest one, and a second table that is True where a real token stands.

```py start
import numpy as np

def pad(texts, fill=0):
    return None, None
```
```py test
import numpy as np
test("pad([[5, 6], [7], [8, 9, 1]])[0]", [[5, 6, 0], [7, 0, 0], [8, 9, 1]])
test("pad([[5, 6], [7], [8, 9, 1]])[1]", [[True, True, False], [True, False, False], [True, True, True]])
test("pad([[0], [4, 4]], fill=-1)", ([[0, -1], [4, 4]], [[True, False], [True, True]]))
```
---
```py answer
import numpy as np

def pad(texts, fill=0):
    size = max(len(t) for t in texts)
    table = np.full((len(texts), size), fill)
    real = np.zeros((len(texts), size), dtype=bool)
    for i, t in enumerate(texts):
        table[i, :len(t)] = t
        real[i, :len(t)] = True
    return table, real
```

Don't find the real tokens with `table != fill`, because the filling may have the same number as a real token. Say what the second table is for. The attention must not look at the filling, and the loss must not count it. When a model writes, one fills up on the left, so that the last column holds the newest token of each text.
:::

::: task blocks | Training examples from a long text | easy
`tokens` is one long list. Cut it into blocks of `size` tokens, one directly after the other. The target of every token is the token that follows it in the text. Throw away the end if it isn't enough for a whole block. Give back a table with the inputs and a table with the targets.

```py start
import numpy as np

def blocks(tokens, size):
    return None, None
```
```py test
import numpy as np
test("blocks(list(range(10)), 3)", ([[0, 1, 2], [3, 4, 5], [6, 7, 8]], [[1, 2, 3], [4, 5, 6], [7, 8, 9]]))
test("blocks(list(range(9)), 3)", ([[0, 1, 2], [3, 4, 5]], [[1, 2, 3], [4, 5, 6]]))
test("blocks([4, 8, 15, 16], 1)", ([[4], [8], [15]], [[8], [15], [16]]))
```
---
```py answer
import numpy as np

def blocks(tokens, size):
    t = np.array(tokens)
    n = (len(t) - 1) // size
    return t[:n * size].reshape(n, size), t[1:n * size + 1].reshape(n, size)
```

The -1 is what people forget, because the last input needs a target too. With `size` tokens in a block, the model gets `size` lessons at once, since every position predicts its own next token. See [[build-a-gpt]].
:::

::: task weights | How many weights does a GPT have? | easy
Count the weights of a GPT in the style of GPT-2. It has a table for the tokens (`vocab` by `size`) and one for the positions (`context` by `size`). Each of the `layers` blocks has four matrices for the attention (`size` by `size`), two matrices for the MLP (from `size` to 4 times `size` and back), and two layer norms. After the last block there is one more layer norm. Every matrix in the blocks has a bias, and every layer norm has a gain and a shift. The output uses the table of the tokens once more, so it needs nothing new.

```py start
def count_weights(vocab, context, size, layers):
    return 0
```
```py test
test("count_weights(50257, 1024, 768, 12)", 124439808)
test("count_weights(10, 8, 2, 1)", 114)
```
---
```py answer
def count_weights(vocab, context, size, layers):
    attention = 4 * (size * size + size)
    mlp = (size * 4 * size + 4 * size) + (4 * size * size + size)
    norm = 2 * size
    block = attention + mlp + 2 * norm
    return vocab * size + context * size + layers * block + norm
```

The first test is the smallest GPT-2, with 124 million weights. In an interview you do this in your head. A block has about $12 \cdot \text{size}^2$ weights, four parts for the attention and eight for the MLP. With 12 blocks and a size of 768 this gives 85 million, and the table of the tokens adds 39 million. See [[transformer]].
:::

::: task cache-size | How much memory does the cache need? | easy
Calculate the number of bytes of the KV cache for `texts` conversations at the same time with `tokens` tokens each. The model has `layers` layers, `heads` heads for the keys and values, and each head has the size `head_size`. Every number takes `bytes_each` bytes.

```py start
def cache_bytes(layers, heads, head_size, tokens, texts=1, bytes_each=2):
    return 0
```
```py test
test("cache_bytes(32, 8, 128, 1)", 131072)
test("cache_bytes(32, 8, 128, 8000, texts=16)", 16777216000)
test("cache_bytes(80, 8, 128, 1, bytes_each=1)", 163840)
```
---
```py answer
def cache_bytes(layers, heads, head_size, tokens, texts=1, bytes_each=2):
    return 2 * layers * heads * head_size * tokens * texts * bytes_each
```

The 2 at the beginning stands for the key and the value. The numbers of the first test are those of a common model with 8 billion weights, which needs 128 kilobytes for every token. So 16 conversations with 8,000 tokens each need nearly 17 GB, about as much as the model itself. This calculation is asked very often, because it shows whether you know what limits a server. See [[batching-and-paging]].
:::

## Around the model

::: task chunks | Cut a text into pieces | easy
`words` is a list of words. Cut it into pieces of `size` words, in such a way that each piece begins with the last `overlap` words of the piece before it. The last piece may be shorter. Stop as soon as a piece has reached the end of the text. If there are no words, give back an empty list.

```py start
def chunks(words, size, overlap):
    return []
```
```py test
test("chunks(list('abcdefg'), 3, 1)", [["a", "b", "c"], ["c", "d", "e"], ["e", "f", "g"]])
test("chunks(list('abcde'), 4, 2)", [["a", "b", "c", "d"], ["c", "d", "e"]])
test("chunks(list('ab'), 5, 1)", [["a", "b"]])
test("chunks([], 5, 1)", [])
```
---
```py answer
def chunks(words, size, overlap):
    pieces, start = [], 0
    while start < len(words):
        pieces.append(words[start:start + size])
        if start + size >= len(words):
            break
        start += size - overlap
    return pieces
```

Without the `break` you often get a last piece that contains nothing new. Mention that `overlap` has to be smaller than `size`, or the loop never ends. In practice you would rather cut at headings and paragraphs, and why this is better is explained in [[rag]].
:::

::: task search | Search by meaning | easy
`docs` is a table with one vector for each document. Give back the numbers of the `k` documents whose cosine similarity to `query` is the highest, with the best one first. The vectors have different lengths.

```py start
import numpy as np

def search(query, docs, k):
    return []
```
```py test
import numpy as np
docs = np.array([[10.0, 0.0], [1.0, 1.0], [1.0, 3.0], [-1.0, -1.0]])
query = np.array([2.0, 2.0])
test("search(query, docs, 2)", [1, 2])
test("search(query, docs, 4)", [1, 2, 0, 3])
```
---
```py answer
import numpy as np

def search(query, docs, k):
    lengths = np.linalg.norm(docs, axis=1) * np.linalg.norm(query)
    similar = docs @ query / lengths
    return np.argsort(-similar)[:k]
```

If all the vectors have been brought to the length 1 beforehand, the dot product is enough, and this is what people do in practice. The follow-up question is what you do with 100 million documents. Then you need an approximate search, as in [[rag]].
:::

::: task bm25 | Search by words | medium
BM25 is the best-known formula for searching by words. `docs` is a list of documents, and `query` and every document are lists of words. For each word of the query, a document gets these points.

$$
\text{idf} \cdot \frac{f \cdot (k_1 + 1)}{f + k_1 \cdot (1 - b + b \cdot L / A)}
$$

The first factor is larger for rare words.

$$
\text{idf} = \log\left(1 + \frac{N - n + 0.5}{n + 0.5}\right)
$$

Here $f$ says how often the word appears in the document, $L$ is the number of words in the document, $A$ is the average number of words, $N$ is the number of documents, and $n$ says how many of them contain the word. Give back the points of every document.

```py start
import math

def bm25(query, docs, k1=1.5, b=0.75):
    return [0 for d in docs]
```
```py test
docs = [["the", "cat", "sat"], ["the", "dog"], ["the", "cat", "and", "the", "dog", "ran", "off"]]
test("bm25(['cat'], docs)", [0.5296, 0, 0.3514])
test("bm25(['the', 'dog'], docs)", [0.1505, 0.7788, 0.5051])
test("bm25(['bird'], docs)", [0, 0, 0])
```
---
```py answer
import math

def bm25(query, docs, k1=1.5, b=0.75):
    N, A = len(docs), sum(len(d) for d in docs) / len(docs)
    points = [0.0] * N
    for word in query:
        n = sum(word in d for d in docs)
        idf = math.log(1 + (N - n + 0.5) / (n + 0.5))
        for i, d in enumerate(docs):
            f = d.count(word)
            points[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / A))
    return points
```

Nobody expects you to know the formula by heart, but you should be able to say what each part does. Rare words count more. A word that appears ten times doesn't count ten times as much. And a long document gets fewer points, because it contains more words by chance.
:::

::: task fuse | Join two lists of results | easy
You have searched in several ways, for example by words and by meaning, and each way has given you a list of names with the best one first. Every name gets $1 / (k + \text{place})$ points from each list in which it appears, where the first place is 1. Give back all the names, with the most points first. If two names have the same points, put them in alphabetical order.

```py start
def fuse(lists, k=60):
    return []
```
```py test
test("fuse([['a', 'b', 'c'], ['c', 'a', 'd']])", ["a", "c", "b", "d"])
test("fuse([['y'], ['x']])", ["x", "y"])
test("fuse([['a', 'b', 'c', 'd'], ['d', 'b'], ['d']], k=1)", ["d", "b", "a", "c"])
```
---
```py answer
def fuse(lists, k=60):
    points = {}
    for names in lists:
        for place, name in enumerate(names, start=1):
            points[name] = points.get(name, 0) + 1 / (k + place)
    return sorted(points, key=lambda name: (-points[name], name))
```

This is called reciprocal rank fusion. You can't add the scores of the two searches directly, because one of them may run from 0 to 1 and the other from 0 to 30. The places can always be compared. See [[rag]].
:::

::: task found | Did the search find it? | easy
For each question, `results` has a list with the names of the documents that were found, with the best one first, and `right` has the set of the documents that should be found. Give back two numbers. The first one is the recall for the first `k` places, which is the share of the right documents that are among them, averaged over the questions. The second one is the average of 1 divided by the place of the first right document. If there is no right document in the whole list, it counts as 0.

```py start
def judge(results, right, k):
    return 0, 0
```
```py test
results = [["a", "b", "c"], ["d", "e", "f"]]
right = [{"b"}, {"f", "x"}]
test("judge(results, right, 2)", (0.5, 0.4167))
test("judge(results, right, 3)", (0.75, 0.4167))
test("judge([['a']], [{'z'}], 1)", (0, 0))
```
---
```py answer
def judge(results, right, k):
    recall = first = 0
    for found, wanted in zip(results, right):
        recall += len(wanted & set(found[:k])) / len(wanted)
        for place, name in enumerate(found, start=1):
            if name in wanted:
                first += 1 / place
                break
    return recall / len(results), first / len(results)
```

The second number is called MRR, for mean reciprocal rank. If a system answers wrongly, look at these numbers first. When the right passage was never found, no better prompt will help. See [[evals]].
:::

::: task history | Make the conversation fit | easy
`messages` is a list of dictionaries, each with a `role` and a `text`. The first one holds the instructions of the system and has to stay. Then keep as many of the newest messages as fit, so that everything together has at most `limit` tokens. Stop at the first message that doesn't fit, or there would be a hole in the conversation. `count(text)` tells you the number of tokens. The order must stay as it was.

```py start
def fit(messages, limit, count):
    return messages
```
```py test
def count(text):
    return len(text.split())
a, b, c, d = [{"role": r, "text": t} for r, t in [("system", "be kind"), ("user", "hello there my friend"), ("assistant", "hi"), ("user", "what is new")]]
test("fit([a, b, c, d], 10, count)", [a, b, c, d])
test("fit([a, b, c, d], 6, count)", [a, c, d])
test("fit([a, b, c, d], 5, count)", [a, d])
test("fit([a, c, b, d], 6, count)", [a, d])
test("fit([a, b, c, d], 1, count)", [a])
```
---
```py answer
def fit(messages, limit, count):
    left = limit - count(messages[0]["text"])
    kept = []
    for m in reversed(messages[1:]):
        left -= count(m["text"])
        if left < 0:
            break
        kept.append(m)
    return [messages[0]] + kept[::-1]
```

This is the simplest way. The next step is to let the model write a short summary of what is thrown away, and to keep the important facts in a memory outside of the conversation, as in [[agents]]. Say also that you leave some room for the answer.
:::

::: task retry | Try again, but wait longer | medium
Call the function `f` and give back its result. If it stops with a `TimeoutError`, wait and try again, but don't call it more than `tries` times in total. Wait `first` seconds before the second try, and twice as long before every further one. If the last try fails too, let the error through. Any other error should come through at once. For waiting, call the function `sleep` that you are given.

```py start
def retry(f, tries, first, sleep):
    return f()
```
```py test
def make(errors):
    todo = list(errors)
    def f():
        if todo:
            raise todo.pop(0)
        return "done"
    return f
def run(errors, tries):
    waited = []
    try:
        out = retry(make(errors), tries, 1, waited.append)
    except Exception as error:
        out = type(error).__name__
    return out, waited
test("run([], 3)", ("done", []))
test("run([TimeoutError()] * 2, 3)", ("done", [1, 2]))
test("run([TimeoutError()] * 5, 4)", ("TimeoutError", [1, 2, 4]))
test("run([TimeoutError(), ValueError()], 5)", ("ValueError", [1]))
```
---
```py answer
def retry(f, tries, first, sleep):
    for n in range(tries):
        try:
            return f()
        except TimeoutError:
            if n == tries - 1:
                raise
            sleep(first * 2 ** n)
```

A service that is overloaded gets some air in this way. Add that you would make each pause a little random. If a thousand programs fail in the same moment and all of them come back after exactly one second, the service breaks down again. And only repeat what can be done twice without harm. Sending a payment twice is not such a thing.
:::

::: task limiter | Not too many requests | medium
Every customer has a bucket for at most `size` coins, and it is full at the beginning. `rate` new coins fall into it every second, but never more than it can hold. A request takes one coin. Write `allow(now)`, which is called for every request with the time in seconds. It gives back True and takes a coin if there is at least one, and otherwise it gives back False.

```py start
class Limiter:
    def __init__(self, rate, size):
        self.rate, self.size = rate, size

    def allow(self, now):
        return True
```
```py test
one, two = Limiter(1, 2), Limiter(0.5, 1)
test("[one.allow(t) for t in (0, 0, 0, 0.5, 1, 1.2)]", [True, True, False, False, True, False])
test("[one.allow(t) for t in (100, 100, 100)]", [True, True, False])
test("[two.allow(t) for t in (0, 1, 2, 3, 3.9, 4)]", [True, False, True, False, False, True])
```
---
```py answer
class Limiter:
    def __init__(self, rate, size):
        self.rate, self.size = rate, size
        self.coins, self.last = size, 0

    def allow(self, now):
        self.coins += (now - self.last) * self.rate
        self.coins = min(self.coins, self.size)
        self.last = now
        if self.coins < 1:
            return False
        self.coins -= 1
        return True
```

Nothing has to run in the background, because you work out the new coins only when somebody comes. This is called a token bucket. With several servers, the coins have to be kept in one place that all of them see, for example in Redis, as in [[databases-and-queues]].
:::

::: task answers | Remember the answers | medium
Calling a large model costs money, and people often ask the same thing in other words. Write a cache in which questions are found by their meaning. `put(vector, answer)` stores an answer. `get(vector)` gives back the answer whose vector has the highest cosine similarity to the new one, if this similarity is at least `limit`, and otherwise None. The cache holds at most `size` answers. When it is full, the answer that hasn't been used for the longest time has to leave, and both `put` and a successful `get` count as use.

```py start
import numpy as np

class Answers:
    def __init__(self, limit, size):
        self.limit, self.size = limit, size

    def put(self, vector, answer):
        pass

    def get(self, vector):
        return None
```
```py test
import numpy as np
def play(steps, limit=0.9, size=2):
    cache, out = Answers(limit, size), []
    for name, vector, *answer in steps:
        vector = np.array(vector, dtype=float)
        if name == "put":
            cache.put(vector, answer[0])
        else:
            out.append(cache.get(vector))
    return out
test("play([('get', [1, 0])])", [None])
test("play([('put', [1, 0], 'A'), ('put', [0, 1], 'B'), ('get', [5, 1]), ('get', [1, 1])])", ["A", None])
test("play([('put', [1, 0], 'A'), ('put', [1, 0.3], 'B'), ('get', [1, 0.2])])", ["B"])
test("play([('put', [1, 0], 'A'), ('put', [0, 1], 'B'), ('get', [1, 0]), ('put', [-1, 0], 'C'), ('get', [0, 1]), ('get', [1, 0]), ('get', [-1, 0])])", ["A", None, "A", "C"])
```
---
```py answer
import numpy as np

class Answers:
    def __init__(self, limit, size):
        self.limit, self.size = limit, size
        self.items = []                    # the last one was used most recently

    def put(self, vector, answer):
        self.items.append((vector / np.linalg.norm(vector), answer))
        self.items = self.items[-self.size:]

    def get(self, vector):
        if not self.items:
            return None
        v = vector / np.linalg.norm(vector)
        similar = [v @ u for u, _ in self.items]
        best = int(np.argmax(similar))
        if similar[best] < self.limit:
            return None
        self.items.append(self.items.pop(best))
        return self.items[-1][1]
```

The interesting part is what can go wrong. "How do I cancel my order?" and "How do I change my order?" have similar vectors and need different answers. So the limit has to be high, and you never share an answer that depends on the person who asks.
:::

::: task json | Find the JSON in the answer | medium
You asked a model for JSON, and it has written some friendly words around it. Give back the first piece of `text` that is a valid JSON object, as a dictionary, or None if there is none. There may be other curly brackets in the text.

```py start
import json

def find_json(text):
    return json.loads(text)
```
```py test
chatty = 'Sure! Here it is: {"name": "Sana", "tags": {"a": 1}} I hope this helps :}'
test("find_json(chatty)", {"name": "Sana", "tags": {"a": 1}})
tricky = 'Replace {x} first. {"text": "a } inside", "ok": true} {"second": 2}'
test("find_json(tricky)", {"text": "a } inside", "ok": True})
test("find_json('I am sorry, { I cannot do that.')", None)
```
---
```py answer
import json

def find_json(text):
    reader = json.JSONDecoder()
    at = text.find("{")
    while at >= 0:
        try:
            return reader.raw_decode(text, at)[0]
        except json.JSONDecodeError:
            at = text.find("{", at + 1)
    return None
```

`raw_decode` begins at a given place, reads one complete value and ignores what comes after it. If you don't know this function, you can count the brackets yourself, but then you have to skip the ones inside of quotation marks. Say that this is only a safety net. It is better to force the model to write valid JSON, as in [[prompting]].
:::

::: task agent | The loop of an agent | medium
`model(messages)` gives back a dictionary. It is either `{"answer": text}`, or `{"tool": name, "input": value}` if the model wants to use a tool. Write the loop. When the model asks for a tool, call `tools[name](value)` and add `{"role": "tool", "text": ...}` with the result as text to the messages. Then ask the model again, until there is an answer. If the tool doesn't exist or stops with an error, add a message whose text begins with `error`, and go on. Call the model at most `limit` times, and give back None if it hasn't answered by then.

```py start
def run_agent(model, tools, question, limit=5):
    messages = [{"role": "user", "text": question}]
    return model(messages).get("answer")
```
```py test
def script(*replies):
    todo, seen = list(replies), []
    def model(messages):
        seen.append([m["text"] for m in messages])
        return todo.pop(0) if todo else {"tool": "double", "input": 1}
    return model, seen
tools = {"double": lambda x: 2 * x, "broken": lambda x: 1 / 0}
def talk(*replies, limit=5):
    model, seen = script(*replies)
    answer = run_agent(model, tools, "hi", limit)
    return answer, seen[-1], len(seen)
test("talk({'answer': 'hello'})", ("hello", ["hi"], 1))
test("talk({'tool': 'double', 'input': 21}, {'answer': 'it is 42'})", ("it is 42", ["hi", "42"], 2))
def after_error(name):
    answer, texts, calls = talk({"tool": name, "input": 3}, {"answer": "sorry"})
    return answer, texts[-1].lower().startswith("error"), calls
test("after_error('broken')", ("sorry", True, 2))
test("after_error('unknown')", ("sorry", True, 2))
test("talk(limit=3)", (None, ["hi", "2", "2"], 3))
```
---
```py answer
def run_agent(model, tools, question, limit=5):
    messages = [{"role": "user", "text": question}]
    for _ in range(limit):
        reply = model(messages)
        if "answer" in reply:
            return reply["answer"]
        try:
            text = str(tools[reply["tool"]](reply["input"]))
        except Exception as error:
            text = f"error: {error!r}"
        messages.append({"role": "tool", "text": text})
    return None
```

Here you can show that you have built one. A model can often repair its own mistake if it is told what went wrong, so the error goes back into the conversation. The limit stops an agent that runs in circles. Then talk about what is missing, such as permissions for tools that change something, a limit for the costs, and a log of every step. See [[agents]].
:::

::: task server | Continuous batching | hard
A server writes for at most `places` requests at the same time. `requests` is a list of pairs `(arrival, length)`. Time runs in steps, beginning with step 0. At the beginning of step t, the requests that have arrived by then, so with `arrival <= t`, may take the free places. The one that arrived first goes first, and if two arrived together, the one that comes first in the list. In every step, each request in a place gets one token. When it has `length` tokens, it leaves at the end of the step. Give back the number of the step in which each request got its last token.

```py start
def serve(requests, places):
    return [0 for r in requests]
```
```py test
test("serve([(0, 3), (0, 1), (0, 2), (5, 1)], 2)", [2, 0, 2, 5])
test("serve([(0, 2), (0, 1), (1, 1)], 1)", [1, 2, 3])
test("serve([(4, 2), (0, 5), (1, 1)], 2)", [5, 4, 1])
test("serve([], 2)", [])
```
---
```py answer
def serve(requests, places):
    waiting = sorted(range(len(requests)), key=lambda i: requests[i][0])
    running, done, t = {}, [None] * len(requests), 0
    while waiting or running:
        while waiting and len(running) < places and requests[waiting[0]][0] <= t:
            i = waiting.pop(0)
            running[i] = requests[i][1]
        for i in list(running):
            running[i] -= 1
            if running[i] == 0:
                done[i] = t
                del running[i]
        t += 1
    return done
```

`sorted` keeps the old order when two arrivals are equal, so nothing special has to be done for them. A `deque` would be better than `pop(0)` for a long queue. Compare this with the older way, in which a whole batch has to finish before the next one begins. There the third request of the first test would have to wait for the first one. See [[batching-and-paging]].
:::

::: task stream | The average of a stream | easy
Numbers arrive one after another, and there are too many to store them. Write a class that always knows the average and the variance (the average squared distance from the average) of everything so far. It should stay exact even if the numbers are very large and close together.

```py start
class Stream:
    def __init__(self):
        self.mean, self.var = 0.0, 0.0

    def add(self, x):
        pass
```
```py test
def after(numbers):
    s = Stream()
    for x in numbers:
        s.add(x)
    return s.mean, s.var
test("after([2, 4, 4, 4, 5, 5, 7, 9])", (5, 4))
test("after([3])", (3, 0))
test("after([1e9 + 4, 1e9 + 7, 1e9 + 13, 1e9 + 16])[1]", 22.5)
```
---
```py answer
class Stream:
    def __init__(self):
        self.n, self.mean, self.var = 0, 0.0, 0.0
        self.total = 0.0             # the sum of the squared distances

    def add(self, x):
        self.n += 1
        old = x - self.mean
        self.mean += old / self.n
        self.total += old * (x - self.mean)
        self.var = self.total / self.n
```

You could also keep the sum of the numbers and the sum of their squares. But then the last test fails, because you subtract two huge numbers that are nearly equal. The method above comes from B. P. Welford, and many programs use it to bring inputs to the same scale while they arrive.
:::

::: task group | Who sees the new model? | easy
In an A/B test, a part of the users gets the new model. Write a function that says True for about `share` of all the users. The same `user` must always get the same result for the same `test`, on every computer and without storing anything. In another test the users have to be divided differently.

```py start
import hashlib

def gets_new_model(user, test, share):
    return False
```
```py test
people = [f"user-{i}" for i in range(20000)]
first = [gets_new_model(p, "search", 0.1) for p in people]
other = [gets_new_model(p, "colours", 0.1) for p in people]
check("abs(sum(first) / 20000 - 0.1) < 0.01", "The share of the users is wrong.")
check("first == [gets_new_model(p, 'search', 0.1) for p in people]", "The same user got two different results.")
check("abs(sum(a and b for a, b in zip(first, other)) / 20000 - 0.01) < 0.004", "In a second test, the same people are chosen again too often or too seldom.")
check("all(gets_new_model(p, 'search', 0.3) for p, a in zip(people, first) if a)", "If the share grows, those who had the new model should keep it.")
```
---
```py answer
import hashlib

def gets_new_model(user, test, share):
    text = f"{test}:{user}".encode()
    number = int(hashlib.sha256(text).hexdigest(), 16)
    return number % 10_000 < share * 10_000
```

Python's own `hash` is no good here, because for texts it gives other numbers every time the program starts. The name of the test belongs into the hash. Without it, the same unlucky people would try out every new thing, and the tests would influence each other. See [[hypothesis-tests]].
:::

## Find the mistakes

In these four, the program is there already, but it is wrong. This kind of task has become common, because so much code is now written by models and somebody has to notice when it isn't right. Don't write everything new. Look at the shapes first, then at the masks, then at the loss, and at the end at the step that changes the weights.

::: task broken-attention | An attention with three mistakes | medium
Each word should look only at itself and at the words before it, and the weights of each word have to add up to 1. The questions, keys and values are all `x` itself. Find the three mistakes.

```py start
import numpy as np

def attention(x):
    T, size = x.shape
    scores = x @ x.T / size
    weights = np.exp(scores) / np.exp(scores).sum(axis=0)
    weights = weights * np.tril(np.ones((T, T)))
    return weights @ x, weights
```
```py test
import numpy as np
x = np.random.default_rng(0).normal(size=(4, 8))
s = np.array([[x[i] @ x[j] / 8 ** 0.5 if j <= i else -np.inf for j in range(4)] for i in range(4)])
w = np.exp(s) / np.exp(s).sum(axis=1, keepdims=True)
test("attention(x)[1].sum(axis=1)", [1, 1, 1, 1])
test("attention(x)[1]", w)
test("attention(x)[0]", w @ x)
```
---
```py answer
import numpy as np

def attention(x):
    T, size = x.shape
    scores = x @ x.T / np.sqrt(size)
    scores = np.where(np.tril(np.ones((T, T))) == 1, scores, -np.inf)
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ x, weights
```

The scores have to be divided by the root of the size. The sum has to run over each row, because a row holds the weights of one word. And the mask has to come before the softmax. If it comes later, a word that may look at only one place loses most of its weight. None of the three gives an error message, and the training would even work a little, which makes them so unpleasant.
:::

::: task broken-loss | A loss that is much too large | easy
`X` has the shape (examples, columns), `w` has the shape (columns, 1) and `y` has the shape (examples,). The function should give back the average of the squared errors. Even when every guess is right, it gives a large number. Why?

```py start
import numpy as np

def loss(X, w, y):
    guess = X @ w
    return ((guess - y) ** 2).mean()
```
```py test
import numpy as np
X, w = np.array([[1.0, 0], [0, 1], [1, 1]]), np.array([[2.0], [5.0]])
test("loss(X, w, np.array([2.0, 5.0, 7.0]))", 0)
test("loss(X, w, np.array([2.0, 5.0, 10.0]))", 3)
```
---
```py answer
import numpy as np

def loss(X, w, y):
    guess = X @ w                          # (examples, 1)
    return ((guess[:, 0] - y) ** 2).mean()
```

`guess` has the shape (3, 1) and `y` has the shape (3,). NumPy stretches both to (3, 3), and so every guess is compared with every answer. PyTorch does the same. This mistake has cost people weeks, because the model does learn something, namely the average. Write down the shapes, or check them with `assert guess.shape == y.shape`.
:::

::: task broken-training | A training that goes wrong | medium
This should be a logistic regression that is trained with gradient descent, as in the task further up. There are three mistakes in it. The result should be the same as that of the right method.

```py start
import numpy as np

def train(X, y, rate=0.5, steps=300):
    w, b = np.zeros(X.shape[1]), 0.0
    grad_w, grad_b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ w)))
        grad_w += X.T @ (p - y) / len(y)
        grad_b += (p - y).mean()
        w -= rate * grad_w
        b += rate * grad_b
    return w, b
```
```py test
import numpy as np
rng = np.random.default_rng(0)
X = rng.normal(size=(200, 2))
y = (X @ [1.5, -1] + 1 + rng.normal(size=200) > 0) * 1.0
def right(steps):
    v, Z = np.zeros(3), np.column_stack([X, np.ones(200)])
    for _ in range(steps):
        v -= 0.5 * Z.T @ (1 / (1 + np.exp(-Z @ v)) - y) / 200
    return v[:2], v[2]
after_one, after_all = right(1), right(300)
test("train(X, y, steps=1)", after_one)
test("train(X, y)", after_all)
```
---
```py answer
import numpy as np

def train(X, y, rate=0.5, steps=300):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        grad_w = X.T @ (p - y) / len(y)
        grad_b = (p - y).mean()
        w -= rate * grad_w
        b -= rate * grad_b
    return w, b
```

The bias is missing in the calculation of `p`. The gradients of all the steps are added up, because nobody sets them back to zero. In PyTorch this happens when you forget `optimizer.zero_grad()`. And the bias moves in the wrong direction. A good way to find such things is to train on ten examples only. If the model can't learn even those by heart, something in the code is wrong. See [[debugging-training]].
:::

::: task broken-test | A result that is too good to be true | medium
This function chooses the ten columns that go best with `y`, trains a simple model on the first half of the examples and tests it on the second half. In the first test the labels are thrown with a coin, so nobody can be right in more than about 50 percent of the cases. The function reports nearly 80 percent. Repair it so that it tells the truth.

```py start
import numpy as np

def evaluate(X, y, columns=10):
    link = abs((X - X.mean(axis=0)).T @ (y - y.mean()))
    best = np.argsort(-link)[:columns]
    X = X[:, best]
    half = len(y) // 2
    A, B, a, b = X[:half], X[half:], y[:half], y[half:]
    one, zero = A[a == 1].mean(axis=0), A[a == 0].mean(axis=0)
    guess = ((B - one) ** 2).sum(axis=1) < ((B - zero) ** 2).sum(axis=1)
    return (guess == b).mean()
```
```py test
import numpy as np
rng = np.random.default_rng(0)
def with_a_coin():
    return np.mean([evaluate(rng.normal(size=(100, 1000)), rng.integers(0, 2, 100)) for _ in range(30)])
def with_a_pattern():
    y = rng.integers(0, 2, 200)
    X = rng.normal(size=(200, 300))
    X[:, :10] += 1.5 * y[:, None]
    return evaluate(X, y)
check("0.4 < with_a_coin() < 0.57", "With labels that are thrown with a coin, the result should be close to 0.5.")
check("with_a_pattern() > 0.9", "With labels that can be predicted, the result should be above 0.9.")
```
---
```py answer
import numpy as np

def evaluate(X, y, columns=10):
    half = len(y) // 2
    A, B, a, b = X[:half], X[half:], y[:half], y[half:]
    link = abs((A - A.mean(axis=0)).T @ (a - a.mean()))
    best = np.argsort(-link)[:columns]
    A, B = A[:, best], B[:, best]
    one, zero = A[a == 1].mean(axis=0), A[a == 0].mean(axis=0)
    guess = ((B - one) ** 2).sum(axis=1) < ((B - zero) ** 2).sum(axis=1)
    return (guess == b).mean()
```

The columns were chosen with all the examples, and so the test data had a say in it. Among a thousand columns of pure chance there are always ten that happen to fit. First divide the data, and then do everything else with the training part only. When a result surprises you in a good way, look for a leak before you celebrate. See [[features-and-leakage]].
:::

## Programs for the GPU

If the job is about fast kernels, one of the rounds will be about CUDA. The same few programs are asked again and again, and the book has already shown you most of them.

| The program | What they want to see | Where |
|---|---|---|
| Add two vectors | the whole way from the computer to the card and back | [[first-cuda]] |
| Multiply two matrices | first the plain way, and then with tiles in the shared memory | [[first-cuda]] and [[cuda-memory]] |
| Add up a million numbers | pairs in the shared memory, and only a few atomic additions | [[cuda-sync]] |
| Count how often each letter appears | each block counts for itself first | [[cuda-sync]] |
| Swap the rows and the columns of a matrix | tiles, so that reading and writing both go along whole lines | below |
| Running sums | how to do things at the same time that seem to need one another | below |
| Blur a long row of numbers | each block brings its piece with a small border | below |

Often you are also shown a kernel that works but is slow, and you have to find out why. Go through it in the order of [[profiling-gpus]]. Is it waiting for the memory or for the arithmetic? Do neighbouring threads read neighbouring numbers? Do the threads of a warp take different ways through the program?

::: try
Write the last three programs of the table. Before you write any code, say for each of them which thread reads which number, and which thread writes which one.
---
To swap rows and columns, you want to read along the rows of `A` and to write along the rows of `B`. One thread can't do both at once. So each block brings a square of 32 by 32 numbers into its shared memory, and then takes it out again on its side.

```cpp cuda name:transpose.cu
#include <cstdio>
#include <vector>
#define T 32

__global__ void transpose(const float* A, float* B, int rows, int cols) {
    __shared__ float tile[T][T + 1];             // see below for the + 1
    int y = threadIdx.y, x = threadIdx.x;
    int row = blockIdx.y * T + y, col = blockIdx.x * T + x;
    if (row < rows && col < cols)
        tile[y][x] = A[row * cols + col];        // along the rows of A
    __syncthreads();
    int r = blockIdx.x * T + y, c = blockIdx.y * T + x;
    if (r < cols && c < rows)
        B[r * rows + c] = tile[x][y];            // along the rows of B
}

int main() {
    const int rows = 100, cols = 70, n = rows * cols;
    std::vector<float> A(n), B(n);
    for (int i = 0; i < n; i++) A[i] = i;
    float *dA, *dB;
    cudaMalloc(&dA, n * sizeof(float)); cudaMalloc(&dB, n * sizeof(float));
    cudaMemcpy(dA, A.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    dim3 blocks((cols + T - 1) / T, (rows + T - 1) / T);
    transpose<<<blocks, dim3(T, T)>>>(dA, dB, rows, cols);
    cudaMemcpy(B.data(), dB, n * sizeof(float), cudaMemcpyDeviceToHost);
    int wrong = 0;
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++) wrong += B[j * rows + i] != A[i * cols + j];
    printf("%d of %d elements are wrong\n", wrong, n);
    cudaFree(dA); cudaFree(dB);
}
```

```out
0 of 7000 elements are wrong
```

The shared memory is divided into 32 banks, and each bank can give out only one number at a time. Without the extra column, the 32 threads of a warp would read numbers that all lie in the same bank, and they would have to stand in a line. With one more column, each of them gets a bank of its own. Interviewers love this detail.

For the running sums, every place should hold the sum of all the numbers up to it. This looks as if each step needed the one before. But you can do it in rounds. In the first round, every place adds the number that is one place to the left. In the second round it adds the one that is two places to the left, then four, then eight. After twenty rounds, a million numbers are done.

```cpp cuda name:running.cu
#include <cstdio>
#include <utility>
#include <vector>

__global__ void one_round(const int* in, int* out, int n, int step) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = i >= step ? in[i] + in[i - step] : in[i];
}

int main() {
    const int n = 100000;
    std::vector<int> x(n), y(n);
    for (int i = 0; i < n; i++) x[i] = i % 5;
    int *a, *b;
    cudaMalloc(&a, n * sizeof(int)); cudaMalloc(&b, n * sizeof(int));
    cudaMemcpy(a, x.data(), n * sizeof(int), cudaMemcpyHostToDevice);
    int rounds = 0;
    for (int step = 1; step < n; step *= 2, rounds++) {
        one_round<<<(n + 255) / 256, 256>>>(a, b, n, step);
        std::swap(a, b);
    }
    cudaMemcpy(y.data(), a, n * sizeof(int), cudaMemcpyDeviceToHost);
    int sum = 0, wrong = 0;
    for (int i = 0; i < n; i++) { sum += x[i]; wrong += y[i] != sum; }
    printf("%d rounds, %d wrong, the last sum is %d\n", rounds, wrong, y[n - 1]);
    cudaFree(a); cudaFree(b);
}
```

```out
17 rounds, 0 wrong, the last sum is 200000
```

We need two arrays, because a thread must not read a number that another one has already changed in the same round. This method does more additions than a simple loop, $n \log n$ in place of $n$. There is a longer one that needs only about $2n$, and the library Thrust has it ready under the name `inclusive_scan`. People call the running sum a scan, and it is used for sorting and for throwing out unwanted items from a list.

For the blur, every new number is the average of nine old ones. Neighbouring threads need nearly the same numbers, so each block fetches its piece only once, with a border of four numbers on both sides.

```cpp cuda name:blur.cu
#include <cstdio>
#include <vector>
#define T 256
#define R 4

__device__ float at(const float* in, int i, int n) {
    return in[max(0, min(i, n - 1))];           // stay inside the array
}

__global__ void blur(const float* in, float* out, int n) {
    __shared__ float s[T + 2 * R];
    int t = threadIdx.x, first = blockIdx.x * T;
    s[R + t] = at(in, first + t, n);
    if (t < R) {                                // a few threads bring the borders
        s[t] = at(in, first - R + t, n);
        s[R + T + t] = at(in, first + T + t, n);
    }
    __syncthreads();
    float sum = 0.0f;
    for (int k = 0; k <= 2 * R; k++) sum += s[t + k];
    if (first + t < n) out[first + t] = sum / (2 * R + 1);
}

int main() {
    const int n = 10000;
    std::vector<float> x(n), y(n);
    for (int i = 0; i < n; i++) x[i] = i % 100;
    float *a, *b;
    cudaMalloc(&a, n * sizeof(float)); cudaMalloc(&b, n * sizeof(float));
    cudaMemcpy(a, x.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    blur<<<(n + T - 1) / T, T>>>(a, b, n);
    cudaMemcpy(y.data(), b, n * sizeof(float), cudaMemcpyDeviceToHost);
    int wrong = 0;
    for (int i = 0; i < n; i++) {
        float sum = 0.0f;
        for (int k = i - R; k <= i + R; k++) sum += x[k < 0 ? 0 : k > n - 1 ? n - 1 : k];
        wrong += sum / (2 * R + 1) != y[i];
    }
    printf("%d of %d numbers are wrong\n", wrong, n);
    cudaFree(a); cudaFree(b);
}
```

```out
0 of 10000 numbers are wrong
```

A calculation in which every place needs its neighbours is called a stencil. Convolutions are of this kind, and so are simulations of heat, water and weather.
:::

## More places to practise

People often ask whether there is a LeetCode for machine learning. By now there are several. I looked at them in December 2026, but such sites change quickly, and what is free today may cost money next year.

| Where | What you find there |
|---|---|
| [Deep-ML](https://www.deep-ml.com/) | A very large collection, from the first matrix to parts of language models, with tests like those on this page. You need a free account. |
| [NeetCode for machine learning](https://neetcode.io/practice/machine-learning) | 36 tasks in a good order, from gradient descent to a small GPT, with videos. |
| [TorchLeet](https://github.com/Exorust/TorchLeet) | Notebooks with tasks in PyTorch, from linear regression to preference training and serving. |
| [LeetGPU](https://leetgpu.com/) | Tasks for the GPU in CUDA, Triton and PyTorch. Your kernel runs on a real card, and you see how fast it is compared with others. |
| [Tensor Puzzles](https://github.com/srush/Tensor-Puzzles) | 21 short riddles about shapes. The same author has made others about [GPUs](https://github.com/srush/GPU-Puzzles), [transformers](https://github.com/srush/Transformer-Puzzles) and [training on many GPUs](https://github.com/srush/LLM-Training-Puzzles). |
| [100 NumPy exercises](https://github.com/rougier/numpy-100) | Small exercises for the evening, if NumPy still feels strange. |

In the interview itself you will often be asked to use PyTorch. When you have solved a task here, write it once more with PyTorch, and compare the result with the function that the library has ready. If both agree on random numbers, you can be sure that you have understood it.

::: quiz
Q. `guess` has the shape (64, 1) and `y` has the shape (64,). What is the shape of `guess - y`?
+ (64, 64) | Yes. Both are stretched, and every guess is compared with every answer. This gives no error, only a wrong loss.
- (64, 1) | This would be so if `y` had the shape (64, 1) as well.
- NumPy stops with an error | It would if the sizes didn't fit. But a size of 1 can always be stretched.
Q. Where does the mask go in attention?
+ On the scores, before the softmax | Yes. The places that nobody may see get minus infinity, and the softmax turns this into a weight of 0.
- On the weights, after the softmax | Then the weights of a word don't add up to 1 any more.
- On the values, before anything else | The words that are hidden would still get a part of the attention.
Q. Your softmax gives nan when the scores are large. What do you do?
+ Subtract the largest score from all of them first | Yes. The result stays the same, and no exponent is above zero.
- Divide all the scores by the largest one | This changes the probabilities.
- Replace every nan by 0 | This hides the problem. The probabilities would still be wrong.
Q. You have ten minutes to find the mistake in a training loop. How do you begin?
+ You check the shapes, and then you see whether the model can learn a few examples by heart | Yes. Both are quick, and they find most mistakes.
- You try other learning rates | If there is a mistake in the code, no learning rate will repair it.
- You write the whole loop again | You don't have the time for it, and they want to see how you search.
:::
