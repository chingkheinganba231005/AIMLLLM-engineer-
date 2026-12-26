---
needs: linear-regression, information
---
Will this customer cancel her contract? Is this message spam? Does the X-ray show a broken bone? The answer to all of these is yes or no, and a straight line is not made for that. In this chapter we change linear regression a little, so that it gives us a probability. The result is called logistic regression. Despite its name it is a method for classification, and it is one of the most widely used models in the world. It is also exactly one neuron of a neural network, so you will learn two things at once.

## Why not a straight line?

We could write 1 for yes and 0 for no and fit a line. The trouble is that a line goes up for ever. For one customer it would say 1.7, and for another −0.4, and neither of those is a probability.

What we need is a function that takes any number and squeezes it into the range between 0 and 1. You met it in [[derivatives]]. It is the sigmoid.

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

So we first calculate a score, in the same way as before, and then we push it through the sigmoid.

$$z = w_1 x_1 + w_2 x_2 + \dots + b \qquad p = \sigma(z)$$

A score of 0 becomes a probability of 0.5. A score of 2 becomes 0.88, and a score of −2 becomes 0.12. The larger the score, the closer the probability comes to 1, without ever reaching it.

::: fig sig
Hours of study and whether the student passed. Change the weight and the bias, and look at the loss.
:::

In the figure, the weight decides how steep the curve is, and the bias moves it to the left or to the right. Play with it until the loss is as small as you can make it.

## What the loss should be

The squared error isn't a good choice here. We have a probability, and for probabilities we know from [[information]] how to measure the surprise. If the true answer is yes, the loss is $-\log p$. If the true answer is no, it is $-\log(1-p)$. Because the label $y$ is either 1 or 0, both cases can be written in one line.

$$L = -\big[\, y \log p + (1 - y) \log(1 - p) \,\big]$$

This is called ==binary cross-entropy== or log loss. For $y = 1$ the second part vanishes, and for $y = 0$ the first part does.

Now something nice happens. If you work out the gradient with the chain rule, the derivative of the logarithm and the derivative of the sigmoid cancel each other almost completely, and what is left could not be simpler.

$$\frac{\partial L}{\partial w_j} = (p - y)\, x_j \qquad \frac{\partial L}{\partial b} = p - y$$

It is the error times the input, just as in linear regression. If the model says 0.9 and the truth is 1, the push is small. If the model says 0.9 and the truth is 0, the push is large. This happy cancelling is one reason why the sigmoid and the cross-entropy are always used together.

## Building it from scratch

There is no formula that gives the best weights directly, so we walk downhill. The loss is convex, which means there is only one valley, so we can't get lost.

```py run
import numpy as np
rng = np.random.default_rng(0)

# 400 customers: months since they joined, complaints
n = 400
months = rng.uniform(0, 36, n)
complaints = rng.poisson(1.2, n)
z_true = 0.5 - 0.12 * months + 0.9 * complaints
left = rng.random(n) < 1 / (1 + np.exp(-z_true))

X = np.column_stack([months, complaints]).astype(float)
mean, std = X.mean(axis=0), X.std(axis=0)
Z = (X - mean) / std
y = left.astype(float)

w, b = np.zeros(2), 0.0
for step in range(1001):
    p = 1 / (1 + np.exp(-(Z @ w + b)))
    if step % 250 == 0:
        loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        print(f"step {step:4}  loss {loss:.4f}")
    w -= 0.5 * Z.T @ (p - y) / n
    b -= 0.5 * np.mean(p - y)
print("weights in the original units:", (w / std).round(2))
```

The loss begins at 0.693, which is $\ln 2$. This is the loss of somebody who says "fifty-fifty" for everything. The weights end up close to −0.12 and 0.9, which I used to make the data.

With scikit-learn it is two lines.

```py run
from sklearn.linear_model import LogisticRegression
model = LogisticRegression().fit(Z, y)
print((model.coef_[0] / std).round(2))
new = (np.array([[2, 3], [30, 0]]) - mean) / std
print(model.predict_proba(new)[:, 1].round(3))
```

A customer who joined two months ago and has complained three times will probably leave. One who has been here for thirty months without a complaint will almost surely stay.

## The border between yes and no

If you have to decide, you need a limit. The usual one is 0.5, which is where the score is zero. With two features, all the places where $w_1 x_1 + w_2 x_2 + b = 0$ form a straight line. On one side of it the model says yes, and on the other side it says no. This line is called the ==decision boundary==.

::: fig boundary
Two kinds of points and the border between them. The shading shows the probability, and it changes slowly near the border and quickly if the weights are large.
:::

The weights form an arrow that points at a right angle to the border, towards the side of "yes". You know this from the dot product. The further a point lies in the direction of the arrow, the higher its score.

The border is always straight. If the two groups can only be separated by a curve, you can add new features, such as squares and products, as we did in the last chapter. Or you use another model, which draws curves by itself.

You are also free to choose another limit than 0.5. If missing a sick person is much worse than a false alarm, you may want to act at 0.1 already. The model gives you probabilities, and what you do with them is a second decision that depends on the costs. We will come back to this in [[metrics]].

## Reading the weights

What does a weight of 0.9 for complaints mean? It is added to the score, and the score is the logarithm of the ==odds==. The odds are what people use in betting: the probability of yes divided by the probability of no. If something has the probability 0.8, its odds are 4 to 1.

$$z = \log \frac{p}{1 - p}$$

Adding 0.9 to the logarithm means multiplying the odds by $e^{0.9} \approx 2.5$. So every complaint makes the odds of leaving two and a half times larger. Doctors and social scientists like this model for exactly this reason. It tells them how strongly each thing matters, in a form that they can write into a report.

## More than two answers

If the answer can be cat, dog or bird, we give each class its own weights and its own score, and in place of the sigmoid we use the softmax from [[distributions]]. The loss is still the surprise at the right answer.

$$p_k = \frac{e^{z_k}}{\sum_j e^{z_j}} \qquad L = -\log p_{\text{right class}}$$

The gradient keeps its simple form. For each class it is the probability that the model gave, minus 1 if it was the right class and minus 0 if it wasn't.

```py run
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

digits = load_digits()
print(digits.data.shape, "pictures of 8 by 8 dots")
X_train, X_test, y_train, y_test = train_test_split(
    digits.data / 16, digits.target, test_size=0.25, random_state=0)
model = LogisticRegression(max_iter=2000).fit(X_train, y_train)
print("weights:", model.coef_.shape)
print("test accuracy:", round(model.score(X_test, y_test), 3))
```

These are pictures of handwritten digits, with 64 numbers for each picture. A model with ten rows of 64 weights reads about 95 out of 100 digits correctly. You can picture each row of weights as a stencil: where the weight is positive, the model hopes to see ink, and where it is negative, it hopes to see none.

Keep this model in mind. The last layer of nearly every neural network for classification, and also the last layer of a language model, is exactly this: a matrix of weights, a softmax, and the cross-entropy. The rest of the network only prepares better features for it.

::: try
In the figure with the two kinds of points, what happens to the probabilities if you multiply all the weights and the bias by ten? Does the border move? Write down your answer before you check it with a few lines of code.
---
The border doesn't move, because $10z = 0$ in the same places as $z = 0$. But all the scores become ten times larger, so the probabilities jump to nearly 0 or nearly 1 as soon as you leave the border. The model makes the same decisions, and it is much more sure of itself. If the two groups can be separated perfectly, training would make the weights larger and larger without end, because that keeps lowering the loss. The penalty that scikit-learn adds by default prevents this, and it is the subject of the next chapter.
:::

::: quiz
Q. The score $z$ of a customer is 0. What probability does the model give?
+ 0.5 | Yes. The sigmoid of zero is one half, and this is where the border lies.
- 0 | A probability close to 0 needs a score that is far below zero, such as −6.
- 1 | For a probability close to 1, the score has to be large and positive.
Q. The model says 0.95, and the truth is "no". What is the loss?
+ $-\ln 0.05 \approx 3.0$ | Yes. The model gave "no" only 5 percent, so it is very surprised.
- $-\ln 0.95 \approx 0.05$ | This would be the loss if the truth were "yes".
- 0.95 | This is the size of the error, and it appears in the gradient. The loss is a logarithm.
Q. What does the shape of the decision boundary look like with two features?
+ A straight line | Yes. It is the set of points where a weighted sum is zero.
- A curve in the shape of an S | The S appears when you draw the probability. The border itself is straight.
- It can have any shape | For this you need other models or additional features.
Q. Which loss do you get at the beginning, when all the weights are zero and there are ten classes?
+ About 2.3 | Yes. Each class gets 0.1, and $-\ln 0.1$ is 2.3. It is a good check that everything is connected properly.
- About 0.69 | This is the value for two classes.
- 0 | A loss of zero would mean that the model is sure of every right answer.
:::
