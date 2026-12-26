---
needs: logistic-regression
---
Two students prepare for an exam with the same twenty exercises. The first one learns all twenty solutions by heart. The second one tries to understand how they work, and still gets two of them wrong when he practises. On the twenty exercises the first student looks better. In the exam, with new questions, he is lost.

A model can behave like either of these students, and the first kind of behaviour is called ==overfitting==. It is the central problem of machine learning, and nearly everything that people do to make a model good is in one way or another a fight against it. In this chapter you will learn how to notice it and what you can do about it.

## Too simple, too complicated

Here are some measurements that follow a gentle curve, with a bit of noise. We try to describe them with polynomials. A polynomial of degree 1 is a straight line. Degree 2 can bend once, and each further degree allows one more bend.

::: fig poly
Blue points were used for training, and the green ones are new. Raise the degree and watch the two errors.
:::

With degree 1, the curve can't follow the points at all. It is bad on the old points and bad on the new ones. This is called ==underfitting==. With a degree of 3 or 4, it catches the shape and is good on both. With degree 12, it goes through nearly every blue point, and between them it swings wildly. The error on the blue points is almost zero, and on the green points it is terrible. The model has learned the noise, which means the accidents of these particular measurements, and the next measurements will have other accidents.

Look at how the two errors behave. The training error only ever goes down when the model gets more complicated. The error on new points goes down at first, and then it goes up again. The best model is where it is lowest.

## Two reasons for being wrong

There is a useful way to think about this. Imagine that you could repeat the whole thing many times, each time with fresh data, and train a new model each time.

A model that is too simple would be wrong in about the same way every time. It has a fixed idea in its head, and no data can change it. This kind of error is called ==bias==. (The word is used for several things. Here it has nothing to do with the $b$ in the formula.)

A model that is too complicated would come out quite different every time, because it follows whatever noise it is given. On average it might even be right, but any single one of them is far off. This kind of error is called ==variance==.

When you make a model more flexible, the bias goes down and the variance goes up. You are looking for the point where the sum is smallest. If you add more data, the variance goes down and the bias stays as it is. So more data helps a complicated model a lot and does little for a simple one.

It is fair to add that very large neural networks don't quite follow this picture. They can have many more parameters than examples and still work well on new data, and people are still arguing about the reasons. For the classical models in this part the picture is right, and as a way of thinking it helps everywhere.

## Three piles of data

If you want to choose the degree of the polynomial, you compare several models on data that wasn't used for training. But if you use the test set for that and pick the winner, then the test set has helped you to choose. The winner may have won partly by luck, and its score is too good to be true.

So we need three piles. The training set is for finding the parameters. The ==validation set== is for choosing between models and settings. The test set stays in the drawer until the very end, and it is used once.

The settings that you choose in this way, such as the degree of the polynomial or the learning rate, are not found by the training itself. They are called ==hyperparameters==.

If you look at the test set ten times and change something each time, you are slowly learning it by heart, even though no program has been trained on it. This has happened to whole fields of research, where thousands of people competed on the same test set for years.

## Using the data better

If you have only 200 examples, you don't want to give away 40 for validation. And a result that depends on 40 examples is shaky anyway. There is a neat solution, which is called ==cross-validation==.

::: fig folds
Every part of the data takes one turn as the validation set. In the end, each example has been used for both purposes, but never at the same time.
:::

You cut the training data into five parts, train on four of them, and measure on the fifth. Then you do it again and leave out another part, until each part has had its turn. The average of the five results is a much more reliable number, and the spread between them tells you how much luck is involved. The price is that you train five times.

```py run
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

rng = np.random.default_rng(1)
x = np.sort(rng.uniform(0, 1, 40))
y = np.sin(5 * x) + rng.normal(0, 0.25, 40)

for degree in [1, 3, 5, 9, 15]:
    model = make_pipeline(PolynomialFeatures(degree),
                          LinearRegression())
    model.fit(x[:, None], y)
    train = np.mean((model.predict(x[:, None]) - y) ** 2)
    scores = -cross_val_score(model, x[:, None], y, cv=10,
                              scoring="neg_mean_squared_error")
    print(f"degree {degree:2}  training {train:.3f}  "
          f"cross-validation {scores.mean():.3f}")
```

The training error gets smaller and smaller, and the error from the cross-validation has its lowest point in the middle. With degree 15 it explodes.

## Holding the weights back

You could fight overfitting by allowing only simple models. There is a better way. Take a flexible model, and make it pay for being extravagant. When a polynomial swings wildly, its weights are huge, because large positive and large negative parts have to cancel each other. So we add a penalty for large weights to the loss. This is called ==regularisation==.

$$L_{\text{new}} = L + \lambda \sum_j w_j^2$$

Now the model has two wishes. It wants to fit the data, and it wants to keep its weights small. It will only make a weight large if that improves the fit by enough. The number $\lambda$ (lambda) says how much the second wish counts.

::: fig ridge
The same points, always with degree 12, but with a penalty for large weights. With no penalty the curve swings, and with a very large one it becomes flat.
:::

This version, with the squares, is called L2 regularisation. In linear regression it is known as ==ridge==, and in deep learning people call it weight decay. In [[bayes-and-likelihood]] we saw where it comes from. It is what Bayes' rule tells you to do if you believe, before seeing any data, that the weights are probably small.

The other common version uses the plain size of the weights, $\lambda \sum \lvert w_j \rvert$. It is called L1 regularisation, or the ==lasso==. It has a remarkable property: it sets many of the weights to exactly zero. The model then uses only some of the features and ignores the rest, and this is handy when you have thousands of columns and suspect that most of them are useless.

Why do they behave so differently? The square of a small number is tiny, so once a weight is small, ridge sees no reason to push it any further. The lasso pushes with the same force all the way down to zero.

```py run
import numpy as np
from sklearn.linear_model import Lasso, LinearRegression, Ridge

rng = np.random.default_rng(0)
X = rng.normal(size=(60, 10))
y = 3 * X[:, 0] - 2 * X[:, 1] + rng.normal(0, 1, 60)

for model in [LinearRegression(), Ridge(alpha=10), Lasso(alpha=0.2)]:
    model.fit(X, y)
    print(f"{type(model).__name__:17}", model.coef_.round(1) + 0)
```

Only the first two columns mean anything here. The lasso has found this out by itself.

Before you use a penalty, bring all the features to the same scale. Otherwise a feature that is measured in millimetres is punished differently from the same feature in kilometres.

## Other ways to fight it

More data is the best medicine, and often the most expensive one. If you can't get more, you can sometimes make more. A picture of a cat is still a picture of a cat if you flip it, turn it a little, or make it darker. This is called data augmentation.

When you train step by step, you can stop early. In the beginning the model learns the broad pattern, and only later does it begin to learn the noise. So watch the validation error while you train, and stop when it hasn't become better for a while. This is called ==early stopping==, and it is used everywhere.

You can train several models and take the average of their predictions. The accidents that each of them has learned are different, so they cancel out, and what they have in common remains. We will use this in [[decision-trees]].

## Finding out what you need

If a model isn't good enough, look at the two errors before you decide what to do.

| Training error | Validation error | What is wrong | What helps |
|---|---|---|---|
| high | high | underfitting | a more flexible model, better features, less regularisation |
| low | high | overfitting | more data, more regularisation, a simpler model |
| low | low | nothing | check that the validation set is honest, then celebrate |

This small table saves people weeks of work. If both errors are high, collecting more data will hardly help, and still many teams spend months on exactly that.

A drawing can tell you even more. Train on a tenth of your data, then on two tenths, and so on, and draw both errors each time. If the two curves are still far apart at the end, more data will bring them closer. If they have met at a level that is too high, you need another model.

::: try
Take the 40 points from the cross-validation example, use degree 15, and put a `StandardScaler` and `Ridge` in the place of the plain regression. Try the values 0.00001, 0.001, 0.1, 10 and 1000 for `alpha`, and find the one with the lowest error in the cross-validation.

```py run
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
```
---
```py run
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(1)
x = np.sort(rng.uniform(0, 1, 40))
y = np.sin(5 * x) + rng.normal(0, 0.25, 40)
for alpha in [1e-5, 1e-3, 0.1, 10, 1000]:
    model = make_pipeline(PolynomialFeatures(15),
                          StandardScaler(), Ridge(alpha=alpha))
    s = -cross_val_score(model, x[:, None], y, cv=10,
                         scoring="neg_mean_squared_error")
    print(f"alpha {alpha:8}  cross-validation {s.mean():.3f}")
```

With the right penalty, the model of degree 15 is about as good as the best simple one, and you didn't have to choose the degree.
:::

::: quiz
Q. The training error is 1 percent and the validation error is 18 percent. What is going on?
+ The model is overfitting | Yes. It knows the training examples very well and can't carry this over to new ones.
- The model is underfitting | Then the training error would be high as well.
- The validation set is too easy | If it were too easy, the validation error would be lower than expected, not higher.
Q. Why do we need a validation set and also a test set?
+ Choosing the best model with some data makes that data useless for an honest final score | Yes. The winner may have been lucky on it, so we need something untouched for the end.
- The test set is for training and the validation set is for testing | Neither of them is used for training.
- Two results are always better than one | You could split anything in two. The point is that the two have different jobs.
Q. What happens if you make $\lambda$ extremely large?
+ All the weights go towards zero, and the model underfits | Yes. The penalty is then so expensive that the model stops caring about the data.
- The model overfits | It is the opposite. A penalty that is too small allows overfitting.
- The training error becomes zero | A large penalty makes the training error larger.
Q. Both errors are high and nearly equal. Which of these will probably help?
+ A more flexible model or better features | Yes. The model can't even describe the data that it has seen.
- Twice as much data | The model is not able to use the data that it already has.
- A stronger penalty for large weights | It would hold the model back even more.
:::
