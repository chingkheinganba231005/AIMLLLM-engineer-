---
needs: decision-trees
---
A golfer stands 200 metres from the hole. With the first stroke he gets to within 40 metres of it. The second stroke isn't aimed at the full distance, only at the 40 metres that are left. The third one corrects the last three metres. Each stroke deals with the error that the earlier ones have left behind.

In a random forest, all the trees work at the same time, and none of them knows about the others. In boosting, the trees work one after another like the strokes of the golfer, and each new tree learns to correct the errors of all the trees before it. For data in tables, this is the method that wins most competitions, and it runs in countless companies. If you learn only one classical method really well, choose this one.

## Learning from what is left

Let us do it for a prediction of numbers. We begin with the simplest guess, the average. Then we calculate what is left over for each example, which is the true value minus our guess. Now we train a small tree, but not on the true values. We train it to predict what is left over. We add its prediction to our guess, and the guess is now a little better. Then we look at what is still left over, and we train the next tree on that.

::: fig boost
The amber line is the sum of all the trees so far. Below it you see what is left over, and that is what the next tree will learn.
:::

Each tree is small and weak. A depth of 3 to 6 is typical. But the sum of several hundred of them can follow almost any shape.

You can write the whole method in a few lines.

```py run
import numpy as np
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(0)
x = np.sort(rng.uniform(0, 10, 200))[:, None]
y = np.sin(x[:, 0]) * x[:, 0] / 2 + rng.normal(0, 0.4, 200)

guess = np.full(200, y.mean())
rate = 0.1
trees = []
for i in range(201):
    if i % 50 == 0:
        print(f"{i:3} trees, error {np.mean((y - guess) ** 2):.3f}")
    left_over = y - guess
    tree = DecisionTreeRegressor(max_depth=2).fit(x, left_over)
    guess += rate * tree.predict(x)
    trees.append(tree)
```

## Small steps

You will have noticed the `rate`. We don't add the full prediction of each tree. We add only a tenth of it. This looks wasteful, but it makes the result much better on new data. If every tree corrects everything it can see, the early trees learn a lot of noise, and nobody can take it back. With small steps, many trees have to agree before the guess moves far.

This number is called the learning rate, and the name is no accident. What we are doing is gradient descent in disguise. For the squared error, the gradient with respect to our guess is the guess minus the true value, apart from a factor. So "what is left over" is the negative gradient, and each tree is a step downhill. This also tells us how to use the method with any other loss. We take the negative gradient of that loss and train the next tree on it. For yes-or-no questions with the cross-entropy, the negative gradient is $y - p$, as you know from [[logistic-regression]]. This is why the method is called ==gradient boosting==.

## Here, too many trees do harm

In a random forest you can't have too many trees. In boosting you can. Every new tree makes the training error smaller, and at some point it only learns noise. So you need to watch the validation error and stop when it no longer goes down. This is the early stopping from [[overfitting]], and here it does most of the work. In practice you allow a very large number of trees, and let the program find the right moment to stop.

```py run
import numpy as np
from sklearn.ensemble import (HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
n = 5000
F = rng.uniform(0, 1, size=(n, 8))
target = (10 * np.sin(np.pi * F[:, 0] * F[:, 1])
          + 20 * (F[:, 2] - 0.5) ** 2 + 10 * F[:, 3]
          + 5 * F[:, 4] + rng.normal(0, 1, n))
a, b, c, d = train_test_split(F, target, random_state=0)

models = {
    "linear regression": LinearRegression(),
    "random forest": RandomForestRegressor(100, random_state=0),
    "gradient boosting": HistGradientBoostingRegressor(
        learning_rate=0.05, max_iter=2000,
        early_stopping=True, random_state=0)}
for name, m in models.items():
    m.fit(a, c)
    print(f"{name:18} {root_mean_squared_error(d, m.predict(b)):.3f}")
print("trees used:", models["gradient boosting"].n_iter_)
```

The noise in this data has a size of 1, so no method can get below 1. The boosted trees come very close to it.

## XGBoost, LightGBM and CatBoost

scikit-learn has a good version, which we have just used. In industry you will most often meet one of three other packages. They follow the same idea and add clever engineering.

==XGBoost== made the method famous around 2015. It adds two things to what you have seen. First, it looks at the second derivative of the loss as well as the first. If you know how steep a valley is and also how strongly it bends, you can jump much closer to the bottom with one step. Secondly, it has a penalty built in, which makes the trees pay for every leaf and for large values in the leaves. A split is only made if it brings more than it costs.

LightGBM came from Microsoft and is very fast on large data. It first puts the values of each feature into about 255 boxes, so that it has far fewer limits to try, and it always grows the leaf that promises the largest gain. CatBoost came from Yandex and is especially good with categories. It does the target encoding of [[features-and-leakage]] in a way that avoids the leak.

Here is what XGBoost looks like. It has `fit` and `predict`, like everything else.

```py name:with_xgboost.py
from xgboost import XGBRegressor

model = XGBRegressor(
    n_estimators=5000,          # the upper limit
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,              # each tree sees 80% of the rows
    colsample_bytree=0.8,       # and 80% of the columns
    early_stopping_rounds=50)   # stop after 50 rounds without gain
model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)])
print(model.best_iteration)
```

All of these can deal with missing values on their own. At each split they try sending the missing ones to the left and then to the right, and they keep the better way.

## Which settings matter

There are dozens of settings, and beginners lose themselves in them. Only a few make a real difference.

| Setting | What it does | Where to begin |
|---|---|---|
| learning rate | the size of each correction | 0.05 |
| number of trees | how many corrections | a large number, with early stopping |
| depth of the trees, or number of leaves | how complicated one tree may be | depth 6, or 31 leaves |
| smallest number of examples in a leaf | keeps the trees from chasing single points | 20, more if the data is noisy |
| share of rows and columns for each tree | makes the trees different | 0.8 |

Begin with these values and look at the result. Then try other depths, then the size of the leaves. At the very end, make the learning rate smaller and allow more trees, which usually gives a last small gain. If you want a program to search for good settings, let it try random combinations and not a regular grid, because in a grid most of the time goes into settings that make no difference. Tools like Optuna are cleverer still. They look at what has worked so far and try something similar.

Don't spend a week on this. A good new feature nearly always brings more than the best settings.

## Explaining a single prediction

A bank has to be able to say why somebody didn't get a loan. With several hundred trees, nobody can follow the way by hand. There is a method for this that comes from game theory. It treats the features like the members of a team who have earned a prize together, and it asks how the prize should be divided fairly among them. The answer is called ==SHAP values==. For one customer it may say: the average risk is 8 percent, the high debt adds 9 points, the long time in the same job takes away 3, and so this customer is at 14 percent. The parts always add up to the prediction.

Such explanations tell you what the model has done. They don't tell you what would happen in the world if you changed something, because the model only knows what goes together, and not what causes what.

## Trees or neural networks?

For tables with a few thousand to a few million rows, where the columns mean different things, boosted trees are usually as good as neural networks or better. They train in minutes, need little preparation, and are hard to break. Neural networks win when the inputs are all of the same kind and their arrangement matters, as in the dots of a picture, the samples of a sound, or the words of a text. This is where we are heading in part 4.

::: try
In the program that we wrote by hand, replace the learning rate of 0.1 with 1.0. Keep 100 of the 200 points for checking. Compare the error on the points that were not used for training after 10, 50 and 200 trees, for both rates.

```py run
idx = rng.permutation(200)
train, check = idx[:100], idx[100:]
```
---
```py run
idx = rng.permutation(200)
train, check = idx[:100], idx[100:]
for rate in [1.0, 0.1]:
    g_train = np.full(100, y[train].mean())
    g_check = np.full(100, y[train].mean())
    for i in range(1, 201):
        t = DecisionTreeRegressor(max_depth=2)
        t.fit(x[train], y[train] - g_train)
        g_train += rate * t.predict(x[train])
        g_check += rate * t.predict(x[check])
        if i in (10, 50, 200):
            e = np.mean((y[check] - g_check) ** 2)
            print(f"rate {rate}, {i:3} trees: {e:.3f}")
```

With the large rate, the error soon stops getting better and then gets worse. With the small one it needs more trees, and it ends up lower.
:::

::: quiz
Q. What does the next tree in gradient boosting learn to predict?
+ The errors that all the earlier trees together have left | Yes. That is why the trees have to be trained one after another.
- The true values, but on a different random sample | This describes a random forest.
- The predictions of the tree before it | There would be nothing to gain from copying the last tree.
Q. You lower the learning rate from 0.1 to 0.05. What else should you do?
+ Allow more trees | Yes. The steps are half as large, so you need about twice as many of them.
- Allow fewer trees | Then the model would stop far too early.
- Make the trees deeper | This may help or not, but it has nothing to do with the size of the steps.
Q. The validation error has been rising for the last 300 trees. What does this mean?
+ The model is learning noise, and you should use fewer trees | Yes. Early stopping would have done this for you.
- The model needs more trees to recover | In boosting, more trees don't bring the validation error down again once it rises steadily.
- The learning rate is zero | Then nothing would change at all.
Q. For which problem would you not choose boosted trees?
+ Finding out what is shown in a photo | Yes. The position of the dots matters here, and neural networks are made for that.
- Predicting which customers will leave, from a table with 40 columns | This is just what they are good at.
- Estimating the price of a used car from its data | This is a table with mixed columns, so boosted trees are a very good choice.
:::
