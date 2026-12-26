---
needs: learning-from-data, solving-equations
---
The oldest method of machine learning is more than two hundred years old. Astronomers used it to work out the paths of planets and comets from measurements that were never quite exact. It is still the first thing that a sensible person tries when the answer is a number, because it is quick, it is hard to break, and you can explain the result to somebody who has never heard of machine learning. You know most of the pieces already, and here we put them together.

## Drawing the best line

We have a few flats, and for each of them we know the size and the price. We assume that the price is roughly a straight line, $\hat{y} = wx + b$. The number $w$ is the ==weight== of the size, and $b$ is called the ==bias== or the intercept.

For each flat, the difference between the real price and the line is called the ==residual==. We square all the residuals and add them up, and the best line is the one where this sum is as small as possible.

::: fig squares
Each red square belongs to one flat, and its side is the error of the line. Move the line until the squares cover as little as possible.
:::

Because the errors are squared, one flat that is far away from the line counts much more than several that are a little off. In [[bayes-and-likelihood]] we saw that this is the right thing to do if the noise has the shape of a bell curve. When it doesn't, a single strange point can pull the whole line towards itself, and we will come to this below.

There are two ways to find the best line. One is the formula from [[solving-equations]], and the other is to walk downhill as in [[gradient-descent]]. Both lead to the same place, because the loss has the shape of a single bowl. scikit-learn uses the formula.

## More than one feature

A price doesn't depend on the size alone. So we give each feature a weight of its own.

$$\hat{y} = w_1 x_1 + w_2 x_2 + \dots + w_d x_d + b$$

This is a dot product of the weights with the features. With one feature we had a line, with two we have a tilted sheet, and with more nobody can draw it, but nothing changes in the calculation.

Let us make some data where we know the truth, and see whether the method finds it.

```py run
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
n = 300
size = rng.uniform(25, 110, n)          # square metres
age = rng.uniform(0, 50, n)             # years
walk = rng.uniform(1, 25, n)            # minutes to the station
price = 40 + 9.0 * size - 2.5 * age - 6.0 * walk + rng.normal(0, 40, n)

X = np.column_stack([size, age, walk])
X_train, X_test, y_train, y_test = train_test_split(
    X, price, test_size=0.25, random_state=0)

model = LinearRegression().fit(X_train, y_train)
for name, w in zip(["size", "age", "walk"], model.coef_):
    print(f"{name:5} {w:6.2f}")
print(f"bias  {model.intercept_:6.2f}")
```

The weights come out close to the numbers that I used to make the data. And we can read them. One more square metre adds about 9 to the price, one more year takes away about 2.5, and one more minute of walking takes away about 6, each time if the other features stay the same.

That last condition matters. A weight tells you what happens when one feature changes and all the others are held still. If you leave a feature out, the others take over part of its job, and their weights change. In a city where old flats are always in the centre, a model without the distance to the centre might tell you that age makes a flat more expensive.

## How good is it?

For numbers, there are two measures that everybody uses. The first is the typical size of the error. Take the average of the squared errors and then the square root, so that it has the unit of the price again. This is called ==RMSE== (root mean squared error).

The second one compares your model with the simplest baseline, which always says the average price. It is written $R^2$, and it tells you how much of the variation the model explains. If it is 1, the model is perfect. If it is 0, the model is no better than the average. It can even be negative, if the model is worse than that.

$$R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$$

```py run
guess = model.predict(X_test)
rmse = np.sqrt(np.mean((y_test - guess) ** 2))
baseline = np.sqrt(np.mean((y_test - y_train.mean()) ** 2))
print("RMSE of the model:   ", rmse.round(1))
print("RMSE of the average: ", baseline.round(1))
print("R squared:           ", round(model.score(X_test, y_test), 3))
```

The error of the model is about 40. That is the size of the noise that I put into the data, so nobody could do any better.

## Look at what is left over

After you have fitted a line, draw the residuals. If the model has caught everything, they look like a shapeless cloud around zero. If you see a pattern, the model has missed something.

::: fig residuals
The same line fitted to two sets of data. On the right side of each picture, you see only the errors.
:::

If the residuals form a curve, the truth isn't a straight line. If they get wider from left to right, the noise grows with the price, and it may help to predict the logarithm of the price. You will find such things with your eyes, and a single number such as $R^2$ would never tell you.

## Bending the line

"Linear" regression can also fit curves, which sounds like a contradiction. The method only needs the prediction to be a weighted sum. What you add up is your own choice. If you give it the size and also the square of the size as two features, it fits a parabola.

```py run
rng = np.random.default_rng(1)
x = rng.uniform(0, 10, 80)
y = 3 + 4 * x - 0.35 * x ** 2 + rng.normal(0, 1, 80)

line = LinearRegression().fit(x[:, None], y)
curve = LinearRegression().fit(np.column_stack([x, x ** 2]), y)
print("line:     ", round(line.score(x[:, None], y), 3))
print("with x^2: ", round(curve.score(np.column_stack([x, x ** 2]), y), 3))
print(curve.coef_.round(2), curve.intercept_.round(2))
```

You can also multiply two features with each other. A balcony may be worth more in a large flat than in a small one, and the product of "has a balcony" and "size" lets the model express that. This is called an interaction.

For categories, such as the district, you can't use numbers like 1, 2 and 3, because the model would believe that district 3 is three times as much as district 1. Make a column for each district, which holds a 1 if the flat is there and a 0 if it isn't. This is called ==one-hot encoding==, and there is more about it in [[features-and-leakage]].

## Points that don't belong

Try to find out how much a single point can do.

::: fig outlier
Drag the red point up and down. The amber line uses squared errors, and the violet one uses the plain size of the errors.
:::

A point that is very different from the others is called an ==outlier==. Don't throw outliers away without thinking. First find out what they are. If somebody typed a zero too many, correct it. If it is a real and unusual flat, you have to decide whether your model should be able to deal with such flats. If you need a method that isn't so easily upset, use the absolute error, or the ==Huber loss==, which is a square for small errors and a straight line for large ones.

## Be careful outside of what you know

A line goes on for ever, and the world doesn't. If all the flats in your data are between 25 and 110 square metres, the model has no idea what a palace costs, but if you ask, it will tell you a price without blinking. This is called ==extrapolation==. A baby grows about two centimetres a month, and nobody concludes that it will be nearly five metres tall at the age of twenty.

Most models have this weakness, including the largest neural networks. They are good inside the region where they have seen examples, and unreliable outside of it, and they usually don't warn you.

::: try
Write linear regression with gradient descent yourself for the flats in the first program. Bring the three features to a similar size first by subtracting the mean and dividing by the standard deviation. Use a learning rate of 0.1 and 200 steps, and compare the error on the test set with the one from scikit-learn.

```py run
mean, std = X_train.mean(axis=0), X_train.std(axis=0)
Z = (X_train - mean) / std
w = np.zeros(3)
b = 0.0
# your loop here
```
---
```py run
mean, std = X_train.mean(axis=0), X_train.std(axis=0)
Z = (X_train - mean) / std
w = np.zeros(3)
b = 0.0
for step in range(200):
    off = Z @ w + b - y_train
    w -= 0.1 * 2 * Z.T @ off / len(Z)
    b -= 0.1 * 2 * off.mean()

guess = (X_test - mean) / std @ w + b
print("RMSE:", np.sqrt(np.mean((y_test - guess) ** 2)).round(1))
```

`Z.T @ off` does the sum over all examples for each weight at once. Notice that the test data is scaled with the mean and the spread of the training data, because in real life you wouldn't know those of the test data.
:::

::: quiz
Q. The weight of "age" is −2.5. How do you read this?
+ One more year lowers the predicted price by 2.5, if everything else stays the same | Yes. The last part of the sentence belongs to it.
- Old flats cost 2.5 less than new ones | It is 2.5 for each year, not for all old flats together.
- Age explains 2.5 percent of the price | A weight isn't a percentage. Its size also depends on the unit of the feature.
Q. A model has an $R^2$ of 0 on the test set. What does that mean?
+ It is no better than always guessing the average | Yes. All the work was for nothing, at least with these features.
- It gets every prediction wrong | It may be close now and then. On the whole it is as good as the average.
- It is perfect, because no error is left | A perfect model has an $R^2$ of 1.
Q. The residuals form a clear curve. What should you do?
+ Add a feature that lets the model bend, such as the square | Yes. The curve shows you something that the straight line can't express.
- Nothing, as long as the average residual is zero | It is always zero on the training data. The pattern is what counts.
- Remove the points at both ends | Those points are telling you that the model is too simple.
Q. Why does one outlier pull the line so strongly?
+ Its error is squared, so a large error becomes a huge one | Yes. The line gives in a little everywhere in order to make this one error smaller.
- It is used more often in the training than the others | Every point is used once. The square is what gives it more influence.
- The line has to go through every point | It hardly ever goes exactly through any point.
:::
