---
needs: matrices, inside-the-machine
---
You have used NumPy a few times already without a proper introduction. It is a Python package for tables of numbers, and everything in this part of the book is built on it. PyTorch, which comes later, copies most of its ways of doing things, so whatever you learn here you will use twice.

There are two ideas in this chapter. The first is that you work with a whole table at once and don't write loops. The second is to keep an eye on the shapes. If you get used to both, you will be able to read most machine learning code.

## Arrays

The central thing in NumPy is the ==array==. It looks like a list, but all of its values have the same type, and they lie side by side in memory.

```py run
import numpy as np
a = np.array([3, 1, 4, 1, 5])
T = np.array([[1, 2, 3],
              [4, 5, 6]])
print(a.shape, a.dtype)
print(T.shape, T.ndim, T.size)
print(T)
```

`shape` tells you the size in every direction, `ndim` is the number of directions, and `size` is the number of values. A single row of numbers has the shape `(5,)`. The comma looks odd, but it only shows that this is a tuple with one entry. A table has two directions. A colour photo has three, namely height, width and colour, and a pile of colour photos has four.

`dtype` is the type of the values. Whole numbers are usually `int64` and decimal numbers `float64`, where 64 is the number of bits. (If you press Run on this page, you will read `int32`, because the Python inside a web page keeps whole numbers in a shorter form.) In machine learning we often use `float32` or even less, because it saves memory.

There are quick ways to make arrays without typing the numbers.

```py run
import numpy as np
print(np.zeros((2, 3)))
print(np.arange(0, 10, 2))
print(np.linspace(0, 1, 5))
rng = np.random.default_rng(seed=0)
print(rng.normal(size=(2, 3)).round(2))
```

The last one draws random numbers from a bell curve. The ==seed== makes sure that you get the same random numbers every time you run the program. Always set it when you do an experiment, or else you will never know whether a change in the result came from your idea or from chance.

## Calculating without loops

If you add two arrays, NumPy adds them place by place. The same is true for all other signs and for functions such as `np.sqrt` and `np.exp`.

```py run
import numpy as np
price = np.array([40.0, 25.0, 60.0])
count = np.array([2, 5, 1])
print(price * count)
print((price * count).sum())
print(np.sqrt(price).round(2))
print(price > 30)
```

This is called ==vectorised== code. It is shorter than a loop, and it is usually between 10 and 100 times faster, because the loop now runs in compiled code that uses the processor well. Whenever you write a `for` loop over the values of an array, stop for a moment and ask whether NumPy can do the whole thing at once.

## Taking out the parts you need

Positions and slices work as they do for lists, with one position for each direction, separated by commas. A colon alone means "everything in this direction".

```py run
import numpy as np
T = np.array([[1, 2, 3, 4],
              [5, 6, 7, 8],
              [9, 10, 11, 12]])
print(T[1, 2])        # row 1, column 2
print(T[0])           # the first row
print(T[:, 1])        # the second column
print(T[:2, -2:])     # top right corner
```

You can also choose values with a condition. The comparison gives an array of `True` and `False`, and if you put this into the square brackets, you get only the places where it is `True`. This is called a ==mask==.

```py run
import numpy as np
marks = np.array([72, 38, 90, 55, 41])
print(marks[marks >= 50])
print((marks >= 50).sum(), "passed")
print((marks >= 50).mean())
marks[marks < 40] = 40
print(marks)
```

The sum of a mask counts how many are `True`, because `True` counts as 1. The mean gives the share. You will use this trick to work out the accuracy of a model, with `(guess == truth).mean()`.

One thing can surprise you. A slice is not a copy. It is a window onto the same numbers, and if you change something in the window, you change the original. If you need an independent copy, ask for it with `.copy()`.

## Which direction?

Functions like `sum`, `mean` and `max` can work on the whole table, or along one direction. You choose the direction with `axis`, and nearly everybody gets it wrong in the beginning.

::: fig axis
The axis that you name is the one that disappears.
:::

If a table has the shape `(3, 4)`, then `sum(axis=0)` gives a result with the shape `(4,)`. The 3 has disappeared, because the three rows were added together. `sum(axis=1)` gives the shape `(3,)`. Don't try to remember "rows" or "columns". Remember that the axis you name is the one that goes away.

```py run
import numpy as np
T = np.array([[1, 2, 3, 4],
              [5, 6, 7, 8],
              [9, 10, 11, 12]])
print(T.sum())
print(T.sum(axis=0))
print(T.sum(axis=1))
print(T.sum(axis=1, keepdims=True).shape)
```

With `keepdims=True` the direction stays there with the size 1. You will see in a moment why that is useful.

## Shapes that don't match

What happens if you add an array with the shape `(3, 4)` and one with the shape `(4,)`? By the strict rules of maths this isn't allowed. NumPy is helpful and stretches the smaller one, as if it were copied three times. This is called ==broadcasting==.

::: fig broadcast
The smaller array is stretched until the shapes agree. A direction can be stretched only if its size is 1.
:::

The rule is this. Write the two shapes under each other, aligned on the right side. If one is shorter, fill it up with ones on the left. Then compare them place by place. The sizes must be equal, or one of them must be 1. A 1 is stretched to the size of the other. If they are different and neither is 1, you get an error.

```text
(3, 4)          (3, 4)          (3, 4)
   (4,)         (3, 1)          (3,)
-------         -------         -------
(3, 4) ok       (3, 4) ok       error: 4 and 3
```

The most common use is to bring all columns of a table to a similar size. We subtract the mean of each column and divide by its standard deviation.

```py run
import numpy as np
people = np.array([[170, 65, 21],
                   [160, 52, 34],
                   [182, 90, 45],
                   [155, 48, 19]], dtype=float)
mean = people.mean(axis=0)
std = people.std(axis=0)
z = (people - mean) / std
print(mean.shape, z.shape)
print(z.round(2))
```

`people` has the shape `(4, 3)` and `mean` has the shape `(3,)`, so the mean is stretched over the four rows, and that is what we want. If you want to do the same for each row, take the mean with `axis=1, keepdims=True`. The shape is then `(4, 1)`, which fits. Without `keepdims` it would be `(4,)`, and that doesn't match `(4, 3)`.

Broadcasting can also hide mistakes. If you subtract an array of shape `(100,)` from one of shape `(100, 1)`, you don't get 100 numbers. You get a table of 100 by 100, without any warning, and your loss will be nonsense. When a result looks strange, print the shapes.

## Changing the shape

The numbers in an array lie in one long row in memory, and the shape only says how to read them. So you can change the shape without moving anything, as long as the number of values stays the same.

```py run
import numpy as np
a = np.arange(12)
print(a.reshape(3, 4))
print(a.reshape(2, -1).shape)
picture = np.zeros((28, 28))
print(picture.reshape(-1).shape)
print(picture[None, :, :].shape)
```

If you write −1 for one of the sizes, NumPy works it out for you. `reshape(-1)` makes one long row, and this is how a picture is turned into a vector. `None` in the brackets adds a direction with the size 1.

Take care not to confuse `reshape` with `.T`, which swaps rows and columns. Both can turn a `(3, 4)` table into a `(4, 3)` one, but the numbers end up in different places. If you use `reshape` where you wanted `.T`, the shapes fit, the program runs, and everything in it is wrong.

## Putting it together

Here is a typical example. We have 500 points, and we want the distance from each of them to each of 3 other points. With loops it would take six or seven lines and a lot of time. With broadcasting it takes one.

```py run
import numpy as np
rng = np.random.default_rng(0)
points = rng.random((500, 2))
shops = np.array([[0.1, 0.1], [0.5, 0.9], [0.9, 0.2]])

difference = points[:, None, :] - shops[None, :, :]
print(difference.shape)
distance = np.sqrt((difference ** 2).sum(axis=2))
print(distance.shape)
nearest = distance.argmin(axis=1)
print(np.bincount(nearest), "customers for each shop")
```

The points become `(500, 1, 2)` and the shops become `(1, 3, 2)`. The two ones are stretched, so the difference has the shape `(500, 3, 2)`: one arrow for each pair of a point and a shop. Then we square, add over the last direction, and take the root. When you meet a line like this in somebody's code, write the shape next to every step, and it will lose its mystery.

::: try
You have the scores of 4 pictures for 3 classes, one row for each picture. Turn each row into probabilities with softmax, find the class that the model chooses for each picture, and calculate the accuracy. Don't use any loop.

```py run
import numpy as np
scores = np.array([[2.0, 0.1, -1.0],
                   [0.3, 0.2, 1.5],
                   [-1.0, 3.0, 0.0],
                   [1.0, 1.2, 0.8]])
truth = np.array([0, 2, 1, 0])
```
---
```py run
import numpy as np
scores = np.array([[2.0, 0.1, -1.0],
                   [0.3, 0.2, 1.5],
                   [-1.0, 3.0, 0.0],
                   [1.0, 1.2, 0.8]])
truth = np.array([0, 2, 1, 0])
e = np.exp(scores)
p = e / e.sum(axis=1, keepdims=True)
print(p.round(2))
guess = p.argmax(axis=1)
print(guess, (guess == truth).mean())
```

Here `keepdims=True` is needed so that the sums have the shape `(4, 1)` and are stretched across each row.
:::

::: quiz
Q. `X` has the shape `(1000, 20)`. What is the shape of `X.mean(axis=0)`?
+ `(20,)` | Yes. The axis that you name disappears, so there is one mean for each of the 20 columns.
- `(1000,)` | This is what you get with `axis=1`.
- `()`, a single number | You get a single number only if you don't name an axis.
Q. Can an array of shape `(8, 1, 6)` be added to one of shape `(7, 1)`?
+ Yes, and the result has the shape `(8, 7, 6)` | Right. The second one becomes `(1, 7, 1)`, and all the ones are stretched.
- No, because 8 and 7 are different | Align the shapes on the right side. The 7 stands under the 1, and a 1 can be stretched.
- Yes, and the result has the shape `(8, 1, 6)` | The 1 in the middle is stretched to 7.
Q. `b = a[:3]`, and then `b[0] = 99`. What happens to `a`?
+ Its first value becomes 99 too | Yes. A slice is a window onto the same memory. Use `.copy()` if you don't want this.
- Nothing, because `b` is a new array | This is true for slices of a Python list, but not for NumPy arrays.
- It becomes shorter | A slice never changes the shape of the original.
Q. Why should you set a seed for the random numbers in an experiment?
+ So that you can repeat it and get the same result | Yes. Then you know that a different result comes from something you changed.
- So that the numbers are more random | They are the same kind of random numbers. The seed only decides where the sequence begins.
- Because NumPy gives an error without one | It works without a seed and gives you different numbers each time.
:::
