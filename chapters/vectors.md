---
needs: functions-and-graphs
---
A machine learning model can't look at a song, a customer or a word. It can only look at numbers. So the first step is always to describe the thing with a list of numbers. A flat might be described by its size, its number of rooms and its distance from the nearest station, for example $[52, 2, 0.4]$. Such a list, where the order matters, is called a ==vector==. In this chapter you will learn what you can do with vectors, and why it helps to think of them as arrows.

## A list and an arrow

Take a vector with two numbers, such as $[3, 2]$. You can read it as an instruction: go 3 steps to the right and 2 steps up. If you draw this, you get an arrow from the starting point to the place where you end up. So every vector with two numbers is an arrow on a sheet of paper, and every arrow is a list of two numbers.

With three numbers you get an arrow in space. With four or more, nobody can draw it. That doesn't matter, because everything we find out for two numbers will also be true for a thousand, and we can go on using the words that we know from drawings, such as length, distance and angle. The number of entries is called the ==dimension==. The vectors inside a large language model often have several thousand dimensions, and the people who work with them picture two or three.

We write vectors as small letters, sometimes in bold or with an arrow on top. Here I will write $\mathbf{a} = [a_1, a_2]$.

## Adding and stretching

Two vectors are added place by place, and this means that you follow one arrow and then the other. If you multiply a vector by an ordinary number, each entry is multiplied, and the arrow becomes longer or shorter without turning. With a negative number it points the other way.

$$[3, 1] + [1, 2] = [4, 3] \qquad 2 \cdot [3, 1] = [6, 2]$$

::: fig add
Drag the two arrows. The green one is their sum, and you reach it by following first one arrow and then the other.
:::

These two operations are the whole basis of the subject. A combination such as $2\mathbf{a} + 3\mathbf{b}$ is called a ==linear combination==, and you will see that a neural network does hardly anything else.

## How long is it?

For the length of an arrow we need the rule of Pythagoras. If you go 3 to the right and 4 up, the straight way has the length $\sqrt{3^2 + 4^2} = 5$. The length of a vector is also called its ==norm==, and it is written with double lines.

$$\lVert \mathbf{a} \rVert = \sqrt{a_1^2 + a_2^2 + \dots + a_n^2}$$

The distance between two points is the length of the arrow that leads from one to the other, and you get this arrow by subtracting. So $\lVert \mathbf{a} - \mathbf{b} \rVert$ tells you how different two things are. If two flats have nearly the same numbers, their distance is small.

There is another way to measure length, where you add up the sizes of the entries without squaring. It is called the L1 norm, and the one with the square root is called the L2 norm. The L1 norm is the way a taxi has to go in a city with square blocks, and the L2 norm is the way a bird flies.

If you divide a vector by its own length, you get an arrow in the same direction with length 1. This is called ==normalising==, and it is useful when only the direction matters.

## The dot product

The most important thing in this chapter is a way to multiply two vectors. You multiply them place by place and then add everything up. The result is one number, and it is called the ==dot product==.

$$\mathbf{a} \cdot \mathbf{b} = a_1 b_1 + a_2 b_2 + \dots + a_n b_n$$

You have done this in every shop. If you buy 2 kilos of rice, 1 of dal and 3 of potatoes, and the prices are 60, 110 and 25, you pay $2 \cdot 60 + 1 \cdot 110 + 3 \cdot 25 = 305$. That is the dot product of the amounts and the prices.

```py run
amounts = [2, 1, 3]
prices = [60, 110, 25]
print(sum(a * p for a, p in zip(amounts, prices)))

import numpy as np
print(np.dot(amounts, prices))
print(np.array(amounts) @ np.array(prices))
```

NumPy has a function for it, and the sign `@` does the same.

The surprising part is what the dot product means in the picture with the arrows. Drag the two arrows around and watch the number.

::: fig dot
The dot product of two arrows. It is largest when they point the same way, zero when they stand at a right angle, and negative when they point away from each other.
:::

So the dot product tells you how much two arrows agree about the direction. There is a formula for this, where $\theta$ is the angle between them.

$$\mathbf{a} \cdot \mathbf{b} = \lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert \cos\theta$$

The cosine of an angle is 1 when the angle is zero, 0 at a right angle, and −1 when the arrows are opposite. If you divide the dot product by both lengths, only the cosine is left, and it is called the ==cosine similarity==. It is always between −1 and 1, and it doesn't care how long the arrows are.

## What it is good for

Suppose three friends have given points to four films, from −2 (hated it) to 2 (loved it). Each person is now a vector with four entries.

```py run
import numpy as np

films = ["action", "comedy", "romance", "horror"]
leima = np.array([2, 1, -1, 2])
sana = np.array([1, 1, -2, 2])
tomba = np.array([-2, 1, 2, -1])

def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

print("Leima and Sana: ", round(cosine(leima, sana), 2))
print("Leima and Tomba:", round(cosine(leima, tomba), 2))
```

Leima and Sana have almost the same taste, so their arrows point in nearly the same direction. Tomba's arrow points the other way. If Sana loved a film that Leima hasn't seen, it is a good idea to recommend it to her. The first systems that recommended films and music worked in this way.

The same idea carries the whole field of modern language technology. Every word, every sentence and every picture is turned into a vector, and it is done in such a way that similar things get arrows with similar directions. If you want to find documents about a question, you turn the question into a vector and look for the documents with the largest dot product. And in [[attention]], the words in a sentence use dot products to find out which other words matter to them.

A single artificial neuron is a dot product too. It has a vector of weights, it takes the dot product of the weights and its input, and it adds a number. If the input points in the direction that the weights are looking for, the result is large.

## The shadow of an arrow

There is one more picture that will help you later. Imagine that the sun shines straight down onto the arrow $\mathbf{b}$, and look at the shadow that $\mathbf{a}$ throws on it. This shadow is called the ==projection== of $\mathbf{a}$ onto $\mathbf{b}$. Its length is $\mathbf{a} \cdot \mathbf{b} / \lVert \mathbf{b} \rVert$, and if $\mathbf{b}$ has length 1, it is the dot product itself. It tells you how much of $\mathbf{a}$ goes in the direction of $\mathbf{b}$. The amber line in the last figure shows it.

When we squeeze a table with a hundred columns into two columns in [[pca]], we do it by projecting onto two well-chosen directions.

## Why many dimensions are strange

Most of what you know from drawings remains true in a thousand dimensions, but one thing is quite different. If you pick two arrows at random in the plane, they can have any angle. If you pick two at random in a thousand dimensions, they are almost always nearly at a right angle.

```py run
import numpy as np
rng = np.random.default_rng(0)

for dim in [2, 10, 100, 1000]:
    a = rng.normal(size=(2000, dim))
    b = rng.normal(size=(2000, dim))
    lengths = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    c = (a * b).sum(axis=1) / lengths
    print(dim, "typical size of the cosine:", round(np.abs(c).mean(), 3))
```

There is a lot of room in a space with many dimensions. You can place a huge number of arrows there that hardly disturb each other. This is one reason why language models use such long vectors: they can store a great many different meanings in them without mixing them up. And if you find two long vectors with a cosine of 0.5, that is very unlikely to be an accident.

::: try
You run a small shop for books and you want to suggest one. The customer is described by `[3, 0, 1]`, which says how much she likes science, poetry and history. Find the book with the highest cosine similarity. Then find the one with the highest dot product, and explain why they are different.

```py run
import numpy as np
customer = np.array([3, 0, 1])
books = {"Stars": np.array([2, 0, 1]),
         "Everything": np.array([5, 5, 5]),
         "Songs": np.array([0, 4, 0])}
```
---
```py run
import numpy as np
customer = np.array([3, 0, 1])
books = {"Stars": np.array([2, 0, 1]),
         "Everything": np.array([5, 5, 5]),
         "Songs": np.array([0, 4, 0])}
for name, b in books.items():
    cos = customer @ b / (np.linalg.norm(customer) * np.linalg.norm(b))
    print(f"{name:11} dot {customer @ b:3}   cosine {cos:.2f}")
```

"Everything" has large numbers everywhere, so its dot product is large, although it isn't especially about science. The cosine looks only at the direction, and there "Stars" is the clear winner.
:::

::: quiz
Q. What is $[2, 3] \cdot [4, -1]$?
+ 5 | Yes. It is $2 \cdot 4 + 3 \cdot (-1) = 8 - 3$.
- $[8, -3]$ | You have multiplied place by place. For the dot product, you still have to add the results.
- $[6, 2]$ | This is the sum of the two vectors.
Q. The dot product of two arrows is zero, and neither of them has length zero. What do you know?
+ They stand at a right angle | Yes. Neither of them has any part that goes in the direction of the other.
- They point in the same direction | Then the dot product would be as large as it can be for these lengths.
- They have the same length | The length alone doesn't make it zero. What counts is the angle.
Q. Why do people often use the cosine and not the plain dot product to compare texts?
+ It ignores the lengths and looks only at the direction | Yes. Otherwise a vector with large numbers would win against everything, whether it fits or not.
- It is faster to calculate | It needs more work, because the two lengths have to be calculated as well.
- It is always positive | It can be negative too. It lies between −1 and 1.
Q. What does $\lVert \mathbf{a} - \mathbf{b} \rVert$ tell you?
+ How far apart the two points are | Yes. The difference is the arrow from one to the other, and its length is the distance.
- How much longer $\mathbf{a}$ is than $\mathbf{b}$ | That would be $\lVert \mathbf{a} \rVert - \lVert \mathbf{b} \rVert$, which is something else. Two arrows can be equally long and still far apart.
- The angle between them | For the angle you need the dot product.
:::
