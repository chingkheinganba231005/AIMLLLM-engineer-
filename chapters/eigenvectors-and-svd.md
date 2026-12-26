---
needs: solving-equations
---
When a globe spins, every place on it moves, except for the two poles. The line through the poles stays where it is, and if you know this line and how fast the globe turns, you know everything about the movement. In this chapter we do something similar with matrices. We look for the directions that a matrix leaves alone, and we will find that they tell us what the matrix is really about. After that we will meet a way to take any table of numbers apart into simple pieces, ordered by importance. Many people think that this is the most beautiful result in the whole subject, and it is certainly one of the most useful.

## Directions that don't turn

A matrix usually turns an arrow and changes its length at the same time. But for most matrices there are a few special directions where the arrow is only stretched and doesn't turn. Try to find them in the figure.

::: fig eigen
The blue arrow goes in, and the green arrow comes out. Move the blue one around until both lie on the same line. There are two such directions.
:::

An arrow that keeps its direction is called an ==eigenvector== of the matrix, and the number by which it is stretched is called its ==eigenvalue==. The word "eigen" is German and means "own". In a formula we write

$$A\mathbf{v} = \lambda \mathbf{v}$$

On the left side the matrix is applied to $\mathbf{v}$. On the right side $\mathbf{v}$ is only multiplied by the ordinary number $\lambda$. For an eigenvector the two are the same.

```py run
import numpy as np
A = np.array([[2, 1],
              [1, 2]])
values, vectors = np.linalg.eig(A)
print("eigenvalues:", values)
v = vectors[:, 0]
print("eigenvector:", v.round(3))
print("A times v:  ", (A @ v).round(3))
```

NumPy puts the eigenvectors into the columns of a matrix. This one is $[0.707, 0.707]$, which points diagonally up to the right, and the matrix makes it three times longer. (The newest versions of NumPy write the numbers as `3.+0.j` and so on. The part with the `j` is zero here, so you can ignore it.)

## What happens if you do it again and again

Eigenvectors become interesting when the same matrix is applied many times. Take any arrow and write it as a mixture of the eigenvectors. Each time the matrix is applied, every part is multiplied by its own eigenvalue. After ten steps a part with the eigenvalue 3 has grown by $3^{10}$, which is about 59,000. A part with the eigenvalue 1 is as long as before, and a part with the eigenvalue 0.5 has almost vanished. In the end only the part with the largest eigenvalue can be seen.

This explains how the first version of Google put web pages in order. Imagine somebody who clicks on links at random for ever. The matrix says how likely they are to go from each page to each other page. If you apply it many times, the result settles down, and it tells you how much of the time the person spends on each page. A page is important if many important pages link to it. This is an eigenvector with the eigenvalue 1, and the method was named ==PageRank==, after Larry Page.

```py run
import numpy as np
# column j says where a visitor of page j goes next
links = np.array([[0,   0,   1, 0.5],
                  [1/3, 0,   0, 0  ],
                  [1/3, 0.5, 0, 0.5],
                  [1/3, 0.5, 0, 0  ]])
visitors = np.array([0.25, 0.25, 0.25, 0.25])
for step in range(50):
    visitors = links @ visitors
print(visitors.round(3))
print((links @ visitors).round(3), "after one more step")
```

The same thought explains a problem with deep neural networks. A signal that passes through a hundred layers is multiplied by a hundred matrices. If they stretch it a little each time, it explodes, and if they shrink it a little each time, it vanishes. We will deal with this in [[healthy-training]].

A special case that you will meet often is the symmetric matrix, which is the same when you swap rows and columns. Its eigenvectors always stand at right angles to each other, and its eigenvalues are ordinary real numbers. You can check this in the figure above, because the matrix there is symmetric. Other matrices can be less friendly. One that turns everything by 30 degrees has no direction that stays the same.

## Any table can be taken apart

Eigenvectors only exist for square matrices. Most tables are not square. Think of a thousand people and fifty films. There is a more general result that works for every table without exception, and it is called the ==singular value decomposition==, or SVD. It says that whatever a matrix does, it can be done in three simple steps: turn, stretch along the axes, and turn again.

$$A = U \, \Sigma \, V^\top$$

::: fig threesteps
A matrix turns a circle into an ellipse. The SVD shows that it happens in three steps, and two of them are only turns.
:::

$V^\top$ and $U$ are the two turns (a mirroring may be included). $\Sigma$, the capital Greek S, is diagonal and does the stretching. The numbers on its diagonal are called ==singular values==. They are never negative, and they are written in order from large to small.

## A sum of simple tables

There is another way to read the same formula, and it is the one that people use most. A table can be written as a sum of very simple tables. Each of them has rank 1, which means that it is one column times one row, as in [[solving-equations]].

$$A = \sigma_1 \mathbf{u}_1 \mathbf{v}_1^\top + \sigma_2 \mathbf{u}_2 \mathbf{v}_2^\top + \sigma_3 \mathbf{u}_3 \mathbf{v}_3^\top + \dots$$

The first piece is the best description of the table that you can give with a single column and a single row. The second piece is the best correction to that, and so on. Since the singular values become smaller and smaller, the later pieces matter less and less. If you keep the first few and throw the rest away, you get something close to the original.

A black and white picture is a table of numbers, where each number says how bright a dot is. So we can try this out and see it with our eyes.

::: fig image
A picture with 96 rows and 96 columns, put together from only a few pieces. Move the slider to add more of them.
:::

With one piece, you see little more than stripes. With about ten, you can tell what it is. With thirty, it is hard to see any difference, although we store less than two thirds of the numbers. Real photographs with thousands of rows and columns shrink much more than this.

## Finding what is behind the numbers

The pieces often have a meaning. Here is a small table with the points that six people gave to five films.

```py run
import numpy as np
np.set_printoptions(precision=1, suppress=True)
films = ["Space", "Robots", "Wedding", "Paris", "Aliens"]
R = np.array([[5, 5, 1, 1, 4],
              [4, 5, 0, 1, 5],
              [5, 4, 1, 0, 5],
              [1, 0, 5, 4, 1],
              [0, 1, 4, 5, 0],
              [3, 3, 3, 3, 3]])
U, S, Vt = np.linalg.svd(R, full_matrices=False)
print("singular values:", S)
print("direction 1:", Vt[0])
print("direction 2:", Vt[1])
R2 = (U[:, :2] * S[:2]) @ Vt[:2]
print(R2)
```

Look at the second direction. It has one sign for Space, Robots and Aliens, and the other sign for Wedding and Paris. Nobody told the computer that some films are science fiction and others are love stories. It found this by itself, because it was the best way to describe the table with few numbers. The last lines put the table together again from only two pieces, and the result is very close to the original.

Companies used this method for many years to recommend films. If a person hasn't seen a film, the table made from the first few pieces gives a good guess of how many points they would give.

## Where you will meet it again

In [[pca]] we will use the SVD to squeeze a table with many columns into a few. In [[fine-tuning]] we will change a huge matrix by adding a piece of low rank to it. When people make language models smaller, they often replace a matrix by its first few pieces. And when somebody says that a matrix is "nearly low rank", they mean that its singular values quickly become small, so that a few pieces tell almost the whole story.

::: try
How many numbers do you have to store for the first $k$ pieces of a table with $m$ rows and $n$ columns? Work it out for a picture with 1000 rows and 1500 columns and $k = 50$, and compare it with the full picture.
---
Each piece needs one column with $m$ numbers, one row with $n$ numbers, and one singular value. So $k$ pieces need $k(m + n + 1)$ numbers. Here this is $50 \cdot 2501 = 125{,}050$. The full picture has 1,500,000 numbers, so we store about a twelfth of it.
:::

::: quiz
Q. What does $A\mathbf{v} = 0.5\,\mathbf{v}$ tell you about $\mathbf{v}$?
+ The matrix makes it half as long and leaves its direction alone | Yes. It is an eigenvector, and the eigenvalue is 0.5.
- The matrix turns it by half a circle | There is no turning at all. That is what makes the arrow special.
- The matrix has no inverse | Nothing says so. For that, one of the eigenvalues would have to be zero.
Q. You apply a matrix with the eigenvalues 0.9 and 0.4 a hundred times. What happens to a typical arrow?
+ It shrinks to almost nothing | Yes. Even $0.9^{100}$ is only about 0.00003.
- It grows without limit | For that, an eigenvalue would have to be larger than 1 in size.
- It stays about the same, since 0.9 is close to 1 | A small loss, repeated a hundred times, adds up. This is why very deep networks need care.
Q. Which matrices have a singular value decomposition?
+ All of them, of any shape | Yes. That is one reason why it is used so much.
- Only square ones | That is a condition for eigenvectors. The SVD works for a table of any shape.
- Only symmetric ones | Symmetric matrices have especially nice eigenvectors, but the SVD has no such condition.
Q. You keep only the first 10 of 500 pieces of an SVD. What do you get?
+ The closest table to the original that has rank 10 | Yes. No other table of rank 10 comes nearer, and this is a famous theorem.
- The first 10 columns of the original | The pieces are not columns. Each of them covers the whole table.
- Exactly the original, with less memory | You only get exactly the original if all the other singular values are zero. Usually a little is lost.
:::
