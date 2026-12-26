---
needs: vectors
---
In the last chapter a customer went shopping, and her bill was the dot product of the amounts and the prices. If there are three customers, there are three bills, and you would do the same calculation three times. A ==matrix== lets you write all of this down at once. It is a table of numbers with rows and columns, and the rules for calculating with it are made so that many dot products happen together.

Matrices are the working material of machine learning. A dataset is a matrix, with one row for each example. A layer of a neural network is a matrix. When people say that a model has seven billion parameters, most of these numbers sit in a few hundred matrices, and when a graphics card is busy, it is almost always multiplying them.

## Rows, columns and shape

$$A = \begin{bmatrix} 2 & 1 & 3 \\ 0 & 4 & 1 \end{bmatrix}$$

This matrix has two rows and three columns, and we say that its ==shape== is 2 by 3, or $2 \times 3$. The rows are always named first. The number in row $i$ and column $j$ is written $A_{ij}$, so $A_{13}$ is 3. Mathematicians write matrices with capital letters.

If you remember one habit from this chapter, let it be this one: always know the shapes. Most mistakes in deep learning code are mistakes with shapes, and people who write them down next to each line save themselves a lot of trouble.

## A matrix times a vector

Suppose each row of a matrix is the shopping list of one customer, and the vector holds the prices. To get all the bills, take the dot product of each row with the prices.

$$\begin{bmatrix} 2 & 1 & 3 \\ 0 & 4 & 1 \end{bmatrix} \begin{bmatrix} 60 \\ 110 \\ 25 \end{bmatrix} = \begin{bmatrix} 2 \cdot 60 + 1 \cdot 110 + 3 \cdot 25 \\ 0 \cdot 60 + 4 \cdot 110 + 1 \cdot 25 \end{bmatrix} = \begin{bmatrix} 305 \\ 465 \end{bmatrix}$$

```py run
import numpy as np
A = np.array([[2, 1, 3],
              [0, 4, 1]])
prices = np.array([60, 110, 25])
print(A.shape, prices.shape)
print(A @ prices)
```

The vector must have as many entries as the matrix has columns, because each row needs a partner for every one of its numbers. What comes out has as many entries as there are rows. So a $2 \times 3$ matrix takes a vector with three numbers and gives back a vector with two.

## A machine that moves arrows

There is a second way to look at the same calculation, and it is at least as useful. A matrix takes a vector and gives back another vector, so it is a function. If you feed it with all the arrows of the plane, one after another, you can watch how it moves the whole plane.

There is a simple rule for reading what a matrix does. The first column is the place where the arrow $[1, 0]$ ends up, and the second column is the place where $[0, 1]$ ends up. Everything else follows, because every arrow is made of these two.

::: fig transform
Drag the two coloured arrows, which are the columns of the matrix, and watch what happens to the letter. Or choose one of the examples.
:::

The straight lines of the grid stay straight and stay parallel, and the starting point doesn't move. This is true for every matrix, and it is the reason why such functions are called ==linear==. A matrix can stretch, turn, mirror and slant the plane, but it can't bend it.

Please keep that in mind. If a neural network consisted only of matrices, it could never bend anything, and it could only solve very simple problems. In [[neural-networks]] we will put something between the matrices that does the bending.

## One matrix after another

Let us say that we first turn the plane with a matrix $B$, and then stretch it with a matrix $A$. A vector $\mathbf{x}$ becomes $B\mathbf{x}$, and then $A(B\mathbf{x})$. The two steps together are again a function that keeps straight lines straight, so there must be one matrix that does both at once. We call it the product $AB$.

How do we find its numbers? The first column of $AB$ is the place where $[1, 0]$ ends up after both steps. The first step takes it to the first column of $B$, and then $A$ is applied to that. The same goes for every other column. If you write this out, you get the rule that is taught at school: the number in row $i$ and column $j$ of the product is the dot product of row $i$ of $A$ with column $j$ of $B$.

::: fig matmul
Each number in the product is one row from the left matrix times one column from the right one.
:::

The rule tells you which shapes fit together. A row of $A$ and a column of $B$ must have the same length. So the number of columns of $A$ has to be equal to the number of rows of $B$.

$$(n \times m) \cdot (m \times p) = (n \times p)$$

The two inner numbers must agree and then they disappear, and the two outer ones remain.

```py run
import numpy as np
A = np.ones((2, 3))
B = np.ones((3, 5))
print((A @ B).shape)
try:
    B @ A
except ValueError as e:
    print("B @ A does not work:", str(e)[:60])
```

You see that the order matters. With ordinary numbers $3 \cdot 5$ and $5 \cdot 3$ are the same. With matrices $AB$ and $BA$ are usually different, even when both of them exist. This isn't strange if you think of what they do. Putting on your socks and then your shoes is not the same as putting on your shoes and then your socks.

What you may do is to choose where to begin, as long as you keep the order. $(AB)C$ and $A(BC)$ give the same result. One of them can be far cheaper than the other, though, and we will use this soon.

## A few matrices with names

The ==identity matrix== $I$ has ones on the diagonal from the top left to the bottom right and zeros everywhere else. It leaves every vector as it is, so it plays the part of the number 1.

A ==diagonal matrix== has numbers only on that diagonal. It stretches each direction separately and doesn't mix them.

The ==transpose== of $A$, written $A^\top$, is what you get when you swap rows and columns. The first row becomes the first column, and so on. In NumPy it is `A.T`. If you transpose a product, the order turns around: $(AB)^\top = B^\top A^\top$. A matrix that is equal to its own transpose is called symmetric. A table of distances between cities is an example, because the way from A to B is as long as the way from B to A.

## The matrix in a neural network

A layer of a neural network takes a vector $\mathbf{x}$, multiplies it by a matrix of weights $W$, and adds a vector $\mathbf{b}$.

$$\mathbf{y} = W\mathbf{x} + \mathbf{b}$$

Each row of $W$ belongs to one neuron and looks for something in the input. If the input has 784 numbers (a small picture of 28 by 28 dots) and there are 100 neurons, then $W$ has the shape $100 \times 784$. That is 78,400 numbers, and with the 100 numbers in $\mathbf{b}$ the layer has 78,500 parameters. You can count the parameters of every model in this way.

In practice, we don't send one picture at a time through the layer. We put 64 of them into a matrix $X$, one picture in each row, and multiply once. Because the examples are now rows and not columns, the matrix of weights goes to the other side and is written the other way round, $Y = XW^\top$. In code you will see `X @ W`, where the shapes are $(64 \times 784) \cdot (784 \times 100)$. Whenever a formula in a book and the code in a program seem to disagree, this is usually the reason.

## How much work is it?

To multiply an $n \times m$ matrix by an $m \times p$ matrix, you have to work out $n \cdot p$ numbers, and each of them takes $m$ multiplications and about as many additions. So the work is about $2nmp$ simple steps. For two square matrices of size 1000, that is two billion.

```py run
import time
import numpy as np

n = 60
A = np.random.rand(n, n)
B = np.random.rand(n, n)

def slow(A, B):
    C = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            for k in range(n):
                C[i][j] += A[i, k] * B[k, j]
    return np.array(C)

t0 = time.perf_counter()
C1 = slow(A, B)
t1 = time.perf_counter()
C2 = A @ B
t2 = time.perf_counter()
print("Same result:", np.allclose(C1, C2))
print("At least 100 times faster:", (t1 - t0) > 100 * (t2 - t1))
```

Both versions do the same arithmetic. The one from NumPy uses everything you read about in [[inside-the-machine]]: numbers side by side, caches, wide registers and several cores. A graphics card goes much further, and matrix multiplication is the job it is best at. That is why the whole field of deep learning has arranged itself around this one operation.

::: try
A matrix can also be used to describe a small network of friends. Put a 1 in row $i$ and column $j$ if person $i$ follows person $j$. What does the product of this matrix with itself tell you? Look at one number of the result and think about how it was calculated.

```py run
import numpy as np
names = ["Leima", "Sana", "Tomba", "Chaoba"]
F = np.array([[0, 1, 1, 0],
              [0, 0, 1, 1],
              [0, 0, 0, 1],
              [1, 0, 0, 0]])
print(F @ F)
```
---
The number in row Leima and column Chaoba is 2. It is the dot product of the row "whom does Leima follow?" and the column "who follows Chaoba?" So it counts the people who are followed by Leima and who follow Chaoba, which are Sana and Tomba. The product counts the ways to get from one person to another in two steps. $F$ multiplied three times counts the ways in three steps, and ideas like this one are used on networks with billions of people.
:::

::: quiz
Q. $A$ has the shape $4 \times 7$ and $B$ has the shape $7 \times 2$. What is the shape of $AB$?
+ $4 \times 2$ | Yes. The inner sevens agree and disappear, and the outer numbers remain.
- $7 \times 7$ | The sevens are the ones that disappear. What remains are the 4 and the 2.
- They can't be multiplied | They can, because the 7 columns of $A$ match the 7 rows of $B$. The product $BA$ would not work.
Q. What does the second column of a $2 \times 2$ matrix tell you?
+ Where the arrow $[0, 1]$ ends up | Yes. If you multiply the matrix by $[0, 1]$, you get exactly its second column.
- How far the plane is stretched upwards | It may also turn and slant. The column is a place, not only a length.
- Where the arrow $[1, 0]$ ends up | That is the first column.
Q. Why is a chain of matrices, one after another, no more powerful than a single matrix?
+ The whole chain can be multiplied together into one matrix | Yes. So a deep network needs something between the matrices that is not linear.
- Later matrices undo what the earlier ones did | They could, but in general they don't. The reason is that the product is again a matrix.
- A computer always does the last one only | All of them are applied, one after the other.
Q. A layer takes 512 numbers and gives back 2048, and it adds one extra number for each output. How many parameters does it have?
+ 1,050,624 | Yes. It is $512 \cdot 2048$ weights, which is 1,048,576, plus 2048 numbers that are added.
- 2,560 | You have added the two sizes. Every output is connected to every input, so they have to be multiplied.
- 1,048,576 | This is the number of weights. The 2048 extra numbers are missing.
:::
