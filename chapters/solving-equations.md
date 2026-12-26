---
needs: matrices
---
Two friends sit in a café. One table pays 11 dollars for two coffees and one cake. The next table pays 13 dollars for one coffee and three cakes. What does a coffee cost, and what does a cake cost?

You can solve this riddle with a pencil. The interesting thing is that many large problems have the same form: a matrix, a vector that we know, and a vector that we are looking for. In this chapter you will learn when such a problem has an answer, what to do when it has none, and what it means when people say that a matrix has "low rank". These words come back when we adapt large language models in [[fine-tuning]].

## Two lines that cross

Let $x$ be the price of a coffee and $y$ the price of a cake. Then the two tables tell us

$$\begin{aligned} 2x + y &= 11 \\ x + 3y &= 13 \end{aligned}$$

All the pairs of prices that fit the first bill lie on a straight line. All the pairs that fit the second bill lie on another line. The pair that fits both is the point where the two lines cross.

::: fig cross
Each bill is a line. Change the second bill and see where the lines meet, and find a case where they don't.
:::

Most of the time two lines cross in one point. But they can also be parallel, and then there is no answer, because the two bills contradict each other. And they can lie on top of each other. That happens if the second bill says $4x + 2y = 22$, which is the first bill written twice. It tells us nothing new, and there are infinitely many answers.

These are the three cases for every such problem, however large it is: one answer, no answer, or infinitely many.

## Solving by hand, and by computer

The method that everybody learns is to get rid of one of the unknowns. Take the second equation twice, which gives $2x + 6y = 26$. Now subtract the first one from it. The $x$ disappears, and $5y = 15$ remains, so a cake costs 3. Put this into the first equation, and you find that a coffee costs 4.

This is called ==elimination==, and a computer does it in the same way with a thousand unknowns, one after the other. It takes about $n^3$ steps.

With a matrix, the whole problem is written in one short line.

$$\begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} 11 \\ 13 \end{bmatrix} \qquad \text{or} \qquad A\mathbf{x} = \mathbf{b}$$

```py run
import numpy as np
A = np.array([[2, 1],
              [1, 3]])
b = np.array([11, 13])
print(np.linalg.solve(A, b))
```

## Undoing a matrix

If $A$ is a machine that moves arrows, then $A\mathbf{x} = \mathbf{b}$ asks: which arrow was moved to $\mathbf{b}$? To answer that, we would like to run the machine backwards. The matrix that does this is called the ==inverse== and is written $A^{-1}$. If you apply $A$ and then $A^{-1}$, everything is back where it was, so $A^{-1}A = I$.

With the inverse, the answer is $\mathbf{x} = A^{-1}\mathbf{b}$. This is nice for writing formulas. In a program you should still use `solve` and not calculate the inverse, because `solve` is faster and makes smaller rounding errors.

## When there is no way back

In the last chapter there was an example called "Squash", which pressed the whole plane onto one line. After that, many different arrows lie on the same spot, and nobody can tell where each of them came from. Such a matrix has no inverse.

How can you recognise it? Look at the small square between the arrows $[1, 0]$ and $[0, 1]$. It has the area 1. The matrix turns it into a slanted box, and the area of that box is called the ==determinant== of the matrix.

::: fig area
Drag the two columns. The shaded area is the determinant. When the arrows lie on one line, the area is zero, and the matrix can't be undone.
:::

$$\det \begin{bmatrix} a & b \\ c & d \end{bmatrix} = ad - bc$$

A determinant of 3 means that every area becomes three times larger. A negative determinant means that the plane was also turned over, like a sheet of paper that you now see from behind. A determinant of zero means that everything was squashed flat, and there is no way back.

## Rank, or how much is really there

Look at this table of food values. For each meal it lists the protein, the fat, and the sum of the two.

$$\begin{bmatrix} 10 & 5 & 15 \\ 20 & 3 & 23 \\ 7 & 9 & 16 \end{bmatrix}$$

There are three columns, but the third one tells us nothing that we didn't know already, because it is the first plus the second. The number of columns that really say something new is called the ==rank== of the matrix. Here the rank is 2.

In the picture with arrows, the rank is the number of dimensions that are left after the matrix has done its work. A $3 \times 3$ matrix with rank 2 presses all of space onto a flat sheet, and one with rank 1 presses it onto a line.

```py run
import numpy as np
A = np.array([[10, 5, 15],
              [20, 3, 23],
              [7, 9, 16]])
print(np.linalg.matrix_rank(A))

u = np.array([[1], [2], [3], [4]])
v = np.array([[5, 0, 1, 2, 7]])
print(u @ v)
print("rank", np.linalg.matrix_rank(u @ v))
```

The second example is worth a closer look. A column with four numbers times a row with five numbers gives a table of twenty. Every row of this table is a multiple of the same row, so the rank is 1. The interesting part is that we only had to store nine numbers in order to describe twenty.

For a large matrix the saving is enormous. A matrix of 4,000 by 4,000 has 16 million numbers. If its rank is only 8, it can be written as a $4000 \times 8$ matrix times an $8 \times 4000$ matrix, and those two together have 64,000 numbers. This is the whole idea behind a method called LoRA, which lets people adapt a large language model on a single graphics card.

## Too many equations

In real life there are usually many more equations than unknowns, and they contradict each other a little. Suppose that you write down the size and the price of a hundred flats, and you believe that the price is $a \cdot \text{size} + b$. You have two unknowns and a hundred equations, and no line goes through all the points, because flats differ in many other ways.

There is no exact answer, so we look for the best one. We choose $a$ and $b$ so that the errors are as small as possible, and by this we mean that the sum of the squared errors is as small as possible. This is called ==least squares==.

```py run
import numpy as np
size = np.array([30, 45, 52, 60, 80])
price = np.array([3.1, 4.4, 5.6, 6.1, 8.3])

A = np.column_stack([size, np.ones(5)])
print(A)
(a, b), *_ = np.linalg.lstsq(A, price, rcond=None)
print(f"price = {a:.3f} * size + {b:.3f}")
```

There is a nice picture for it. All the vectors that $A$ can produce form a flat sheet inside a larger space. The vector $\mathbf{b}$ of real prices floats somewhere above this sheet. The best we can do is to take the point of the sheet that is nearest to $\mathbf{b}$, and that is its shadow, just as in [[vectors]]. The line from the shadow up to $\mathbf{b}$ stands at a right angle to the sheet, and this condition can be written as

$$A^\top A \, \mathbf{x} = A^\top \mathbf{b}$$

These are called the normal equations. The matrix $A^\top A$ is square and small, two by two in our example, and so the problem can be solved like the one with the coffee. We will come back to this in [[linear-regression]], where we will find the same line in quite another way.

## Answers that you should not trust

Sometimes a problem has an answer, but a tiny change in the numbers changes it completely. This happens when two lines are almost parallel. If you move one of them by a hair, the crossing point jumps far away.

```py run
import numpy as np
A = np.array([[1.00, 1.00],
              [1.00, 1.01]])
print(np.linalg.solve(A, [2.00, 2.01]))
print(np.linalg.solve(A, [2.00, 2.03]))
print("condition number:", round(np.linalg.cond(A)))
```

The two problems differ by 0.02 in one number, and the answers have nothing to do with each other. Such a matrix is called ill-conditioned, and the ==condition number== tells you how bad it is. A value of 400 means that an error in the input can grow by a factor of 400. In data this happens when two columns say nearly the same thing, for example the height in centimetres and the height in inches. The model then can't decide which of them deserves the credit, and it may give one of them a huge positive weight and the other a huge negative one. In [[overfitting]] we will meet a simple cure.

::: quiz
Q. Two equations with two unknowns have no solution. How do their lines lie?
+ They are parallel and never meet | Yes. The two equations contradict each other, so no pair of numbers fits both.
- They lie on top of each other | Then every point of the line would fit both, and there would be infinitely many solutions.
- They cross at a right angle | Any crossing gives one solution, whatever the angle.
Q. The determinant of a matrix is zero. What does this mean?
+ It presses everything flat, and it can't be undone | Yes. Different arrows end up on the same spot, so nobody can say where they came from.
- All the numbers in the matrix are zero | There are many matrices without a single zero whose determinant is zero, for example one with two equal columns.
- The matrix leaves every arrow as it is | That is the identity matrix, and its determinant is 1.
Q. A table has 50 columns, but its rank is 3. What can you conclude?
+ Three columns are enough to build all the others | Yes. The table looks big, but there are only three independent pieces of information in each row.
- 47 of the columns are filled with zeros | They may be full of numbers. They just say nothing new, because they are combinations of the others.
- The table has only 3 rows | It could have a million rows and still have rank 3.
Q. Why do we use least squares?
+ There are more equations than unknowns, and no answer fits all of them | Yes. So we take the answer whose squared errors have the smallest sum.
- It gives the exact answer to every system | It gives the nearest thing to an answer when no exact one exists.
- It is the only method that a computer can use | A computer can solve ordinary systems by elimination. Least squares is for those without an exact solution.
:::
