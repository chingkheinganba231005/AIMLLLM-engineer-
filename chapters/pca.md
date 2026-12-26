---
needs: eigenvectors-and-svd, clustering
---
Hold your hand in front of a lamp and look at its shadow on the wall. The hand has three dimensions, and the shadow has two. If you hold the hand flat, you can see all five fingers. If you turn it sideways, the shadow is only a thin stripe, and nobody could tell what it is. So a shadow always loses something, but if you choose the direction well, it keeps what matters.

A table with a hundred columns is a cloud of points in a hundred dimensions. We would like to look at it, but we can only see two. In this chapter we look for the direction of the lamp that gives the best shadow.

## The direction with the most to tell

Here is a cloud of points in two dimensions, and we want to describe every point with only one number. We draw a line through the middle and let each point fall onto it at a right angle. This is the projection that you know from [[vectors]].

::: fig turn
Turn the line, and watch how far the amber shadows are spread out and how long the red lines are.
:::

If the shadows are spread far apart, we can still tell the points from each other. If they all fall onto nearly the same spot, we have lost almost everything. So we want the direction in which the shadows are spread as widely as possible, which means the direction with the largest variance.

You can also look at the red lines. They are what gets lost. It turns out that the direction with the widest shadows is also the one with the shortest red lines, because by the rule of Pythagoras the two together always give the same sum.

This method is called ==principal component analysis==, or PCA. The best direction is the first ==principal component==. The second one is the best direction among those that stand at a right angle to the first, and so on.

## How to find it

You don't have to turn the line by hand. First move the cloud so that its middle is at zero. Then calculate the ==covariance matrix==, which says for every pair of columns how much they go up and down together.

$$C = \frac{1}{n} X^\top X$$

This matrix is symmetric, and its eigenvectors are exactly the directions that we are looking for. The eigenvalue tells you how much variance lies in each direction. We met eigenvectors as the directions that a matrix leaves alone, and here they are the natural axes of the cloud.

In practice people take the SVD of $X$ directly, because it is more exact and gives the same result. The rows of $V^\top$ are the directions.

```py run
import numpy as np
rng = np.random.default_rng(0)
height = rng.normal(165, 8, 300)
weight = 0.9 * (height - 165) + 62 + rng.normal(0, 5, 300)
arm = 0.42 * height + rng.normal(0, 1.5, 300)
X = np.column_stack([height, weight, arm])

Z = (X - X.mean(axis=0)) / X.std(axis=0)
U, S, Vt = np.linalg.svd(Z, full_matrices=False)
print("share of the variance:", (S ** 2 / (S ** 2).sum()).round(3))
print("first direction:", Vt[0].round(2))
small = Z @ Vt[:1].T
print(small.shape)
```

Three measurements of the body all say more or less the same thing, namely how large the person is. The first direction puts them together with nearly equal weights. (The minus signs don't matter, because a direction and its opposite describe the same line.) This one number holds most of what the three columns had to say.

Bring the columns to the same scale first, unless they have the same unit already. Otherwise the column with the largest numbers will always win.

## Looking at many dimensions

The pictures of handwritten digits have 64 numbers each. We can't look at a cloud in 64 dimensions, so we project it onto the first two components. Nobody told the method which digit is which. I have added the colours afterwards.

::: fig digits
420 handwritten digits, each squeezed from 64 numbers into two. Choose a digit to see where it lies.
:::

You can see that the zeros keep to themselves, and so do the fours and the sixes. Others lie on top of each other. These two directions hold only about 29 percent of the variance, so much is lost, and still the picture shows us that there is order in the data. This is one of the first things to do with a new dataset.

## How many do you need?

Each component explains a part of the variance, and the parts get smaller and smaller. Add them up from the beginning, and stop when you have enough, for example 90 or 95 percent. For the digits, 20 components hold 89 percent and 30 hold 96 percent.

::: fig rebuild
Digits that were put together again from a few components. Move the slider and see how many are needed until you can read them.
:::

Going back from the few numbers to the full picture is easy. Multiply each component by its number, add them up, and add the average picture. This is the same as keeping the first pieces of the SVD in [[eigenvectors-and-svd]].

## What people use it for

One use is to look at data, as we just did. Another is to make other methods faster and better. If you have 2000 columns that mostly repeat each other, k-means or kNN will work much better on the first 50 components, because the curse of dimensionality is much weaker there.

A third use is to remove noise. The noise is spread over all the directions, while the real structure sits in the first few. If you drop the last ones, you drop mostly noise.

There is a price. A component is a mixture of all the columns, so it is hard to say what it means. If you need to explain your model to somebody, this is a real disadvantage.

You must also remember that PCA only looks at the variance. It knows nothing about what you want to predict. A direction with little variance may be the very one that separates the ill from the healthy, and PCA would throw it away. And it can only find flat directions. If the data lies on a curved surface, like a rolled-up sheet of paper, no flat shadow will unroll it.

## Methods that bend

There are newer methods that are made only for drawing pictures of data with many dimensions. The best known are ==t-SNE== and ==UMAP==. They don't look for directions. They try to place the points on a sheet of paper so that points which were neighbours before are neighbours again. The pictures are often beautiful, with clearly separated islands.

You need to be careful when you read them. The distance between two islands usually means nothing. Neither does the size of an island. With other settings, the same data can look quite different, and sometimes islands appear where there are none. Use them to get ideas, and don't draw conclusions from them alone. Since they give you no simple formula for new points, they are also not a good step in the preparation for another model.

In deep learning you will meet the same wish again, to describe a complicated thing with a few good numbers. There a neural network learns how to do it, and it can bend as much as it needs to. The vectors that it finds are called embeddings, and all of part 5 depends on them.

::: try
Use PCA to squeeze the digits into 2, 10, 20 and 40 numbers, and measure how well kNN with $k = 5$ works on each of them. Put both steps into a pipeline so that nothing leaks.

```py run
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
X, y = load_digits(return_X_y=True)
```
---
```py run
for k in [2, 10, 20, 40]:
    model = make_pipeline(PCA(k), KNeighborsClassifier(5))
    print(k, cross_val_score(model, X, y, cv=5).mean().round(3))
```

With 20 numbers it is as good as with all 64.
:::

::: quiz
Q. Which direction does PCA choose first?
+ The one in which the points are spread out the most | Yes. That is also the one where the least is lost in the projection.
- The one that separates the classes best | PCA never sees the classes. It is an unsupervised method.
- The first column of the table | The components are mixtures of all the columns.
Q. One column is in millimetres and all the others are in metres. What happens if you don't scale them?
+ The first component will be almost the same as the column in millimetres | Yes. Its numbers are a thousand times larger, and so is its variance times a million.
- Nothing, because PCA finds the units by itself | It only sees numbers.
- The column in millimetres will be ignored | It is the other way round. It drowns out all the others.
Q. The first 5 of 100 components explain 95 percent of the variance. What does this tell you?
+ The 100 columns repeat each other a lot | Yes. Five numbers are enough to describe each row quite well.
- 95 of the columns can be deleted | The components are mixtures. All the columns may have a part in each of them.
- A model built on 5 components will be 95 percent accurate | The variance says nothing about how well you can predict something.
Q. In a t-SNE picture, two groups are very far from each other. What can you conclude?
+ Very little about how different they really are | Yes. The method cares about neighbours, and the distances between islands mostly have no meaning.
- They are the two most different groups in the data | This would be a tempting mistake. Check it in the original data.
- PCA would show the same distance | PCA keeps large distances better, but the two pictures often look quite different.
:::
