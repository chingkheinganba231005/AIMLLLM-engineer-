---
needs: three-more-models
---
You come home from a trip with two thousand photos. Nobody has told you which of them belong together, but after looking at them for a while you see it. There are the ones from the beach, the ones from the market, and the ones from the long train ride. Finding groups that nobody has named is called ==clustering==. It is a kind of unsupervised learning, because there are no right answers to learn from.

People use it to find groups of customers who behave alike, to sort news articles by topic, to find copies of the same document, and to get to know a dataset that they have never seen before.

## K-means

The most common method is very simple. Suppose you want to open three tea stalls in a town, and you want them to be close to where people live. You begin by putting the three stalls anywhere. Each person goes to the nearest one. Then you look at who comes to each stall, and you move the stall to the middle of its customers. Now some people find that another stall has become nearer, so they change. You move the stalls again. After a few rounds nobody changes any more, and you are done.

::: fig kmeans
Press the button to do one half of a round. First every point chooses the nearest centre, and then every centre moves to the middle of its points.
:::

This is ==k-means==. The $k$ is the number of groups, and each centre is called a centroid. Neither of the two steps can ever make the total distance larger, so the method always comes to rest.

```py run
import numpy as np
rng = np.random.default_rng(3)
points = np.vstack([rng.normal(c, 0.6, size=(100, 2))
                    for c in [(0, 0), (4, 1), (2, 4)]])

def kmeans(X, k, rounds=100):
    centres = X[rng.choice(len(X), k, replace=False)]
    for r in range(rounds):
        d = ((X[:, None] - centres[None]) ** 2).sum(axis=2)
        group = d.argmin(axis=1)
        new = np.array([X[group == j].mean(axis=0) for j in range(k)])
        if np.allclose(new, centres):
            break
        centres = new
    return centres, group, r

centres, group, r = kmeans(points, 3)
print("finished after", r, "rounds")
print(centres.round(2))
print(np.bincount(group))
```

It comes to rest, but not always in the best place. If two of the starting centres happen to lie in the same group, they may share it for ever, while another centre has to cover two groups alone. Press "New start" in the figure a few times, and you will see it happen. So the method is run several times from different starts, and the best result is kept. There is also a smarter way to begin, called k-means++, which places the first centres far apart from each other. scikit-learn does both for you.

## How many groups?

You have to tell the method how many groups you want, and usually you don't know. The total distance is no help by itself, because it gets smaller with every group you add. If every point has a group of its own, it is zero.

One way is to draw this total for $k = 1, 2, 3$ and so on, and to look for a bend. As long as you are splitting real groups, it falls quickly. Once you begin to cut a real group into pieces, it falls slowly. The place where the curve bends is called the elbow. Often there is no clear bend, and then this tells you something as well.

Another way is the ==silhouette score==. For each point, compare the average distance to its own group with the average distance to the nearest other group. If its own group is much closer, the score is near 1. If the point lies on the border, it is near 0.

```py run
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
for k in range(2, 7):
    m = KMeans(k, n_init=10, random_state=0).fit(points)
    print(k, "total", round(m.inertia_), " silhouette",
          round(silhouette_score(points, m.labels_), 3))
```

Both hints point to three. In real data the hints are rarely so clear, and the best number is usually the one that is useful. If the marketing department can only write four different letters, then four groups are right.

## What k-means can't do

K-means believes that groups are round and about equally large, because each point simply goes to the nearest centre. If a group is long and thin, or bent like a banana, k-means cuts it into pieces.

::: fig dbscan
Two bent groups and a few stray points. K-means cuts straight through them. DBSCAN follows the crowd.
:::

It also has to put every point somewhere, even one that is miles away from everything. And as always with distances, bring the features to the same scale first.

## Following the crowd

A method called ==DBSCAN== has quite a different idea of what a group is. A group is a region where the points stand close together. Take a point and look at its surroundings within a fixed distance. If there are enough neighbours, it is inside a crowd, and all of its neighbours belong to the same group. Then look around each of them in the same way, and so the group grows from neighbour to neighbour until it reaches the edge. Points that nobody reaches are marked as noise.

You don't have to say how many groups there are, the groups can have any shape, and strange points are left alone. In exchange, you have to choose the distance and the number of neighbours, and if one group is dense and another one is thin, no single distance fits both. A newer version named HDBSCAN tries out all distances, and it is a good first choice for messy data.

## Groups inside groups

Sometimes you want more than one level. Animals are divided into mammals, birds and fish, and the mammals are divided again. ==Hierarchical clustering== begins with every point as a group of its own. Then it joins the two groups that are closest to each other, and does this again and again until only one is left. The whole history can be drawn as a tree, and you can cut the tree at any height to get as many groups as you like. With $n$ points it has to look at all pairs, so it is only suitable for a few thousand of them.

## Belonging a little to several groups

In k-means every point belongs to one group completely. For a point halfway between two groups this isn't quite honest. A ==Gaussian mixture== describes each group with a bell curve of its own, which has a place, a width and a direction. Each point then belongs to every group with a certain probability, for example 70 percent to one and 30 percent to another.

The numbers are found in two steps that take turns, just as in k-means. With the current bell curves, calculate for each point how much it belongs to each group. With these shares, calculate new bell curves. This is called the ==EM algorithm==, which is short for "expectation and maximisation". You will find the same back and forth in many other places, whenever two things depend on each other and you know neither of them.

## Are the groups real?

A clustering method will always find groups, even in points that were thrown down completely at random. It has no way of telling you "there is nothing here". So you must check.

Look at some members of each group and try to give the group a name. If you can't say what they have in common, it is probably not a useful group. Run the method again with other random numbers, or with half of the data, and see whether the same groups come back. And if you have some other information that you didn't use, for example how much the customers bought in the following year, look at whether the groups differ in it.

Clustering is a way to get ideas. It is a poor way to prove something.

::: try
Take 300 points that are spread evenly over a square, so there are no groups at all. Run k-means with 2 to 6 groups and look at the silhouette score. How high does it get for groups that don't exist?

```py run
nothing = np.random.default_rng(0).random((300, 2))
```
---
```py run
nothing = np.random.default_rng(0).random((300, 2))
for k in range(2, 7):
    m = KMeans(k, n_init=10, random_state=0).fit(nothing)
    print(k, round(silhouette_score(nothing, m.labels_), 3))
```

It reaches about 0.4 although there is nothing to find. The real groups above had more than 0.7. It is a good idea to make such a comparison before you believe a score.
:::

::: quiz
Q. What are the two steps of k-means that take turns?
+ Each point chooses its nearest centre, and each centre moves to the middle of its points | Yes. It goes on until nobody changes any more.
- Each centre splits in two, and the worse half is removed | There are related methods that split and join groups, but plain k-means keeps the number of centres fixed.
- The features are scaled, and the distances are calculated | Scaling is something that you do once before you start.
Q. Why do people usually run k-means several times?
+ The result depends on where the centres begin | Yes. A bad start can leave two centres in one group. The best of several runs is kept.
- The first run is only for training, and the second is for testing | There are no labels, so there is no test in this sense.
- Each run finds one more group | Each run finds all $k$ groups. The runs only differ in where they begin.
Q. Your data has long bent groups and some stray points. What do you try?
+ DBSCAN or HDBSCAN | Yes. They follow dense regions of any shape and leave stray points out.
- K-means with a large $k$ | It would cut the bent groups into many small round pieces.
- Logistic regression | It needs labels, and here there are none.
Q. A clustering method has found five groups. What does this prove?
+ Nothing yet, since it would find groups in random points too | Yes. You have to check whether they are stable and whether they mean something.
- That there are five kinds of customers | The method was asked for groups, and it delivered groups. This doesn't make them real.
- That the features were chosen well | The method would have returned groups with any features.
:::
