---
needs: overfitting, information
---
There is a game in which one person thinks of an animal, and the others find out what it is by asking questions that can be answered with yes or no. "Does it live in water?" "Can it fly?" "Is it larger than a dog?" A good player doesn't start with "Is it a hedgehog?" She asks questions that cut the possibilities in half.

A decision tree plays this game with data. It looks for good questions, asks them one after another, and at the end it gives an answer. It is the easiest model to explain to other people, because you can print it on a sheet of paper and follow it with your finger. A single tree is rather weak. But if you let hundreds of them work together, you get some of the strongest methods that exist for data in tables.

## Growing a tree

Here is the plan. Take all the training examples. Look at every feature and at every possible limit, and find the question that separates the classes best. Split the examples into two groups with this question. Then do the same with each group, and go on until the groups are pure or too small.

::: fig grow
Each step adds the best next question. The areas show what the tree would answer for a point that lies there.
:::

You see that every border runs straight up or straight across. This is because each question looks at only one feature. By asking several questions one after another, the tree can build up quite complicated shapes, like a child with wooden blocks.

What does "best" mean? We want both groups to be as pure as possible after the split. You know a measure for this from [[information]]. It is the entropy, which is zero when a group contains only one class, and largest when the classes are evenly mixed. The question that lowers the entropy most is the best one, and the amount by which it falls is called the ==information gain==.

scikit-learn uses a measure that is a little quicker to calculate, the ==Gini impurity==.

$$G = 1 - \sum_k p_k^2$$

Here $p_k$ is the share of class $k$ in the group. The value is the probability that two examples, drawn at random from the group, belong to different classes. In practice the two measures give nearly the same trees.

```py run
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

iris = load_iris()
a, b, c, d = train_test_split(iris.data, iris.target,
                              random_state=0, stratify=iris.target)
tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(a, c)
print(export_text(tree, feature_names=["sepal length", "sepal width",
                                       "petal length", "petal width"]))
print("test accuracy:", round(tree.score(b, d), 3))
```

This is a famous small dataset about three kinds of iris flowers. With two questions about the petals, the tree gets almost all of them right, and you could teach the rule to a child.

## Numbers in the leaves

A tree can also predict numbers. Each leaf then gives the average of the training examples that ended up in it, and the best question is the one that makes the squared errors smallest. The result is a function with steps, like a staircase. A tree can never predict a value that is larger than the largest one it has seen, because it only takes averages. So it is no good at continuing a trend into the future.

## A tree that knows too much

If you let a tree grow until every leaf is pure, it will be right on every single training example. It has learned them by heart, including the noise. This is overfitting in its purest form. You can hold a tree back by limiting its depth, or by asking for a minimum number of examples in each leaf.

::: fig depth
The same points, with trees of different depth. The deep tree builds little islands around single points.
:::

There is a second weakness. A tree is nervous. If you change a few examples, the first question may come out differently, and then everything below it changes too. In the words of [[overfitting]], a deep tree has little bias and a lot of variance. And we know what helps against variance: taking an average.

## Asking a crowd

In 1906, at a country fair in England, 800 people guessed the weight of an ox. Hardly anybody was right. But the average of all the guesses was off by less than one percent. Some people guessed too high and others too low, and the errors cancelled.

This works only if the people make different errors. If all of them had listened to the same butcher, the average would be as wrong as the butcher. So if we want an average of many trees, we have to make sure that the trees are different.

A ==random forest== does this in two ways. First, each tree gets its own training set, which is made with the bootstrap from [[statistics]]: draw as many examples as there are, with replacement. Some appear twice, and about a third are left out. This is called ==bagging==. Secondly, at each split the tree may only look at a few features, chosen at random. Otherwise all the trees would begin with the same strong feature, and they would look alike.

The trees are grown deep, so that each one has little bias. Then they vote, or for numbers we take the average. The nervousness of the single trees cancels out, and what they agree on remains.

```py run
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
print(X.shape)
one = DecisionTreeClassifier(random_state=0)
many = RandomForestClassifier(n_estimators=200, random_state=0)
for name, model in [("one tree ", one), ("200 trees", many)]:
    s = cross_val_score(model, X, y, cv=5)
    print(name, s.mean().round(3), "between", s.min().round(3),
          "and", s.max().round(3))
```

The forest makes less than half as many mistakes as the single tree, and it needed no extra thought from us.

::: fig forest
The average of many nervous trees. Add trees and watch the jagged border become smooth.
:::

More trees never lead to overfitting. After a few hundred, the result just stops changing. So the number of trees isn't something that you have to tune carefully. Use as many as you have patience for.

There is a nice extra. Each tree has left out about a third of the examples, and we can test it on those. If you put these results together, you get an honest estimate of the error without a separate validation set. It is called the ==out-of-bag error==, and you get it with `oob_score=True`.

## Which features matter?

People always want to know what a model pays attention to. A forest can tell you how much each feature has helped to make the groups purer, and scikit-learn stores this as `feature_importances_`. Be a little careful with it. It favours features with many different values, and if two features say nearly the same thing, they share the credit and both look unimportant.

A more honest way is to take the validation data, mix up the values of one column at random, and see how much worse the model gets. If nothing changes, the model didn't need this column. This is called ==permutation importance==.

```py run
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

names = load_breast_cancer().feature_names
a, b, c, d = train_test_split(X, y, random_state=0)
forest = RandomForestClassifier(200, random_state=0).fit(a, c)
r = permutation_importance(forest, b, d, n_repeats=10, random_state=0)
for i in np.argsort(-r.importances_mean)[:4]:
    print(f"{names[i]:22} {r.importances_mean[i]:.3f}")
```

Remember that importance is not the same as cause. A model may rely on a feature that only happens to go along with the real reason.

## When to use a forest

A random forest works well with hardly any preparation. You don't have to scale the features, it isn't upset by strange values, it finds curves and interactions by itself, and its default settings are usually fine. It is a very good second model, after a simple linear one. If the forest isn't much better than the linear model, you have learned that the relationship is simple. If it is much better, there are curves or interactions in the data that you should look for.

Its weaknesses are that it takes a lot of memory, that it is slow when you need an answer in a thousandth of a second, and that it can't extend a trend beyond what it has seen. For pictures, sound and text, neural networks are far better.

::: try
Work out the Gini impurity by hand. A group has 6 red and 4 blue examples. A question splits it into one group with 5 red and 0 blue, and another with 1 red and 4 blue. What is the impurity before, and what is the average after the split, if each group counts by its size?
---
Before the split it is $1 - 0.6^2 - 0.4^2 = 0.48$. The first group is pure, so its impurity is 0. The second one has $1 - 0.2^2 - 0.8^2 = 0.32$. Both groups have five examples, so the average is $0.5 \cdot 0 + 0.5 \cdot 0.32 = 0.16$. The question has lowered the impurity by 0.32, which is a very good question.
:::

::: quiz
Q. How does a tree choose its next question?
+ It tries every feature and every limit, and takes the split that makes the groups purest | Yes. It does this for one split at a time and never goes back to change an earlier one.
- It asks about the features in the order of the columns | The order of the columns plays no part. The best split wins.
- It asks at random | A random forest limits the choice at random, but among the features that are left, it still takes the best one.
Q. A tree without any limit on its depth gets 100 percent on the training data. What do you expect on new data?
+ Clearly less than that, because it has learned the noise as well | Yes. A perfect training score from a deep tree tells you nothing.
- About 100 percent | Only if there is no noise at all and the new examples are very much like the old ones.
- About 50 percent, because it only learned by heart | It is usually much better than guessing. It just doesn't reach the training score.
Q. Why does a random forest let each split look at only a few features?
+ So that the trees become different from each other | Yes. An average only helps if the members make different mistakes.
- So that the training is faster | It is faster, and that is welcome, but the main reason is variety.
- Because most of the features are useless | It does this even if all of them are useful.
Q. What happens if you use 2000 trees in place of 200?
+ Little changes, except that it takes longer | Yes. The average has settled down, and more trees don't cause overfitting.
- The forest overfits | More depth can lead to overfitting. More trees don't.
- The accuracy gets ten times better | The gain gets smaller and smaller after the first hundred or so.
:::
