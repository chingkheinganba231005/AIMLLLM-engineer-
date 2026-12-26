---
needs: gradient-descent, pandas
---
Suppose you have to write a program that recognises a mango in a photo. How would you begin? "It is yellow." But some are green or red. "It is round on one side." But so are many other things, and what if it is half hidden behind a banana? You could write rules for a year, and a child of three would still do better than your program.

The child never got any rules. Somebody pointed at mangoes a few times and said "mango". That is the idea of ==machine learning==. We don't write down the rules. We collect examples together with the right answers, and we let the computer find rules that fit them. In this chapter you will learn the words that everybody uses for this, and the few ideas that hold for every method in the rest of the book.

## Programs that are made from examples

In ordinary programming, you write the rules, you put in data, and answers come out. In machine learning, you put in data together with answers, and the rules come out. You can then use those rules on new data.

This is worth doing when the rules are hard to write down, as for pictures and language, or when they change all the time, as for spam, where the senders react to every filter. It isn't worth doing when you can simply write the rule. To find out whether a number is even, or to work out a tax, you should write a program. It will be right every time, and nobody has to collect any examples.

## A first example

Here is a table of fruit that somebody has weighed. Some are lemons and some are oranges. We want a rule that tells them apart by their weight alone. We will use the simplest rule there is: choose a limit, and call everything heavier than that an orange.

::: fig limit
Move the limit so that it makes as few mistakes as possible. Then press the button and see how it does with new fruit.
:::

You have just trained a model by hand. Let us give names to the parts, because you will need them every day.

The weight is a ==feature==, which means something that we know about each example. The kind of fruit is the ==label==, the answer that we want to predict. The rule with its limit is the ==model==. The limit is a ==parameter==, a number inside the model that is found from the data. A model for language has billions of parameters, but it works on the same principle. The number of mistakes is what we want to make small, and that is the ==loss==. Finding the best limit is called ==training==, and using the model on a new fruit is called ==inference==.

Look at the three things that we had to choose before we could begin. We chose what kind of rule we allow (a single limit), we chose how to measure how bad a rule is (counting mistakes), and we chose how to search for the best one (moving the slider). Every method of machine learning is a set of answers to these three questions. When you meet a new method, ask them, and you will understand it much sooner.

## The one thing that matters

It is easy to do well on the examples that you have. You could learn them by heart. What we care about is how the model does on examples that it has never seen, and this is called ==generalisation==.

A student who has memorised the answers to last year's exam gets full marks if the same exam comes again. With new questions it turns out whether he has understood anything. So a teacher who wants to know the truth uses questions that the student hasn't seen. We do the same. Before we begin, we put a part of the data aside, and we don't touch it while we are training. This part is called the ==test set==, and the rest is the ==training set==. In the figure above, the button showed you the test set.

If you remember only one rule from this whole part, let it be this one: never judge a model on the data that it was trained on. Nearly all the embarrassing stories in machine learning come from somebody who broke this rule without noticing, and in [[features-and-leakage]] you will see how easily it happens.

## The same thing in code

The package scikit-learn, which is imported under the name `sklearn`, has all the classical methods in it. They are used in the same way, as we saw in [[classes]]. You make a model, you call `fit` to train it, and you call `predict` to use it.

I will make up the data for this, so that we know the truth behind it. Oranges have a mean weight of 160 grams and lemons of 110, and they overlap a little.

```py run
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

rng = np.random.default_rng(0)
lemons = rng.normal(110, 18, size=200)
oranges = rng.normal(160, 20, size=200)
X = np.concatenate([lemons, oranges]).reshape(-1, 1)
y = np.array([0] * 200 + [1] * 200)          # 1 means orange

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y)
print(X_train.shape, X_test.shape)

model = DecisionTreeClassifier(max_depth=1)   # a single limit
model.fit(X_train, y_train)
print("limit:", model.tree_.threshold[0].round(1))
print("training:", round(model.score(X_train, y_train), 3))
print("test:    ", round(model.score(X_test, y_test), 3))
```

The features always go into a table with one row for each example and one column for each feature, which is called `X`. The labels go into a row of numbers, which is called `y`. `train_test_split` mixes everything and puts a quarter aside. The word `stratify=y` makes sure that both parts have the same share of oranges.

The model found a limit close to the middle between the two means, and it gets about nine out of ten right. It will never get all of them right, because a small orange and a large lemon can have the same weight. No method can do better than what the features allow. If you want fewer mistakes, you need another feature, such as the colour.

## Is it any good?

Nine out of ten sounds fine. But suppose that 95 percent of the fruit in a shop are oranges. Then a "model" that always says "orange" is right 95 times out of 100, and ours looks poor.

So before you are proud of a number, compare it with something very simple. This is called a ==baseline==. For categories, always guess the most common one. For numbers, always guess the average. For the sales of tomorrow, guess the sales of today. It takes five minutes, and it often turns out that a complicated model is hardly better than the baseline. It is better if you find that out before your boss does.

## The kinds of learning

What we did is called ==supervised learning==, because somebody has told us the right answers. If the answer is one of a few categories, such as lemon or orange, it is a ==classification== problem. If it is a number, such as a price, it is a ==regression== problem. The word regression has a historical reason that has nothing to do with going back, so don't try to find a meaning in it.

Sometimes there are no answers, and we only want to find order in the data, for example groups of customers who behave alike. That is ==unsupervised learning==, and we will do it in [[clustering]] and [[pca]].

There is something in between that has become very important. A language model learns from plain text, and nobody has written any answers into it. But if you hide the next word of a sentence, the text itself gives the answer. This is called ==self-supervised learning==. It is supervised learning where the labels come for free, and it is the reason why language models could be trained on a large part of the internet.

The fourth kind is ==reinforcement learning==. Here a program tries things out and gets a reward or a punishment afterwards, as when you train a dog. Programs have learned chess and Go in this way, and we will need it in [[preferences]].

## What a project looks like

People who read about machine learning think that it is about models. People who do it for a living will tell you that the model is the short part. A project usually goes like this.

1. Find out what the problem really is, and what somebody will do with the prediction. If nothing would change because of it, stop here.
2. Decide how you will measure success, and find out how well things are going without any model.
3. Collect the data, look at it for a long time, and clean it.
4. Put a test set aside.
5. Build the simplest thing that could work, and measure it.
6. Look at the mistakes one by one, and ask what the model would have needed to get them right. This tells you what to do next.
7. Repeat until it is good enough, or until you see that it won't be.
8. Put it to use, and keep watching it, because the world changes.

Step 6 is the one that beginners skip and experienced people love. An hour with the hundred worst mistakes of your model teaches you more than a week of trying out settings.

::: try
Add a second feature to the fruit example. Give each fruit a colour value, where lemons have a mean of 0.3 and oranges a mean of 0.7, both with a standard deviation of 0.15. Use `np.column_stack` to put the weight and the colour side by side, and train a tree with `max_depth=2`. How much better does it get?

```py run
rng = np.random.default_rng(1)
colour = np.concatenate([rng.normal(0.3, 0.15, 200),
                         rng.normal(0.7, 0.15, 200)])
```
---
```py run
rng = np.random.default_rng(1)
colour = np.concatenate([rng.normal(0.3, 0.15, 200),
                         rng.normal(0.7, 0.15, 200)])
X2 = np.column_stack([X[:, 0], colour])
a, b, c, d = train_test_split(X2, y, test_size=0.25,
                              random_state=0, stratify=y)
model = DecisionTreeClassifier(max_depth=2, random_state=0)
model.fit(a, c)
print("training:", round(model.score(a, c), 3))
print("test:    ", round(model.score(b, d), 3))
```

The model now gets 97 percent of the new fruit right, where it was 88 percent before. A useful feature often helps more than a better method.
:::

::: quiz
Q. What is the difference between a feature and a label?
+ A feature is something we know about an example, and the label is what we want to predict | Yes. For a flat, the size is a feature, and the price could be the label.
- A feature is a number, and a label is a word | Both can be numbers or words.
- Features are used in training, and labels only in testing | Labels are needed in both. In training they show the model the right answer.
Q. Why do we need a test set?
+ To find out how the model does on examples that it hasn't seen | Yes. On the training examples even a model that has learned everything by heart looks perfect.
- To have more data for training | It is the other way round. We give up some training data to get an honest answer.
- To make the training faster | The training may be a little faster with less data, but that isn't the purpose.
Q. A model predicts whether a customer will leave, and it is right in 92 percent of the cases. What should you ask first?
+ How many customers leave at all | Yes. If only 8 percent leave, then a program that always says "stays" is just as good.
- Which method was used | The method doesn't tell you whether the result is good.
- How long the training took | This may matter later. First you have to know whether the model does anything useful.
Q. A model learns from millions of sentences by guessing a hidden word. What kind of learning is this?
+ Self-supervised learning | Yes. The text itself holds the right answers, so nobody has to write labels.
- Unsupervised learning | There is a right answer for every guess, so it isn't quite that.
- Reinforcement learning | There the program tries out actions and gets rewards. Here it is told the right word directly.
:::
