---
needs: overfitting
---
A company builds a detector for credit card fraud and announces that it is right in 99.8 percent of all cases. That sounds wonderful, until you learn that only 2 payments in 1000 are fraud. A program that says "everything is fine" to every payment is right in 99.8 percent of all cases as well, and it never catches anybody.

Choosing how to measure a model is a decision about what you want. If you measure the wrong thing, you will build the wrong thing, and you will be proud of it. In this chapter you will learn the measures that people use for classification, what each of them is blind to, and how to check whether you can believe the probabilities that a model gives you.

## Four kinds of results

When a model says yes or no, there are four things that can happen. It can say yes and be right, it can say yes and be wrong, and the same goes for no. You put the numbers into a small table, which is called the ==confusion matrix==.

| | the model says fraud | the model says fine |
|---|---|---|
| it is fraud | true positive (TP) | false negative (FN) |
| it is fine | false positive (FP) | true negative (TN) |

"Positive" only means that the model said yes. A false positive is a false alarm, and a false negative is a case that was missed. The ==accuracy== is the share of all cases that were right, and it throws the two kinds of mistakes into one pot. But they are very different. A false alarm annoys a customer whose card is blocked. A missed fraud costs money. A missed illness may cost a life.

## Two better questions

There are two questions that you can ask about the "yes" cases.

If the model gives an alarm, how often is it right? This is the ==precision==.

$$\text{precision} = \frac{TP}{TP + FP}$$

Of all the real frauds, how many did the model catch? This is the ==recall==.

$$\text{recall} = \frac{TP}{TP + FN}$$

Think of a fisherman with a net. Recall asks how many of the fish in the lake he has caught. Precision asks how much of what is in the net is fish, and how much is old boots.

Each of them is easy to push to the top alone. If you give an alarm for every payment, you catch all the frauds and the recall is 100 percent, but the precision is terrible. If you give an alarm only once, when you are completely sure, the precision is 100 percent, and you have missed nearly everything. You always need to look at both.

## Moving the limit

Most models don't really say yes or no. They give a score or a probability, and we choose a limit. In the figure, each case has a score between 0 and 1. If you move the limit, you trade one kind of mistake for the other.

::: fig limit2
The green bump shows the harmless cases, and the red one shows the frauds. Everything to the right of the limit gets an alarm.
:::

Where the limit should be depends on what the mistakes cost. A test that decides whether somebody gets a second, better test should have a high recall, because a false alarm does little harm. A filter that deletes e-mails without asking should have a high precision, because losing an important message is worse than seeing some spam.

If you know the costs, you can calculate it. Suppose a missed fraud costs 500 dollars and a false alarm costs 5 dollars. Then it pays to give an alarm as soon as the probability of fraud is above about 1 percent, because $0.01 \cdot 500 = 5$. This surprises people who think that the limit must always be 50 percent.

If you must have a single number for both, there is the ==F1 score==. It is the harmonic mean of precision and recall, a kind of average that is only high when both of them are high.

$$F_1 = \frac{2 \cdot \text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}$$

With a precision of 1.0 and a recall of 0.1, the ordinary average would be 0.55. The F1 score is 0.18, and that describes this useless model much better.

## Judging a model without choosing a limit

When you compare two models, you may not want to choose a limit yet. In that case, try all limits and draw a curve.

The ==ROC curve== shows the recall on the vertical axis and the share of false alarms among the harmless cases on the horizontal axis. A model that only guesses gives a diagonal line. The better the model is, the further the curve bends towards the upper left corner. The area under the curve is called the ==AUC==, and it has a very pleasant meaning. If you pick one fraud and one harmless payment at random, the AUC is the probability that the fraud has the higher score. A value of 0.5 is guessing and 1.0 is perfect.

The ==precision-recall curve== shows precision against recall. It is the better choice when the positive cases are rare. With a million harmless payments, a false alarm rate of 1 percent looks small on the ROC curve, but it means ten thousand false alarms, and if there are only a thousand real frauds, the precision will be awful. The ROC curve hides this, and the precision-recall curve shows it.

```py run
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score,
    confusion_matrix, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
n = 20_000
X = rng.normal(size=(n, 4))
z = -6 + 1.5 * X[:, 0] + 1.2 * X[:, 1] + 0.8 * X[:, 2]
y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
print("share of frauds:", y.mean().round(4))

a, b, c, d = train_test_split(X, y, stratify=y, random_state=0)
model = LogisticRegression().fit(a, c)
p = model.predict_proba(b)[:, 1]
print("ROC AUC:          ", round(roc_auc_score(d, p), 3))
print("average precision:", round(average_precision_score(d, p), 3))
for limit in [0.5, 0.1, 0.03]:
    yes = p > limit
    print(f"limit {limit}: accuracy {(yes == d).mean():.3f}",
          f"precision {precision_score(d, yes):.2f}",
          f"recall {recall_score(d, yes):.2f}")
print(confusion_matrix(d, p > 0.1))
```

Look at this carefully. The AUC is high, and somebody could put it on a slide and be proud. With the usual limit of 0.5, the accuracy is excellent, and the model catches almost none of the frauds. With a lower limit, it becomes useful, although its accuracy goes down.

## When one kind is rare

A dataset in which one class is much rarer than the other is called ==imbalanced==. Fraud, illness and broken machines are all like this, and there are a few things that people do about it.

The first and most important one is to stop looking at the accuracy, and to choose the limit with care, as we have just done. Often this is enough.

The second is to give the rare cases more weight in the loss, so that a missed fraud hurts the model as much as fifty false alarms. In scikit-learn, this is `class_weight="balanced"`.

The third is to change the data, by leaving out some of the common cases or repeating the rare ones. There are also methods that invent new rare examples between the existing ones. The best known is called SMOTE. If you do anything like this, do it only with the training data, and never with the validation or test data, or else you will measure the model in a world that doesn't exist. And remember that all these tricks spoil the probabilities. After them, the model believes that fraud is much more common than it is.

## Can you believe the probabilities?

A weather forecaster says "70 percent chance of rain" on a hundred different days. If it rains on about 70 of them, the forecaster is honest. If it rains on only 40, she sounds more certain than she should. We ask the same of a model. If you collect all the cases for which it said 0.7, about 70 percent of them should be positive. Such a model is called ==calibrated==.

::: fig calib
For each group of predictions, the dot shows how often the thing really happened. On the diagonal, the model means what it says.
:::

You need this whenever you calculate with the probabilities, as we did with the costs above. A model can be very good at putting the cases in the right order, with a high AUC, and still give probabilities that are far off. Logistic regression is usually quite well calibrated. Large neural networks are often too sure of themselves.

This can be repaired afterwards without training again. You take a validation set and learn a small function that turns the model's numbers into honest probabilities. The simplest version for neural networks is called ==temperature scaling==. You divide all the scores by one number before the softmax, and you choose this number so that the loss on the validation set is as small as possible.

A good single number that looks at both, the order and the honesty, is the log loss that you know from training. Another is the ==Brier score==, which is the average squared difference between the probability and what happened.

## Several classes

With more than two classes, you can calculate precision and recall for each class separately, by treating it as "this one against all the others". To get one number, you can take the plain average over the classes, and this is called macro. Every class then counts the same, even if it is rare. Or you can throw all the cases together first, which is called micro, and then the common classes dominate.

Look at the confusion matrix as well. It has one row and one column for each class, and it shows you which ones the model mixes up. If it confuses 4 and 9 all the time, you know where to look.

## Measuring predictions of numbers

For regression, you know the RMSE and $R^2$ from [[linear-regression]]. The ==MAE==, or mean absolute error, is the plain average size of the error. It is easier to explain to people, and it isn't dominated by a few large errors. If the two numbers are far apart, there are some very large errors, and you should go and look at them. Percentage errors are popular in business, but be careful when the true values can be close to zero, because then the percentage explodes.

Whatever you choose, choose it before you look at the results. If you calculate fifteen measures and then report the one where your model wins, you are fooling somebody, and most of the time it is yourself.

::: try
A hospital uses a model that sends patients to a further check. A missed patient costs 10,000 (in some unit of harm), and an unnecessary check costs 200. At which probability should the model send somebody? Then use `d` and `p` from the program above, pretend that they are patients, and find the limit with the lowest total cost by trying many.

```py run
limits = np.linspace(0.001, 0.5, 200)
```
---
Checking costs 200, and not checking costs $p \cdot 10{,}000$ on average. The two are equal at $p = 0.02$.

```py run
limits = np.linspace(0.001, 0.5, 200)
costs = []
for limit in limits:
    yes = p > limit
    missed = ((d == 1) & ~yes).sum()
    needless = ((d == 0) & yes).sum()
    costs.append(missed * 10_000 + needless * 200)
best = limits[np.argmin(costs)]
print("best limit:", best.round(3))
```

It comes out close to what we calculated, because the model is well calibrated. It isn't exactly the same, because there are only about a hundred real cases in the test data.
:::

::: quiz
Q. A model gives 50 alarms, and 40 of them are real. There were 200 real cases in all. What are precision and recall?
+ Precision 0.8, recall 0.2 | Yes. 40 of 50 alarms were right, and 40 of 200 cases were found.
- Precision 0.2, recall 0.8 | You have swapped the two. Precision looks at the alarms, and recall looks at the real cases.
- Both are 0.8 | The recall compares the 40 with all the 200 real cases.
Q. You lower the limit for an alarm. What happens?
+ Recall goes up or stays the same, and precision usually goes down | Yes. You catch more, and more false alarms come with it.
- Both go up | This would need a better model. A different limit only trades one against the other.
- The AUC goes up | The AUC looks at all limits together, so it doesn't depend on the one that you choose.
Q. Only 1 in 1000 cases is positive. Which curve tells you more?
+ The precision-recall curve | Yes. It shows how many false alarms you have to live with for each real case.
- The ROC curve | It can look excellent here, because even many false alarms are a small share of the huge number of harmless cases.
- The accuracy at different limits | It would be highest for a model that never gives an alarm.
Q. Among all the cases for which a model said 0.9, only 60 percent were positive. What is this?
+ The model is badly calibrated, and too sure of itself | Yes. Its probabilities can be corrected with a validation set.
- The model has a precision of 0.9 | The precision in this group is 0.6. The 0.9 was only a promise.
- The AUC must be low | The AUC only looks at the order. It can be high even when the probabilities are wrong.
:::
