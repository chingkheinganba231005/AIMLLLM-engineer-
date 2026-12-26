---
needs: metrics, pandas
---
In competitions, the winners usually don't have a better method than the others. They have better features. And in companies, the models that fail most painfully are usually not the ones with a poor method. They are the ones that looked brilliant in the test, because some piece of the answer had slipped into the features. This chapter is about both: how to turn raw data into something a model can use, and how not to cheat by accident.

## Bringing numbers to the same scale

One column holds the age, from 0 to 100, and another holds the income, from 0 to 200,000. For a method that measures distances, a difference of 50 dollars would count as much as a difference of 50 years. Gradient descent suffers as well, because the valley becomes long and narrow. So we usually standardise: subtract the mean and divide by the standard deviation. After that, every column has the mean 0 and the spread 1.

::: fig scale
The same points before and after standardising. The circle shows which points count as near to the red one.
:::

Methods that are built on trees, which come in the next two chapters, don't need this, because they only ask whether a value is above or below some limit.

If a column has a long tail, such as income or the number of visitors, take the logarithm first. Then the step from 1,000 to 2,000 is as large as the step from 100,000 to 200,000, and that is usually closer to what the numbers mean.

## Categories

A model can only calculate with numbers, so words must be turned into numbers. If there are few different values, make one column for each, with a 1 in the right place and zeros elsewhere. This is one-hot encoding, and you know it already.

If the categories have a natural order, like small, medium and large, you can use 1, 2 and 3. If they don't have one, never do this, because the model will take the order seriously.

What if there are thousands of categories, such as postcodes? Thousands of columns, most of them zero, are awkward. One possibility is to replace each category by the average of the target in it, for example each postcode by the average price of a flat there. This is called ==target encoding==, and it works well, but it is dangerous. The price of this very flat is part of the average, so the answer has slipped into the feature. You must calculate the average without the row itself, or from another fold of the data. We will come to this danger in a moment. Another possibility is to let a neural network learn a small vector for each category, and that is what we will do with words in [[embeddings-and-position]].

## Times, texts and gaps

From a date you can make the day of the week, the month, whether it is a holiday, and how many days have passed since something happened. Hours have a small trap. The hours 23 and 0 lie next to each other, but the numbers are far apart. You can put the hour on a circle and use its two coordinates, $\sin(2\pi h/24)$ and $\cos(2\pi h/24)$.

From a text you can make a long row of counts, one for each word in the dictionary. Common words like "the" say little, so people divide the count by how many texts contain the word. This is called ==TF-IDF==, which is short for "term frequency, inverse document frequency". It is simple and old, and for many tasks it is still surprisingly hard to beat.

For missing values, fill in something typical, and add a column that says that the value was missing, as we did in [[pandas]].

The best features come from knowing the subject. For a bank, the debt alone says little and the income alone says little, but the debt divided by the income says a lot. A model could find this out by itself with enough data. It is much easier if you tell it. So talk to the people who have worked with these things for twenty years, and ask them what they look at.

## When the answer slips in

A hospital trained a model to recognise pneumonia in X-ray pictures. It was excellent on the test set and useless in another hospital. When people looked into it, they found that the model had learned to recognise which machine had taken the picture. The portable machine was used for patients who were too ill to get up, and those had pneumonia more often. The model had not learned anything about lungs.

This is one example of ==data leakage==. Something in the features gives away the answer, in a way that won't be available when the model is really used. The model looks wonderful in the test and fails in the world. It is the most expensive mistake in machine learning, because you only discover it at the end. It comes in a few typical forms.

The first form is a feature from the future. You want to predict which customers will cancel, and one of the columns is "date of last invoice". For customers who have left, this date is always long ago. The model finds that out at once. For every feature, ask yourself: at the moment when I need the prediction, would I already know this value?

The second form is that the same thing appears on both sides of the split. If one patient has ten pictures, and seven are in the training set and three in the test set, the model may recognise the patient and not the disease. All the data of one person has to go to the same side. In scikit-learn, `GroupKFold` does this. The same is true for copies of the same document, or for photos that were taken a second apart.

The third form concerns time. If you predict the sales of tomorrow and mix all the days before you split them, the model is trained on Wednesday and tested on Tuesday. In reality it can only know the past. With data that has an order in time, train on the earlier part and test on the later part.

::: fig timesplit
Each row is one round of checking. With data that has an order in time, the check always comes after the training.
:::

The fourth form is the most hidden one, and it happens to careful people. They prepare the data before they split it. They subtract the mean of all rows, fill the gaps with the median of all rows, or choose the best features by looking at all rows. Each of these steps has seen the test data. With the mean, the damage is usually small. With choosing features, it can be enormous, as you will see now.

## Finding a pattern in nothing

In this program, the features and the labels are pure random numbers. There is nothing to learn, so an honest test must give 50 percent. We first pick the 20 columns out of 5000 that fit the labels best, and then we do a proper cross-validation.

```py run
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
X = rng.normal(size=(100, 5000))
y = rng.integers(0, 2, size=100)

# wrong: choose the columns first, using all the rows
best = SelectKBest(f_classif, k=20).fit_transform(X, y)
wrong = cross_val_score(LogisticRegression(), best, y, cv=5)
print("chosen before the split:", round(wrong.mean(), 2))

# right: choose the columns inside each round
model = make_pipeline(SelectKBest(f_classif, k=20),
                      LogisticRegression())
right = cross_val_score(model, X, y, cv=5)
print("chosen inside the split:", round(right.mean(), 2))
```

The wrong way promises a very good model, made out of nothing. Among 5000 random columns, some fit the labels by accident, and they fit the test rows as well, because those rows took part in the choice. Results like this have been published in serious journals.

## Pipelines

The remedy is to treat every step that learns something from the data as a part of the model. It must be fitted on the training rows only, and then applied to the others. If you do this by hand, you will forget it one day. scikit-learn has the ==pipeline== for this. It glues all the steps together into one object with `fit` and `predict`, and in a cross-validation the whole chain is fitted again in every round.

```py run
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

rng = np.random.default_rng(0)
n = 500
flats = pd.DataFrame({
    "size": rng.uniform(25, 110, n),
    "age": np.where(rng.random(n) < 0.1, np.nan, rng.uniform(0, 50, n)),
    "district": rng.choice(["Harbour", "Hill", "Old town"], n)})
extra = flats["district"].map({"Harbour": 90, "Hill": 40, "Old town": 0})
price = 9 * flats["size"] + extra - 2 * flats["age"].fillna(25) \
        + rng.normal(0, 30, n)

prepare = ColumnTransformer([
    ("numbers", make_pipeline(SimpleImputer(strategy="median"),
                              StandardScaler()), ["size", "age"]),
    ("words", OneHotEncoder(handle_unknown="ignore"), ["district"])])
model = make_pipeline(prepare, Ridge())
print(round(cross_val_score(model, flats, price, cv=5).mean(), 3))
```

Read it from the inside. The numbers get their gaps filled and are standardised. The districts become one-hot columns, and `handle_unknown="ignore"` means that a district which never appeared in training doesn't cause an error. Then everything goes into the model. When you put this into use, you save the one object, and it contains everything, including the medians and the means from the training data.

## Too good to be true

How do you notice a leak? The best sign is success. If your first simple model has an AUC of 0.99 on a problem that experts find difficult, don't celebrate. Look at which feature the model uses most, and ask where it comes from. People who do this for a living will tell you that a surprisingly good result is a leak more often than a discovery.

Also compare your test with the real use, step by step. Will the data arrive in the same form? Will the same columns be filled in at that moment? Will the people be the same kind of people? Whoever writes the answers down before the model goes into use can save a whole team several weeks.

::: try
You want to predict, on the day when a loan is given, whether it will be paid back. Which of these columns must not be used? The age of the customer, the interest rate of the loan, the number of reminder letters sent, the balance of the account today, the job of the customer, and the date of the last payment.
---
The number of reminder letters, the balance today and the date of the last payment only become known after the loan has been given. A customer who got five reminder letters has obviously had trouble paying. The other three are known on the day of the decision. The interest rate is a delicate case. You may use it if it was fixed before the model is asked. But if a person set it after judging the customer, then the model is learning what that person thought, and you should at least be aware of it.
:::

::: quiz
Q. When should you calculate the mean and the spread for standardising?
+ From the training data only, and then use them for all the data | Yes. In real use, you won't know the mean of the data that is still to come either.
- From all the data, so that they are as exact as possible | Then the test data has taken part in the preparation, and the result is a little too good.
- Separately for the training data and for the test data | Then the same value would mean two different things in the two parts.
Q. A model for detecting skin cancer uses photos, and many patients have several photos. How do you split?
+ All the photos of one patient go to the same side | Yes. Otherwise the model may recognise the patient's skin and not the illness.
- At random, photo by photo | Then photos of the same patient land on both sides, and the result looks better than it is.
- The first half of the photos for training, and the second half for testing | This could still cut through the middle of a patient's photos.
Q. Your first simple model reaches 99.5 percent on a hard problem. What is the most sensible reaction?
+ Look for a leak, beginning with the most important feature | Yes. Something that sounds too good usually has a reason.
- Use a more complicated model to get the last half percent | If there is a leak, all further work on the model is wasted.
- Put it into use straight away | If there is a leak, you will find out in the worst possible place.
Q. Why should the steps of the preparation be inside the pipeline?
+ So that they are fitted again on the training rows in every round of the cross-validation | Yes. Then nothing from the checking rows can slip through.
- So that the program is shorter | It often is, but this isn't the main point.
- Because models can't work with data that was prepared outside | They can, and nothing stops you. That is why the mistake is so common.
:::
