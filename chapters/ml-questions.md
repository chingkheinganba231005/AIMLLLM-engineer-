---
needs: ml-coding, statistics, debugging-training
---
You can know a city well and still not know what to say when a stranger asks you for the way to the station. You see the streets in front of you, but you have never had to put them into words. Many people feel like this in an interview. They have read about random forests, and they have used them. Then somebody asks "And why is a forest better than a single tree?", and all that comes out is "because it takes the average".

This chapter has 138 questions about machine learning that are asked again and again, from Python and probability to neural networks. The next chapter goes on with language models, and the one after it with GPUs and whole systems. Under each question you find an answer that is about as long as you would make it when you speak.

You don't need all of them for your first interview. I have put the word "first" next to 64 of them, and with these I would begin.

## What a good answer sounds like

Say the answer in your first sentence, and then give the reason. If there is time, add an example, or say when it goes wrong. After that, stop, and let them ask further.

Suppose the question is what dropout does. Somebody might say, "It is a method against overfitting." This is right, but now the interviewer only knows that you have heard the word before. Listen to another answer.

"During the training it switches off some of the neurons at random, and in every step it is a different set. So no neuron can rely on one particular neighbour, and the network finds patterns that hold more generally. When the model is used later, all the neurons work. In PyTorch you have to call `model.eval()` for this, and people often forget it."

This takes about twenty seconds. It says what happens and why it helps, and it ends with a detail that people usually learn only by doing it wrong once.

Don't learn my answers by heart. Read the question, say your own answer aloud, and then compare the two. If something important was missing in yours, go back to the chapter that is named under the answer.

The box asks you one of the questions from this page at random. It begins with the ones that are marked, and it remembers which ones you already know.

::: draw
:::

## Python and SQL

::: ask
Q! What is the difference between a list, a tuple, a set and a dictionary? | collections, stacks-queues-hashing
A list keeps things in order and can be changed. A tuple keeps them in order and can't be changed, so I can use it as a key in a dictionary. A set holds each thing only once, and a dictionary stores a value for each key. The last two are built on a hash table. So asking whether something is in them takes the same short time for ten things or for ten million, while a list has to be searched from the beginning.

Q! What goes wrong with `def add(x, seen=[])`? | more-python
The empty list is made only once, when Python reads the definition, and not for each call. So all the calls share the same list, and the second one still finds what the first one has put into it. The usual way is to write `seen=None` and to make a new list inside the function. The same happens with a dictionary as a default value.

Q. What is the difference between `==` and `is`? | collections
With `==` you ask whether two things have the same value, and with `is` you ask whether they are one and the same object in the memory. Two lists with the same numbers are equal, but they are two objects. I use `is` mostly for `None`. With small numbers `is` often gives `True` by accident, because Python keeps only one copy of them, and with larger ones it suddenly doesn't.

Q. What is the difference between a copy and a deep copy? | collections
`a.copy()` makes a new list, but the things inside are the same objects as before. If `a` contains other lists and I change one of them, I see the change in both. `copy.deepcopy(a)` copies everything inside as well. This takes longer, and for a large model it doubles the memory, so I ask myself first whether I really need it.

Q! What is a generator, and when would you use one? | more-python
It is a function with `yield` in it. It gives back one value, goes to sleep, and goes on when somebody asks for the next one. So the values are never all in the memory at the same time. I would use it to read a file with a hundred million lines or to make the batches for a training. You can go through a generator only once, and it doesn't know how long it is.

Q. What does a decorator do? | more-python
It takes a function and gives back a new one that does something before or after it, for example measuring the time. You write it with an `@` in the line above the function. I use ready-made ones more often than I write my own. `@torch.no_grad()` switches off the gradients, `@lru_cache` remembers results, and with `@app.post("/predict")` FastAPI learns at which address a function can be reached.

Q! When do you use threads, processes, or `async` in Python? | inside-the-machine, async-and-profiling
In the usual version of Python, only one thread at a time can run Python code, because of a lock with the name GIL. So threads don't make a calculation in plain Python faster. They do help if the program mostly waits, for example for the network, and `async` does the same for thousands of connections with less effort. For calculations I use several processes, or a library such as NumPy, which lets go of the lock while it works. There is also a version of Python without this lock, but it isn't the usual one yet.

Q! Why is NumPy so much faster than a loop in Python? | numpy, inside-the-machine
A list holds the addresses of objects that are spread over the memory, and in each step Python has to find out again what kind of thing it has in front of it. An array holds plain numbers of one type, side by side. NumPy goes through them with a compiled loop, which uses the cache well and often handles several numbers at once. So it is usually between 10 and 100 times faster.

Q. When does changing a part of an array also change the original? | numpy, pandas
A slice such as `a[2:5]` is a window onto the same memory, so a change in it also changes `a`. If I choose with a condition or with a list of places, NumPy makes a copy, and `a` stays as it was. I don't rely on my memory here. If I want to change something and keep the original, I write `.copy()`. pandas has its own rules for this, and there I change values with `df.loc[rows, column]`.

Q! What is the difference between an inner join and a left join? | sql
An inner join keeps only the rows that have a partner in the other table. A left join keeps all the rows of the first table and fills the columns with `NULL` where there is no partner. If I count the orders of each customer, the inner join would lose everybody who has never ordered anything. In both cases a row with several partners appears several times, so after a join I check the number of rows.

Q. What is the difference between `WHERE` and `HAVING`? | sql
`WHERE` throws out single rows before the groups are made, and `HAVING` throws out whole groups afterwards. "Only orders from this year" belongs in `WHERE`, and "only customers with more than ten orders" belongs in `HAVING`, because the count exists only after the grouping. Whatever can go into `WHERE` should go there, since then the database has less to group.

Q! How do you find the latest order of each customer in SQL? | sql
With a window function. `ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY day DESC)` numbers the orders of each customer from the newest to the oldest. I put this into a `WITH` and keep the rows with the number 1. With `GROUP BY` and `MAX(day)` I would get only the date and not the other columns of this order. If two orders have the same date, I need a second column for sorting, or the result depends on chance.
:::

## Probability and statistics

::: ask
Q! What does Bayes' rule say, and where do you need it? | bayes-and-likelihood
It turns a probability around. A doctor knows how often a test is positive for people who are ill. But the patient wants to know how likely it is that somebody with a positive test is ill. To get from one to the other, you also need to know how common the illness is, and this is the part that most people forget.

$$P(\text{ill} \mid \text{positive}) = \frac{P(\text{positive} \mid \text{ill}) \cdot P(\text{ill})}{P(\text{positive})}$$

A spam filter with naive Bayes works in the same way, with words in the place of the test.

Q! A test finds 99% of the people who are ill, and it is wrong for 1% of the healthy ones. One person in 1,000 has the illness. Your test is positive. How worried should you be? | bayes-and-likelihood
Less than most people think. Imagine 100,000 people. 100 of them are ill, and the test finds 99. The other 99,900 are healthy, and 1% of them, which is 999 people, get a positive result by mistake. So there are 1,098 positive results, and only 99 of them are right. The chance that you are ill is about 9%. The illness is so rare that the mistakes outnumber the hits.

Q. What is the difference between independent and uncorrelated? | distributions
Two things are independent if knowing one of them tells you nothing at all about the other. Uncorrelated is weaker. It only says that there is no trend along a straight line. Take a random number $x$ between −1 and 1 and let $y = x^2$. The correlation is zero, and yet $y$ is completely determined by $x$. So independent things are uncorrelated, but you can't conclude it the other way round.

Q. What is the difference between covariance and correlation? | distributions
Both say whether two numbers tend to rise together. The size of the covariance depends on the units, so it becomes a hundred times larger when you change from metres to centimetres. For the correlation you divide it by both standard deviations. Then the result always lies between −1 and 1, and you can compare it with others.

Q. Name a few distributions and say where you would meet them. | distributions
If you try something $n$ times and count the successes, you get the binomial distribution. The number of customers who come in during an hour follows a Poisson distribution, as long as they don't influence each other, and the time between two of them is exponential. The normal distribution appears where many small effects add up, as with errors of measurement. Incomes and the number of followers have a long tail on the right, and there it often helps to take the logarithm first.

Q! What does the central limit theorem say, and what does it not say? | distributions
If you take the average of many independent values from the same source, this average is distributed almost like a bell curve, whatever the single values look like. They only need a finite variance. The theorem is about the average and not about the data. If you collect more incomes, the incomes don't become normal, but their average can be described better and better by a normal distribution.

Q. What is the difference between the standard deviation and the standard error? | statistics
The standard deviation says how much the single values differ from each other. The standard error says how much the average would change if you repeated the whole study with other people. You get it by dividing the standard deviation by $\sqrt{n}$. With more data, the first one stays about the same and the second one shrinks. And because of the square root, you need four times as much data to cut the error in half.

Q! Explain a p-value to somebody who has never studied statistics. | hypothesis-tests
Suppose that the new button makes no difference at all. Even then, the two groups would never give exactly the same numbers, because of chance. The p-value says how often chance alone would give us a difference as large as the one we saw, or a larger one. If it is 0.02, this would happen in 2 of 100 such experiments. It is not the probability that the button is useless. It also doesn't say whether the difference is large enough to matter.

Q! In what two ways can a test be wrong, and what is its power? | hypothesis-tests
It can see an effect where there is none, which is a false alarm or type I error. Or it can miss an effect that really exists, which is a type II error. With the level of 5% you decide how often the first one may happen. The power is the chance to find an effect of a certain size if it is there, and people usually plan with 80%. You get more power with more data, with less noise, or if you look for a larger effect.

Q! What does a 95% confidence interval mean? | statistics
It is a promise about the method. If we repeated the study many times and calculated such an interval each time, about 95% of them would contain the true value. The one interval in front of us either contains it or doesn't. In daily life everybody says "we are 95% sure", and nobody will mind. In an interview it is good to show that you know the difference.

Q! How would you plan an A/B test? | hypothesis-tests
First I would choose the one number that the change should improve, and the smallest improvement that would be worth the work. From these I calculate how many people I need, before anything starts. If 5% of the visitors buy something now and I want to notice a rise to 5.5%, the rule of thumb gives $16 \cdot 0.05 \cdot 0.95 / 0.005^2$, which is about 30,000 people in each group.

Then I put each person at random into one of the groups, and not each visit, so that nobody sees both versions. I let the test run for whole weeks, because people behave differently on Sundays. I also watch a few numbers that must not get worse, such as the loading time, and I look at the result at the end.

Q! The test has been running for three days, and the p-value is 0.04. Can we stop? | hypothesis-tests
No, unless this was the plan from the beginning. While the data comes in, the p-value wanders up and down. If you look every day and stop as soon as it is below 0.05, chance will give you a "winner" much more often than in 5% of the cases. So we wait until we have the number of people that we planned. If looking early is important to us, there are methods that are made for it, and they ask for stronger evidence at each look.

Q. We have tested twenty versions of a page against the old one. One of them is better, with p = 0.04. What do you say? | hypothesis-tests
That it may well be chance. Even if none of the versions had any effect, we would expect one in twenty to come out below 0.05. We can divide the level by the number of tests and ask for $0.05/20 = 0.0025$, which is called the Bonferroni correction. It is simple, but strict. What I would like most is to test this one version again with new people.

Q. A treatment is better for the mild cases and also better for the severe ones, but worse for all patients together. Can this be true? | statistics
Yes, and it has a name, ==Simpson's paradox==. It happens when the groups are mixed differently. Suppose that doctors give treatment A mostly to the severe cases.

| | Mild cases | Severe cases | Together |
|---|---|---|---|
| A | 90 of 100 | 300 of 1,000 | 35% |
| B | 850 of 1,000 | 25 of 100 | 80% |

A cures more people in each group, 90% against 85% and 30% against 25%. It only looks bad in total because it got the difficult patients. So before you compare two averages, ask how the people came into the groups.

Q. Customers who use the search box buy twice as much. Should we push everybody to use it? | statistics
Not because of this number alone. Perhaps people who already want to buy something are the ones who use the search. Then the wish to buy is the reason for both, and pushing the others would change nothing. To find out, I would make the search box more visible for a random half of the visitors and compare what the two halves buy. If an experiment isn't possible, you can compare customers who are alike in everything that you know about them, but something that you don't know may still be behind it.

Q. What is the difference between maximum likelihood and MAP? | bayes-and-likelihood
Maximum likelihood takes the parameters for which the data that we have seen would be the most probable. ==MAP==, short for "maximum a posteriori", also counts what we believed before we saw the data. If we believe that the weights are probably close to zero, and we write this down as a bell curve around zero, then MAP gives exactly the L2 penalty. With a lot of data the two methods come to almost the same answer.

Q! What are entropy, cross-entropy and KL divergence? | information
The entropy of a distribution is how surprised you are on average when you know the right probabilities. The cross-entropy is how surprised you are if you believe in the probabilities $q$ while things really happen with the probabilities $p$. It is never smaller than the entropy, and the difference between the two is the KL divergence. In training, the entropy of the labels doesn't depend on the model. So it makes no difference whether you make the cross-entropy small or the KL divergence. And the KL divergence isn't a distance, because it changes when you swap $p$ and $q$.

Q. What is the bootstrap good for? | statistics
It tells you how sure you can be about a number for which there is no simple formula, such as a median or an AUC. You draw a new sample of the same size from your data, where the same row may come up more than once, and you calculate the number again. After doing this a thousand times, you look at the range in which the middle 95% of the results lie.

Q. How often do you have to throw a die on average until you have seen all six numbers? | distributions
14.7 times. The first throw always shows something new. Then five of the six numbers are still missing, so a throw brings a new one with the probability $5/6$, and you wait $6/5$ throws for it on average. The next one takes $6/4$ throws, and so on. The sum $6/6 + 6/5 + 6/4 + 6/3 + 6/2 + 6/1$ is 14.7. What they want to see is that you cut the problem into steps, and that you know that something with probability $p$ takes $1/p$ attempts on average.

Q. How can you make a fair decision with a coin that isn't fair? | probability
Throw it twice. Heads and then tails means that I win, and tails and then heads means that you win. If both throws are equal, we begin again. If heads has the probability $p$, then both of the mixed results have the same probability $p(1-p)$, so the decision is fair, although we don't even know $p$.

Q. You have a function that gives random numbers between 0 and 1. How do you get numbers from another distribution? | distributions
For a list of possible results you lay their probabilities next to each other on a line from 0 to 1 and look in which piece the random number falls. This is how a language model draws the next token. For continuous distributions the same idea works with the function that says how much probability lies to the left of each value, and you read it backwards. For an exponential distribution with the rate $\lambda$, this gives $-\ln(1-u)/\lambda$. If you can't write the function down, you can propose values and throw some of them away again, so that the rest has the right shape.
:::

## Learning from data

::: ask
Q. What kinds of machine learning are there? | learning-from-data
In supervised learning, every example comes with the right answer, such as a photo with the word "cat". In unsupervised learning there are no answers, and the machine looks for order in the data, for example for groups of similar customers. In self-supervised learning the answers are made from the data itself. A language model hides the next word and tries to guess it, so nobody has to write any labels. In reinforcement learning the machine acts, gets a reward now and then, and learns which actions lead to it.

Q! What is overfitting, and how do you notice it? | overfitting
The model has learned the accidents of the training data together with the real pattern, like a pupil who learns the answers of last year's exam by heart. You notice it because the error on the training data is small, while the error on new data is clearly larger. More data helps, and so do a simpler model, a penalty on large weights, or stopping the training earlier.

Q! Explain bias and variance. | overfitting
Imagine that you train the same kind of model on many different samples. If the model is too simple, all the versions make the same mistake, for example because they all try to put a straight line through a curve. This error is the bias. If the model is too flexible, each version looks different, because it follows the noise in its own sample. This is the variance. A more flexible model has less bias and more variance, and more data lowers the variance. With very large networks the picture gets more complicated, because the error can fall again when the network becomes much larger than it would need to be. This is called ==double descent==.

Q! Why do we divide the data into three parts? | overfitting
The model learns from the training part. With the validation part we choose between models and settings. But if you compare a hundred settings, the winner has also been a bit lucky on just this validation part, so its result looks better than it is. The test part has taken no part in any decision. We use it once at the end, and it tells us what we can expect in the real world.

Q! When is it wrong to divide the data at random? | features-and-leakage
Whenever rows belong together. If the same patient has ten X-rays, all ten must be in the same part. Otherwise the model recognises the patient and not the illness. And if the model will predict the future, it must be tested on data that is newer than everything it has learned from. With a random division it could learn from Wednesday what happened on Tuesday.

Q! How does cross-validation work, and when would you do without it? | overfitting
You cut the training data into five parts, for example. You train five times, and each time another part stays outside and is used for the test. The average of the five results is steadier than a single one, and every row has been used for both. I would do without it if a training run takes days, or if there is so much data that a single validation part is already precise enough. For data with a time order there is a special version in which the test part always comes later than the training part.

Q. The training photos come from the web, but the users will take photos with their phones. How do you divide the data? | overfitting, features-and-leakage
The validation and test parts must look like the real use, so they should consist only of phone photos. If I have 10,000 of them, I would put perhaps half into these two parts and train on all the web photos together with the other half. I would also keep a small part of the web photos for a check. If the model is good on those and bad on phone photos, the problem is the difference between the two sources and not overfitting.

Q! What is the difference between L1 and L2 regularisation? | overfitting
Both add a penalty for large weights to the loss. L2 takes the squares, so it mainly pushes on the large weights, and the small ones hardly feel it. The weights become smaller, but nearly never zero. L1 takes the absolute values and pushes with the same strength however small a weight is. So many weights end at exactly zero, and you can see which columns the model doesn't need. If two columns say nearly the same, L1 tends to keep one of them, and L2 shares the weight between both.

Q. How do you choose the settings that the training doesn't learn by itself? | overfitting, experiment-tracking
These settings are called hyperparameters, such as the depth of a tree or the learning rate. I begin with the usual values and find out which settings matter, because often there are only one or two. For these I try random values and compare them on the validation data. For a learning rate I spread the tries over the powers of ten, so that as many of them lie between 0.0001 and 0.001 as between 0.001 and 0.01. Libraries such as Optuna look at the earlier results and propose the next values. I never use the test data for this.

Q. How can you tell whether more data would help? | overfitting
Train with 10, 20, 50 and 100 percent of what you have, and draw the validation error for each. This is called a ==learning curve==. If it is still falling at the end, more data will probably help. If the validation error has become flat and the training error is nearly as bad, the model is too simple, or the features don't contain the answer. Then more rows won't change anything.

Q. You have only 300 labelled examples. What do you do? | cnn, fine-tuning
For text or pictures I would take a model that somebody has already trained on a lot of data, and train only the last layer, or make a few careful steps with all of it. For a table I would take a simple model with a strong penalty. In both cases I use cross-validation, because a test part of 60 examples says very little. I would also ask what it costs to label more, and let the model tell me about which examples it is the least sure, since labelling those helps the most.

Q. What is a baseline, and why do you begin with one? | learning-from-data
It is the simplest thing that could work, such as "always give the most common answer" or "tomorrow will be like today". It takes ten minutes, and without it you can't judge any other number. An error of 8% sounds good until you learn that the simple rule has 7%. It also tests the whole way from the raw data to the result before you put weeks into a model.

Q! What is data leakage? Give an example. | features-and-leakage
The features contain something that you won't know at the moment when the model is really used. A famous kind of example is a hospital model that recognises the machine on which the X-ray was taken, and the machine for very ill patients is a different one. Small leaks happen easily too, for example when you calculate the averages for scaling from all the rows, including the test part. The usual sign is a result that is too good to be true.

Q. Your first model has an AUC of 0.99. What do you do next? | features-and-leakage
I become suspicious. First I look at which feature matters most, and I ask when its value is written into the database. Perhaps "number of calls from the debt department" is only filled in after the customer has stopped paying. Then I check whether the same person appears in the training and the test part, and whether something was calculated from all the data before it was divided. Only if I find nothing would I believe the result.

Q! Some values in the table are missing. What do you do? | features-and-leakage, pandas
First I ask why they are missing. Perhaps a sensor was broken, or perhaps people with a low income leave the field empty on purpose, and then the gap itself tells us something. For most models I fill in the median and add a second column that says whether the value was missing. The median comes from the training data only. Boosted trees such as XGBoost can deal with gaps on their own.

Q. A column has 50,000 different values, such as a postcode. How do you use it? | features-and-leakage
One column of zeros and ones for each value would make the table enormous. I could keep only the common values and put the rest together as "other". I could replace each postcode by something that I know about it, such as its region or its number of people. Or I could replace it by the average of the target there, but this has to be calculated from other rows than the one that gets the value, or the answer leaks in. And in a neural network each value can get a small vector that is learned.

Q. A few values are far away from all the others. What do you do? | features-and-leakage, linear-regression
I look at them before I do anything. An age of 999 is a code for "unknown" and should become a missing value. But a purchase of 200,000 dollars may be real, and it may be the most interesting row of the whole table. If such values are real and disturb the model, I can take the logarithm, use the absolute error or the Huber loss, or take a model with trees, which only cares about the order of the values.

Q. For which models do you have to bring the columns to the same scale? | features-and-leakage
For all models that measure distances or are trained with gradients. These are nearest neighbours, k-means, PCA, support vector machines, neural networks, and linear models with a penalty. Trees don't need it, because the question "is the price above 100?" sorts the rows in the same way if all the prices are multiplied by something. The average and the spread for the scaling come from the training data only.

Q. About 10% of your labels are wrong. What can you do about it? | metrics, healthy-training
The test data has to be clean, or I can't measure anything, so I would have it checked by two people first. For the training data I train a model, and then I look at the examples for which it is very sure and disagrees with the label. Many of the wrong labels are found in this way, and somebody can correct them. If the mistakes are random, a large model can live with some of them. If they always go in the same direction, for example because one person misunderstood the task, the model will learn the mistake.

Q. What is the difference between a model that separates classes and one that describes them? | three-more-models, logistic-regression
Logistic regression only learns where the border between spam and good mail is. Such a model is called discriminative. Naive Bayes learns what spam looks like and what good mail looks like, and then asks which of the two fits better. This is called a generative model, and in principle it can also make new examples. With a lot of data the first kind is usually more accurate. The second kind can manage with less data. Today, when people say "generative AI", they mean models whose purpose is to make new texts or pictures.

Q. What is the curse of dimensionality? | three-more-models, pca
With many columns, everything is far away from everything else. If you want to stay within one tenth of the range in a single column, you catch about 10% of the points. If you want this in ten columns at the same time, only one point in ten billion is left. So the nearest neighbour is hardly nearer than any other point, and the idea of "similar" stops working. It helps to use fewer columns, or to learn a small vector for each example in which distances mean something.
:::

## Models for tables

::: ask
Q! What does linear regression assume? | linear-regression
The most important assumption is that the answer really is a weighted sum of the columns that you give it. The errors of the different rows should also be independent of each other, and they should be about equally large everywhere. For the confidence intervals, they should be roughly normal too, at least when there are few rows. In practice I draw the errors against the predictions. If I see a curve, a feature is missing. If I see a funnel, it often helps to predict the logarithm.

Q. There is a formula that solves linear regression at once. Why would anybody use gradient descent? | linear-regression, gradient-descent
The formula solves $X^TX\,\mathbf{w} = X^T\mathbf{y}$. With $n$ rows and $d$ columns, this takes about $nd^2 + d^3$ steps. For a hundred columns it is done in a moment. For a million columns, already the matrix $X^TX$ would be far too large for the memory. Gradient descent never builds this matrix, and it can also read the data in small pieces. By the way, libraries don't calculate the inverse even for small tables. They use methods such as the SVD, because these lose fewer digits.

Q. Two columns say nearly the same. What happens to a linear model? | linear-regression, overfitting
The predictions stay good, but the weights become meaningless. If one column is the price in dollars and the other one the same price in cents, the model can give a large positive weight to one and a large negative weight to the other, and nothing changes in the result. With slightly different data, the weights come out quite differently. This is called ==multicollinearity==. I would drop one of the columns or add an L2 penalty.

Q! Why don't we train logistic regression with the squared error? | logistic-regression, information
Suppose that the model gives a probability of 0.001 and the right answer is yes. The curve of the sigmoid is almost flat there, so with the squared error the gradient is close to zero. The model is completely wrong and hardly learns anything from it. With the log loss, this flat part cancels out, and the gradient is simply the prediction minus the truth. The log loss is also what you get from maximum likelihood, and it has only one valley, so gradient descent can't get stuck in a wrong one.

Q. What does a weight of 0.7 in a logistic regression mean? | logistic-regression
If this column rises by one and all the others stay the same, 0.7 is added to the logarithm of the odds. So the odds are multiplied by $e^{0.7}$, which is about 2. They double. How much the probability changes depends on where you are. From 50% it goes up to 67%, but from 1% only to about 2%.

Q! How does a decision tree find its questions? | decision-trees
It tries every column and every possible limit, and it takes the question after which the two groups are the purest. For classes, this is measured with the entropy or the Gini impurity, and for numbers with the variance. Then it does the same again in each of the two groups. It always takes the best question for the moment and never goes back, so the whole tree isn't necessarily the best possible one. If you let it grow until the end, it learns the training data by heart.

Q! Why is a random forest better than a single tree? | decision-trees
A single large tree changes a lot if you change a few rows. It has a high variance. In a forest, each tree gets a different random sample of the rows, and at each question it may only choose among a few random columns. So the trees make different mistakes, and in the average many of these cancel out. If all the trees were equal, the average wouldn't help at all, and this is why the randomness is needed. Adding more trees doesn't lead to overfitting. After some point it only takes longer.

Q! What is the difference between bagging and boosting? | decision-trees, boosting
In bagging, as in a random forest, many deep trees learn independently of each other, and you take their average. This lowers the variance. In boosting, small trees are trained one after another, and each of them corrects what is still wrong. This lowers the bias. You can train a forest on many processors at once, while boosting has to go step by step. And with too many trees boosting begins to overfit, so you stop when the validation error no longer falls.

Q! What does XGBoost do that simple gradient boosting doesn't? | boosting
It uses the second derivative of the loss as well as the first, so it knows better how large each step should be. Every new leaf and every large value costs a penalty, so a split must be worth it. It learns for each question where the rows with a missing value should go. And it is fast, because it puts the values of a column into a few hundred boxes and only tries the borders between them. LightGBM and CatBoost work in a similar way.

Q. Your boosted trees overfit. Which settings do you change? | boosting
First I check whether I stop early with a validation set at all. Then I make each tree simpler, with less depth, fewer leaves, or more rows that a leaf must contain. I let every tree see only a part of the rows and columns, for example 80%. I can also lower the learning rate and take more trees, which nearly always helps a little and costs time.

Q. When would you use a neural network for a table instead of trees? | boosting
Usually I begin with boosted trees. On tables of small or medium size they are as good or better, they train in minutes, and they need little preparation. A network becomes interesting if there are texts or pictures next to the table, if there are millions of rows, or if a column such as the user has a great many different values for which I want to learn vectors. It also helps when one model has to predict several things at once.

Q. How does a support vector machine work, and what is the kernel trick? | three-more-models
It looks for the border that leaves the widest road between the two classes. Only the points at the edge of the road decide where it runs, and they are called support vectors. If no straight border fits, you can add more columns that are calculated from the old ones, such as squares and products. The method only needs the dot products between points, and a kernel gives you these dot products directly, without calculating all the new columns. It works well for a few thousand examples. For millions it becomes too slow.

Q. What is naive about naive Bayes? | three-more-models
Within one class, it treats all the features as independent. In a text this is clearly wrong, because "Hong" and "Kong" nearly always appear together, and the model counts them as two separate hints. So its probabilities are too extreme. But often we only want to know which class is more likely, and for this it is good enough. You also have to add a small number to every count. Otherwise a single word that never appeared in the training would make the whole product zero.

Q. How does the nearest neighbours method work, and what are its weak points? | three-more-models
To judge a new example, it looks for the $k$ most similar ones that it knows and lets them vote. There is no training, but every prediction has to compare the new example with all the others, so it gets slow with a lot of data. The columns need the same scale, and with many columns the distances mean little. A small $k$ follows every accident, and a large one smooths everything out. The same idea is very alive today, because a search with embeddings does nothing else.

Q! Explain k-means. Does it always stop, and does it always find the best groups? | clustering
You choose $k$ points as centres. Each data point joins the nearest centre, and then each centre moves to the middle of its points. You repeat this until nothing changes. It always stops, because no step can make the total distance larger and there are only so many ways to form the groups. But it may stop in a poor place that depends on the start. So you begin with centres that are far apart, which is called k-means++, and you run it several times. It also expects round groups of similar size.

Q. How do you choose the number of groups? | clustering
Sometimes the task decides it, for example if there are four teams to look after the customers. Otherwise I draw the total distance for different numbers of groups. It always falls, but at some point it falls much more slowly, and this bend is a good candidate. The silhouette score measures whether the points are closer to their own group than to the next one. In the end I look at some examples from each group. If I can't say in one sentence what they have in common, the grouping is of little use.

Q! What does PCA do, and when is it a bad idea? | pca
It looks for the directions in which the data spreads the most, and describes each point by a few of these directions instead of all the columns. Mathematically they are the eigenvectors of the covariance matrix. You have to bring the columns to the same scale first. It is a bad idea if you must explain what each column means, because the new ones are mixtures. It also never looks at the answers. So it may throw away a direction with little spread that separates the classes perfectly.

Q. A bank must tell a customer why the model said no. How do you do this? | boosting, logistic-regression
With a logistic regression I can show how much each column has added to the score. For boosted trees I would use SHAP values, which share the difference between this customer and the average one fairly among the columns. I would add what would have to change for a yes. But I have to remember that this explains the model and not the world. If the model learned something unfair, the explanation will describe it faithfully, and somebody has to notice it.

Q. The forest says that the customer number is an important feature. How can that be? | decision-trees
The built-in importance adds up how much purer the groups became, and it is measured on the training data. A column in which every value is different offers a great many possible limits, so there is always one that fits by accident. I would shuffle each column of the validation data in turn and see how much worse the model gets, which is called permutation importance. If the customer number still matters then, it probably contains something real, such as the date when the customer joined, or it is a leak.
:::

## Recommendations, forecasts and odd cases

::: ask
Q! How can a shop recommend things to you without knowing anything about the things themselves? | system-design, embeddings-and-position
From what people do. If many people who bought A also bought B, then B is a good idea for the next person with A. You can write this as a large table with a row for each person and a column for each thing, and nearly all of it is empty. Then you give each person and each thing a short vector, in such a way that their dot product comes close to the entries that you know. The same dot product also fills the gaps. This is called ==collaborative filtering==.

Q! A new film has no clicks yet. How can you recommend it? | system-design
This is known as the ==cold start== problem. I use what I know about the film itself, such as the description, the kind of film and the actors, and put it close to similar ones. For a new person I show popular things, ask one or two questions, and learn from the first clicks. I would also give new films a small share of the places, because a film that is never shown can never get a click.

Q. What is the difference between exploring and exploiting? | system-design
Exploiting means that you take what has been the best so far, like the restaurant where you always go. Exploring means that you try something whose quality you don't know yet. If you never explore, you may miss something better for ever. The simplest way is to choose at random in 5% of the cases. A cleverer one, called Thompson sampling, tries the options more often about which it still knows little. So it stops exploring by itself when it has become sure.

Q! How would you predict the sales of the next four weeks? | features-and-leakage, boosting
First I draw the old sales and look for a trend, seasons, weekdays and holidays. My baseline is "the same as in the same week of last year", and it is often hard to beat. Then I would take boosted trees with features such as the sales 28 and 364 days earlier, the weekday, the price and the holidays. Everything that goes in must be known four weeks in advance. For the test I use several periods, and each of them comes after its training data.

Q. What does it mean that a time series is stationary? | distributions, statistics
Its average, its spread and the way in which neighbouring values hang together stay the same over the years. Classical methods such as ARIMA need this, because they learn how the values move around a fixed level. Sales that grow every year aren't stationary. Often it is enough to look at the difference from one day to the next, or to take the logarithm first if the ups and downs grow with the level.

Q! How do you find odd cases when nobody has labelled any? | clustering, pca
I learn what is normal and look for what doesn't fit. For a single column, the distance from the median may be enough. For many columns there is the ==isolation forest==. It cuts the data at random places again and again, and a point that is alone after only a few cuts is an odd one. Another way is a network that squeezes normal examples together and restores them, because it fails at things that it has never seen. The result is only a list, with the oddest first. People have to look at it, and their answers are the first labels for a better model.

Q. How can a network work with a molecule or with a network of friends? | trees-and-graphs, neural-networks
Both are graphs, with points and connections between them. Each point begins with a vector, for example for the kind of atom. In every round, each point adds up the vectors of its neighbours and combines the sum with its own vector in a small layer. After three rounds it knows something about everything that is up to three steps away. If you want to know something about the whole molecule, you add up all the points at the end. This is called a ==graph neural network==. With too many rounds, all the points become alike.
:::

## Measuring how good a model is

::: ask
Q! Only 1% of the payments are fraud. Your model is right in 99% of the cases. Is this good? | metrics
We can't tell. A program that always says "no fraud" is also right in 99% of the cases, and it never finds anything. So I would ask two other questions. How many of the alarms are real, and how many of the real cases does the model find? These are precision and recall. Then I would choose the limit according to what a false alarm costs and what a missed fraud costs.

Q! When does precision matter more, and when does recall? | metrics
Precision matters more if a false alarm is expensive. If the spam filter throws away a letter with a job offer, nobody will forgive it, while one advertisement more in the inbox is harmless. Recall matters more if it is bad to miss something, as in a first test for a serious illness. A false alarm there only means a second test. You can nearly always improve one of them at the cost of the other by moving the limit.

Q. What is the F1 score, and when is it the wrong choice? | metrics
It is the harmonic mean of precision and recall. This kind of average stays close to the smaller of the two, so a model with 100% recall and 2% precision gets only about 4%. It is the wrong choice if the two mistakes don't cost the same, because it treats them as equally bad. It also takes no notice of how many of the negative cases were recognised correctly.

Q! What does an AUC of 0.8 mean? | metrics
If you take one positive and one negative example at random, the model gives the positive one the higher score in 80% of the cases. A model that guesses gets 0.5. The nice thing is that you don't have to choose a limit. But the AUC only looks at the order. A model can have an excellent AUC and still give probabilities that are far too high.

Q! When would you look at the precision-recall curve and not at the ROC curve? | metrics
When the positive cases are rare. Suppose that there are 1,000 positive examples and a million negative ones, and the model has 1% false alarms. On the ROC curve this looks wonderful. But 1% of a million are 10,000 false alarms, so even if the model finds all the real cases, only about one alarm in eleven is right. The precision shows this at once.

Q. How do you choose the limit above which the model says yes? | metrics
On the validation data, with the costs in mind. If a false alarm costs 5 dollars and a missed case 500, I add up the cost for each possible limit and take the cheapest one. If the probabilities can be trusted, there is even a formula, and the limit is $5/(5+500)$, which is about 1%. Often there is also a practical reason. If the team can check 200 cases a day, the limit is where the 200 most suspicious ones end.

Q. What does it mean that a model is calibrated, and when do you need it? | metrics
Of all the days for which it says 70% rain, it rains on about 70%. You need this whenever somebody calculates with the probability, for example to find the expected loss of a loan. It doesn't matter if you only want to sort the cases. Large neural networks are often too sure of themselves. You can correct this afterwards on the validation data, for example by dividing all the scores by one number, the temperature, before the softmax.

Q! What do you do if one class is very rare? | metrics, features-and-leakage
First I use measures that take notice of it, such as precision and recall. Then I choose the limit deliberately, and often this is already enough. If the model still learns too little about the rare class, I give its examples a larger weight in the loss, or I leave out some of the common ones in training. After that, the probabilities are too high for the rare class and have to be corrected. The validation and test data keep their natural mixture, because I want to know what happens in reality.

Q. Which is better for predictions of numbers, the MAE or the RMSE? | metrics, linear-regression
The MAE is the average size of the errors, so everybody understands it, and a single wild value doesn't change it much. The RMSE squares the errors first, so large ones count much more. I would use it if being wrong by 20 is much worse than being wrong by 10 twice. If people think in percent, they often ask for the error in percent, which is called MAPE. It gets enormous when the true value is close to zero.

Q. What does an R² of 0.6 mean? Can it be negative? | metrics
The model has removed 60% of the squared error that you would make if you always predicted the average. On new data it can be negative, and this happens quite often. It means that the average would have been the better prediction. On the training data, the value of a linear model never falls when you add a column, even a useless one, so it says little there.

Q. There are ten classes, and some of them are rare. How do you put the results into one number? | metrics
There are two ways. You can calculate the score for each class and take the plain average, which is called macro. Then a rare class counts as much as a common one. Or you can throw all the decisions into one pot and count them together, which is called micro, and there the common classes decide the result. I would use macro if the rare classes matter, and I would always look at the table that shows which classes get confused with each other.

Q. How do you measure a search engine or a list of recommendations? | rag, metrics
The order matters, because people look at the first few results. Recall at 10 says which share of the good results is among the first ten. The reciprocal rank is 1 if the first result is good, 1/2 if the second one is the first good one, and so on. ==NDCG== also knows that some results are better than others, and it counts a good result less the further down it stands. All these use old data, which only contains clicks on what people were shown. So in the end you need an A/B test.

Q. Two models have 91.2% and 91.6% on the same 2,000 test examples. Is the second one better? | hypothesis-tests, statistics
It is not certain. The difference is eight examples. I would look only at the examples where exactly one of the two is right, since the others can't tell them apart. If the second model wins 24 of them and the first one 16, this happens easily by chance. I can also draw many samples from the test data with the bootstrap and see how often the second model wins. If the training contains chance, I would train both several times with different seeds.

Q! The new model is better on the old data, but the A/B test shows no difference. Why? | hypothesis-tests, monitoring
There are many possible reasons, and I would check them in turn. The test may have been too short to see such a small effect. The features may be calculated differently in the real system. The new model may be slower, and people leave. Perhaps the number that we improved isn't the one that people care about. And the old data comes from the old system, so it says nothing about results that the old system never showed to anybody.

Q. The model said that 30% of the customers would leave, and we called all of them. Only 10% left. Was the model wrong? | statistics, monitoring
Not necessarily, because we have changed the world. Some may have stayed because of the call. To find out, a small random group must not be called. If 30% of them leave, the model was right and the calls work. If 10% of them leave as well, the model was wrong and the calls did nothing. Without such a group, you can't learn from this data later either.
:::

## Neural networks

::: ask
Q! Why does a network need activation functions? | neural-networks
Without them, every layer is only a multiplication by a matrix. Two such layers after each other are the same as one layer with the product of the two matrices. So even a hundred layers could only draw a straight border. With a bend between the layers, such as the one of ReLU, each layer can build on the last, and the network can come close to any reasonable shape.

Q! Explain backpropagation. | backpropagation
We want to know for each weight how the loss changes if we change this weight a little. First the network calculates the loss from the input, and it keeps the results of every layer. Then we go backwards from the loss. Each layer gets the gradient for its output and multiplies it by its own derivative, and this gives the gradients for its weights and for the layer before it. This is the chain rule, used in a clever order, so that nothing is calculated twice. All the gradients together cost only about two or three times as much as one calculation forwards.

Q. Why does training need so much more memory than using the network? | backpropagation, scaling-laws
When you only use a network, you can forget the result of a layer as soon as the next one is finished. For the way back, you need all these results again, so they have to stay in the memory. In addition there is a gradient for each weight, and Adam keeps two more numbers for each weight. For large models, this makes about 16 bytes for each weight, and the results of the layers come on top.

Q. Why do people like ReLU, and what is wrong with it? | neural-networks, healthy-training
It is very cheap to calculate, and its slope is 1 for all positive inputs, so the gradient doesn't fade on its way through many layers. With the sigmoid, the slope is at most 1/4. But for negative inputs, the slope of ReLU is zero. If a neuron gets negative sums for all examples, it no longer learns, and people say that it is dead. GELU and SiLU bend smoothly and let a little through on the negative side. Most transformers use them.

Q! What is the difference between sigmoid and softmax? | logistic-regression, information
The sigmoid looks at one score and gives a probability for this one question. Softmax looks at several scores together and gives probabilities that add up to one. So you use softmax if exactly one answer is right, for example which digit is shown. You use a sigmoid for each answer if several can be true, for example whether there is a dog in the photo, and whether there is a car. With two classes, both come to the same.

Q! Why does cross-entropy fit so well with softmax? | information, backpropagation
Together they have a very simple gradient. For each score it is the probability that the model gave minus the one that it should have given. So a large mistake always gives a large push. If the two are calculated in one step, very large scores don't cause any trouble either. This is why `nn.CrossEntropyLoss` in PyTorch wants the raw scores. If you put a softmax in front of it, the training still runs, but it learns badly, and there is no error message.

Q! Can we start with all the weights at zero? | healthy-training
No. On the way back, the gradient of each layer is multiplied by the weights of the next one, so with zeros everywhere nearly nothing would move. If all the weights had some other equal value, it wouldn't be much better. All the neurons of a layer would calculate the same, get the same gradient and stay equal for ever, and a thousand of them would be worth no more than one. So the weights begin with random numbers. The biases may be zero.

Q. How large should the random numbers at the beginning be? | healthy-training
The signal should neither fade nor grow on its way through the layers. Each output is a sum of many inputs, so the more inputs there are, the smaller the weights have to be. With ReLU, one uses the variance $2/n$ for $n$ inputs, which comes from He. The 2 makes up for the half of the signal that ReLU cuts off. The older rule from Glorot, also called Xavier, is meant for tanh and takes the average of the number of inputs and outputs.

Q! Gradients can vanish or explode. Why, and what helps? | healthy-training, rnn
On the way back, the gradient is multiplied by something in every layer. If these factors are 0.8 on average, only about a hundred-thousandth is left after 50 layers, and with 1.2 it grows by a factor of nearly ten thousand. Good starting weights, normalisation and activation functions like ReLU keep the factors near one. Skip connections give the gradient a way around the layers. If it still explodes now and then, you cut it off at a certain length.

Q! What does batch normalisation do, and why do transformers use layer normalisation? | healthy-training, transformer
Both bring the numbers inside the network to a mean of zero and a spread of one, and then the network may stretch and move them again. Batch normalisation takes the mean and the spread over all the examples of the batch. So an example is influenced by the others, small batches give shaky values, and in use you need averages that were saved during the training. Layer normalisation takes them over the numbers of a single token or example. It doesn't care about the size of the batch or the length of the text, and it does the same in training and in use.

Q! What does dropout do? | healthy-training
During the training it sets some of the values to zero at random, for example 10% of them, and makes the others a little larger so that the sum stays the same on average. No neuron can rely on one particular neighbour, and this makes overfitting less likely. When the model is used, nothing is dropped. In PyTorch, `model.eval()` takes care of this. The largest language models often don't use it, because they see most of their text only once.

Q! Why do skip connections help? | healthy-training
The layer calculates only a change, and this change is added to its input. If the layer has nothing useful to do, it gives something near zero, and the input goes on as it was. On the way back, the plus sign hands the gradient on without making it smaller. Before this idea, networks with 50 layers were often worse than networks with 20, even on the training data. Since then people have trained networks with hundreds of layers.

Q! What does Adam do that plain gradient descent doesn't? | optimisers
It keeps two averages for each weight. The first one is the average gradient, which smooths out the zigzag like a heavy ball. The second one is the average of the squared gradient. The step is the first divided by the square root of the second. So a weight whose gradients are always tiny still gets a step of a useful size. It costs two more numbers for each weight, and in return it works with little tuning on very different networks.

Q. What is the difference between Adam with an L2 penalty and AdamW? | optimisers
With an L2 penalty, the pull towards zero is part of the gradient, and so Adam divides it by its second average too. Weights with large gradients are then hardly pulled at all, which nobody wanted. AdamW leaves the gradient alone and makes every weight smaller by the same percentage at each step. This usually generalises better, and it is the normal choice for transformers.

Q. Why does the learning rate rise slowly at the beginning and fall later? | optimisers
At the beginning the weights are random, and Adam's averages are based on only a few steps. Large steps can then do damage that never heals. So the learning rate rises over the first few hundred or thousand steps, which is called warm-up. Later it falls, often along a cosine curve, because near the bottom of the valley large steps only jump from one side to the other.

Q. What changes when you make the batch larger? | optimisers, data-parallel
The gradient becomes less noisy, and the graphics card has more to do at the same time, so you get through the data faster. But there are fewer steps for the same amount of data, and so people usually raise the learning rate too. This works up to a certain size. Beyond it, the gradient is already so precise that more examples hardly change the direction, and you pay for calculations that bring nothing. A larger batch also needs more memory.

Q. What is gradient accumulation, and what do people get wrong with it? | fast-pytorch
If a batch of 64 doesn't fit on the card, you calculate the gradients for four batches of 16, let PyTorch add them up, and make one step at the end. You must divide the loss by four, or the gradient is four times too large. You must also call `zero_grad` only after the step and not after each part. If the parts contain different numbers of tokens, you should divide by the number of all the tokens together. And batch normalisation still sees only 16 examples at a time.

Q. What does an embedding layer do? | embeddings-and-position
It is a table with one row of numbers for each word or token, and it looks up the rows that are needed. In mathematics it would be a vector with a single 1, multiplied by a matrix, but looking up the row is much faster. The rows are weights and are trained like all the others. In each step only the rows that were used get a gradient.

Q. How many weights does a linear layer from 512 to 256 have? And a convolution with 3 × 3 windows from 64 to 128 channels? | neural-networks, cnn
The linear layer has $512 \cdot 256 = 131{,}072$ weights and 256 biases, together 131,328. For the convolution, each of the 128 new channels has a window of $3 \cdot 3 \cdot 64$ numbers and one bias. This makes $128 \cdot (576 + 1) = 73{,}856$. The size of the picture doesn't matter, because the same window slides over all of it.
:::

## When the training goes wrong

::: ask
Q! The loss doesn't fall at all. What do you do? | debugging-training
I would first try to learn ten examples by heart. If even this doesn't work, the program has a mistake, and more data or time won't help. Then I look at the inputs and labels exactly as the network gets them, because they are often mixed up or scaled in a strange way. After that I check the learning rate, whether the optimiser really has the weights of this model, and whether `zero_grad` and `step` are called. I change one thing at a time, or I won't know in the end what it was.

Q! What should the loss be at the very first step? | debugging-training, information
Before any learning, the network should give all the classes about the same probability. Then the cross-entropy is the logarithm of the number of classes. For 10 classes this is 2.3, and for a vocabulary of 50,000 tokens it is 10.8. If the first loss is much higher, the starting weights are too large. If it is much lower, the model can see the answer somewhere.

Q! The loss suddenly becomes `nan`. Where do you look? | debugging-training, number-formats
Usually the learning rate is too high, and the loss has jumped up a few steps before. Otherwise I look for calculations that have no result, such as the logarithm of zero, a division by zero, or the root of a negative number. A single broken example in the data is enough. With 16-bit numbers, large values can also run over the edge, and BF16 is safer there than FP16. Cutting off long gradients helps, but I would still want to know where the problem comes from. PyTorch can show the place if you turn on `torch.autograd.set_detect_anomaly(True)`.

Q! The training loss falls, and the validation loss rises. What do you do? | overfitting, healthy-training
This is overfitting. For the moment I keep the weights from the step with the best validation loss. After that I would try to get more data or change the examples a little at random, such as mirrored photos. Then come weight decay, dropout, and a smaller model. If the validation loss is bad from the very beginning, I would rather suspect that the two sets are different or that something is calculated differently for them.

Q. The validation loss rises, but the accuracy goes on getting better. How can this be? | metrics, information
The accuracy only counts on which side of the limit an answer is. The loss also looks at how sure the model was. If the model becomes more and more sure of itself, a few wrong answers with a probability of nearly 100% can push the average loss up, while a few more answers land on the right side. If I only need the class, I can live with this. If I need the probabilities, I would stop earlier or calibrate the model.

Q! What are the usual mistakes in a training loop in PyTorch? | pytorch, debugging-training
Forgetting `zero_grad`, so that the gradients of all the steps add up. Putting a softmax in front of `nn.CrossEntropyLoss`. Forgetting `model.eval()` and `torch.no_grad()` when you test, or forgetting to go back to `model.train()` afterwards. Subtracting a vector with the shape `(n,)` from one with the shape `(n, 1)`, which silently gives a table of $n \times n$ numbers. And adding up the loss itself for the statistics and not `loss.item()`, so that PyTorch keeps the whole history and the memory fills up.

Q. The graphics card is only busy 30% of the time. What do you do? | fast-pytorch, profiling-gpus
Probably it is waiting for the data. To check this, I train on the same batch again and again. If this is much faster, the loading is the problem. Then I use more worker processes, prepare the photos in advance, store them in a few large files, and copy the next batch while the card is still busy with this one. If the speed stays the same, I look with the profiler for many tiny operations, or for places where the program waits for a single number, such as `loss.item()` in every step.

Q! "CUDA out of memory." What do you do? | fast-pytorch, sharded-training
The simplest way is a smaller batch, with gradient accumulation if the size of the batch matters. BF16 cuts the memory for the activations roughly in half. Then there is activation checkpointing, which throws away some of the activations and calculates them again on the way back. It costs about a third more time. If the model itself is too large, I would train only small additions, as in LoRA, or divide it among several cards. And I would check that nothing is kept by mistake, for example a list of losses with their history.

Q. You run the same program twice and get different results. Is this a problem? | hypothesis-tests, experiment-tracking
A little of this is normal. The starting weights, the order of the data and dropout are random, and on a graphics card even the order in which numbers are added can change. I set the seeds of Python, NumPy and PyTorch, and I write them down. But I also train with several seeds, because the differences show how much a result is worth. If a new idea brings 0.3 points and the seeds alone make a difference of 0.5, I have learned nothing yet.

Q! The model was good in the notebook and is bad in the real system. Where do you look? | features-and-leakage, monitoring
Mostly I would compare the inputs. I take one example from the real system, send it through both programs, and see where the numbers begin to differ. Often a feature is calculated in two places, with a different unit or a different rule for missing values. This is called ==training-serving skew==. Then I ask whether the real inputs look like the training data at all, and whether there was a leak that made the notebook look too good.

Q. When would you use a model that has already been trained on something else? | cnn, fine-tuning
Nearly always when I work with pictures, text or sound, because the first layers have learned things that are useful everywhere, such as edges or grammar. With few examples I freeze the old layers and train only a new last layer. With more examples I then train everything with a small learning rate, so that the old knowledge isn't washed away. It helps the least if my data has little in common with the old data, but even then it is a better start than random numbers.
:::

## Pictures, sound and text

::: ask
Q! Why do we use convolutions for pictures and not ordinary layers? | cnn
A photo with 1,000 × 1,000 dots and three colours has three million numbers. One ordinary layer with a thousand neurons would need three billion weights. A convolution uses the same small window everywhere, so it needs only a few hundred or thousand weights. It also fits the task. An ear is an ear, whether it is in the left or the right corner, and the network doesn't have to learn this for each place again.

Q! How large is the output of a convolution? | cnn
If the picture is $n$ wide, the window $k$, the padding $p$ and the stride $s$, the output has the width $\lfloor (n + 2p - k)/s \rfloor + 1$. For example, a picture that is 224 wide, with a window of 7, a padding of 3 and a stride of 2, gives $\lfloor 223/2 \rfloor + 1 = 112$. The number of channels in the output is the number of filters.

Q. What is a receptive field, and how do you make it larger? | cnn
It is the part of the picture that can influence one number in a deeper layer. Two layers with 3 × 3 windows see 5 × 5 dots, and three of them see 7 × 7. It grows faster if you make the picture smaller on the way, with pooling or a stride of 2, or if you leave gaps in the window. If it is smaller than the thing that you want to recognise, the network can only see parts of it.

Q. What is a 1 × 1 convolution good for? | cnn
It doesn't look at the neighbours at all. At each place it mixes the channels, like a small ordinary layer that is used for every dot. With it you can turn 256 channels into 64 before an expensive layer, and back into 256 afterwards, which saves a lot of work.

Q. A model draws boxes around the cars in a photo. How do you measure whether a box is right? | metrics
You take the area that the two boxes share and divide it by the area that they cover together. This number is called ==intersection over union==, or IoU. It is 1 if they are the same and 0 if they don't touch. Often a box counts as right if the IoU is above 0.5. Then you can calculate precision and recall as usual. If the model draws several boxes around the same car, you keep the one with the highest score and remove those that overlap with it a lot.

Q. When is it harmful to change the training pictures at random? | healthy-training, cnn
When the change also changes the right answer. If you turn a 6 upside down, it is a 9. If you mirror a photo of a street sign, "turn left" becomes "turn right", and a mirrored text can't be read any more. In medicine, the colour of a sample may be what matters. So for every change I ask whether a person would still give the same answer.

Q! What is the problem with simple recurrent networks, and what do LSTMs do better? | rnn
A simple recurrent network writes its whole memory new at every step. On the way back through a hundred steps, the gradient is multiplied by nearly the same thing a hundred times, and then it either fades or explodes. So the network can't learn that the first word matters for the last one. An LSTM has a second memory to which it adds things, and it has gates that learn what to keep, what to forget and what to show. Information and gradients can travel along it for much longer.

Q! Why have transformers replaced recurrent networks for text? | attention, transformer
In a recurrent network, word 500 has to wait until the 499 before it are done, so a graphics card can't use its strength. And everything that the network knows about the beginning has to fit into one vector. With attention, each word can look at any other word directly, and all of them are processed at the same time during training. The price is that the work grows with the square of the length.

Q. How can a transformer look at a picture? | transformer
You cut the picture into small squares, for example 16 × 16 dots, and turn each square into a vector. These vectors are treated like the words of a sentence, with a position for each. Such a model is called a vision transformer. It doesn't know from the beginning that neighbouring dots belong together, so it needs more data than a convolutional network, or good training tricks. With enough data it is as good or better.

Q. How does a model learn that a photo and a sentence belong together? | embeddings-and-position
There is one network for photos and one for texts, and both give a vector of the same length. You take a few hundred pairs from the web at once. The vector of each photo should be close to that of its own sentence and far from all the others in the batch. This is contrastive learning, and the best-known model of this kind is called CLIP. Afterwards you can search photos with words, or recognise things for which nobody has written labels.

Q! How does a program turn speech into text? | transformer, attention
The sound is cut into short windows of about 25 milliseconds, and for each of them you calculate how strong every pitch is. This gives a picture with the time from left to right, which is called a ==spectrogram==. An encoder, usually a transformer, reads this picture. After that there are two common ways. In the first one, the network says for each moment one letter or "nothing", and letters that are repeated are put together. This is called ==CTC==. In the second one, a decoder writes the text like a language model and looks at the sound with its attention. The model Whisper works like this.

Q. How do you measure how good a speech recogniser is? | recursion-and-dp
With the ==word error rate==. You compare its text with the right one and count how many words were replaced, left out or added. This number is divided by the number of words in the right text, so it can even be above 100%. You find the smallest number of changes with the same table as for the edit distance. For a language in which one word can have many endings, counting letters is often fairer. And both texts should write numbers and punctuation in the same way before you compare them.

Q. How does a diffusion model learn to make pictures? | diffusion
You take real pictures and add noise to them, sometimes a little and sometimes so much that nothing can be recognised. The network sees the noisy picture and how much noise there is, and it has to say what the noise was. To make a new picture, you begin with pure noise and let the network remove a little of it, again and again. A description in words can be given to the network at each step, so that the picture goes in the right direction.
:::


## What does this picture tell you?

Sometimes the interviewer says nothing and only puts a drawing in front of you. Take your time. First say what the two axes show. You will notice more while you do it, and the other person can follow you. Then say what is strange about the picture, and only at the end what you think the reason is.

::: fig pictures
What would you say? Tap on the best answer.
:::

::: quiz
Q. How should an answer in an interview begin?
+ With the answer itself, in one sentence | Yes. The reason and an example can follow, and they know from the start where you are going.
- With the history of the method | By the time you get to the point, they have stopped listening.
- With everything that you know about the subject | It is hard to find the answer in it, and you run out of time.
Q. Somebody asks what a p-value of 0.03 means. Which answer is right?
+ If there were no effect, we would see a difference this large or larger in about 3 of 100 experiments | Yes. It describes a world without any effect.
- The probability that there is no effect is 3% | This is the most common misunderstanding. For this you would also have to know how likely an effect was before the test.
- The new version is 3% better | The size of the effect is a different number.
Q. "Our model finds fraud with an accuracy of 99.5%." What would you ask first?
+ How many of the payments are fraud | Yes. If it is only 0.5%, a program that never finds anything is just as good.
- Which kind of neural network it is | It may be interesting later, but it doesn't tell you whether the number is good.
- How long the training took | This says nothing about the quality.
Q. The loss of a network doesn't move at all. What is the best first step?
+ Try to learn ten examples by heart | Yes. If this fails, there is a mistake in the program, and you find it much faster with ten examples.
- Collect more data | The network doesn't even learn from what it has.
- Make the network deeper | This only gives you more places to look for the mistake.
Q. You are asked about something that you have never heard of. What do you do?
+ Say so, ask what it does, and then think aloud about how it could work | Yes. In the job you will meet new things every week, and they would like to see how you deal with them.
- Guess from the name and speak with confidence | The next question will show it, and then they doubt the other answers too.
- Change the subject to something that you know | They notice this as well.
:::
