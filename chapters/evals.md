---
needs: prompting, hypothesis-tests, metrics
---
You change one sentence in your prompt, try three questions, and the answers look better. So you put the new version online. The next day a customer complains about something that used to work. This happens to everybody who works with language models, because every change moves everything at once, and three questions show almost nothing.

The remedy is a collection of tests that you can run after each change. In this field they are called ==evals==, short for evaluations. Building them is less exciting than writing prompts, but teams that have good evals make progress, and teams without them go round in circles.

## A collection of cases

Begin with 50 to 100 real cases. If your system is already in use, take them from the logs. If it isn't, write down what people will probably ask, and let a few friends try to break it. Each case has an input and a description of what a good answer must contain.

Read the answers yourself, all of them, and make notes about what is wrong. After fifty cases you will see that the mistakes fall into five or six groups, for example "invents a date", "too long", or "doesn't ask back when something is unclear". Count how often each group appears. Now you know what to repair first, and you know what your tests have to check.

Every time a user finds a new mistake, add this case to the collection. In this way it grows into the most precious thing in your project. You can exchange the model and rewrite the prompt, but the collection stays.

## Three ways to give marks

The best judge is a line of ordinary code. Is the output valid JSON? Does it contain the right order number? Is it shorter than 100 words? Does the program that was written pass its tests? Such checks are free, fast, and always give the same result. Use them wherever you can.

Some things can't be checked by code, such as whether an explanation is easy to understand. For these, people can give marks. This is slow and expensive, so you use it for a small part.

In between there is the ==LLM judge==. You ask a strong language model to compare the answer with a list of criteria. It works better than you might think, if you follow a few rules. Ask one question at a time, with a clear yes or no, for example "Does the answer mention the deadline?" and not "How good is this answer from 1 to 10?". Let the judge write its reasons first and the verdict at the end. And if it compares two answers, let it do so twice, with the order swapped, because judges tend to prefer the first one, and also the longer one.

## Checking the judge

A judge that is wrong is worse than none. So let a person and the judge look at the same 100 answers and compare the results. How often do they agree?

There is a trap. If 90% of the answers are good, a judge that always says "good" agrees with the person in 90% of the cases, and it is useless. The number that takes this into account is ==Cohen's kappa==. It is 0 if the agreement isn't better than chance, and 1 if it is perfect.

```py run
import numpy as np

person = np.array([1] * 90 + [0] * 10)          # 1 means good
lazy = np.ones(100, dtype=int)                  # always says good
useful = person.copy()
useful[[3, 17, 40, 95]] = 1 - useful[[3, 17, 40, 95]]    # four mistakes

def kappa(a, b):
    agree = (a == b).mean()
    chance = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return agree, (agree - chance) / (1 - chance)

for name, judge in [("lazy judge", lazy), ("useful judge", useful)]:
    agree, k = kappa(person, judge)
    print(f"{name:13} agrees in {agree:.0%}, kappa {k:.2f}")
```

As a rough guide, a kappa above 0.6 is usable and one above 0.8 is very good. If yours is lower, read the cases in which the two disagree. Often the instructions for the judge aren't clear, and sometimes two people wouldn't agree either.

## How sure can you be?

Your new prompt gets 84 of 100 cases right, and the old one got 80. Is it better? You know from [[hypothesis-tests]] that such a difference can be pure chance.

::: fig margin
A result of a test and the range in which the true value probably lies.
:::

With 100 cases, the uncertainty is about 8 percentage points in each direction. To see a difference of two points, you would need thousands of cases. But there is a way to see more with the same number. Both versions answer the same questions, so compare them case by case. Questions that both get right or both get wrong don't tell you anything. Only those count in which one is right and the other is wrong.

```py run
rng = np.random.default_rng(2)
hard = rng.uniform(0, 1, 250)                   # how hard each case is
luck = rng.uniform(0, 1, 250)                   # the same for both
old = (hard * 0.8 + luck * 0.2) < 0.80
new = (hard * 0.8 + luck * 0.2) < 0.84

print(f"old {old.mean():.1%}   new {new.mean():.1%}")
draws = rng.integers(0, 250, (5000, 250))       # the bootstrap
other = rng.integers(0, 250, (5000, 250))
apart = new[draws].mean(1) - old[other].mean(1)
pairs = new[draws].mean(1) - old[draws].mean(1)
for name, d in [("two separate groups", apart), ("case by case", pairs)]:
    low, high = np.percentile(d, [2.5, 97.5])
    print(f"{name:20} difference between {low:+.1%} and {high:+.1%}")
```

The data is the same in both lines. When we treat the two results as separate groups, the difference could also be zero or negative. When we compare case by case, it is clearly above zero.

A language model also gives different answers to the same question. So run each case several times if the temperature isn't zero, and take the average.

## As a part of the program

Evals belong next to the tests that you know from [[projects-and-tests]]. When somebody changes a prompt, the collection is run automatically, and the change is only accepted if nothing important got worse. How this is done is described in [[ci-cd-terraform]]. Since a complete run can take time and money, many teams use a small set of 30 cases for each change and the large one once a day.

## Looking at the running system

Tests before the start can't show everything, because users always do things that you haven't thought of. So keep watching afterwards.

For each request, store a ==trace==. It is a record of all the steps that belong to this request, with the prompt, the passages that were found, every tool call, the time, and the cost.

::: fig trace
The trace of one request. Tap on a step to see its details.
:::

Without a trace you would only know that an answer was slow or wrong. With it you can see which step was guilty. There are ready-made programs for this, for example Langfuse, LangSmith and Phoenix, and many of them use a common standard called OpenTelemetry.

Every week, take a random sample of these traces and read them. Give the users an easy way to say that an answer was bad, but don't rely on it, since only a few people press such buttons. Better signals are often hidden in what they do. Did they ask the same question again in other words? Did they copy the answer, or did they phone the support team afterwards?

## Public tests

When a new model comes out, the makers publish its results in famous tests such as MMLU, SWE-bench or GPQA. These numbers help you to choose two or three candidates. They don't tell you which model is best for your letters, your customers and your language. The questions of public tests may also have found their way into the training data, as we saw in [[pretraining-data]]. Trust your own collection more.

::: try
A judge gives marks to 200 answers. A person finds 40 of them bad. The judge finds 30 of these 40, and it also calls 16 good answers bad. How often do the two agree, and what is kappa?
---
```py run
person = np.array([0] * 40 + [1] * 160)
judge = np.array([0] * 30 + [1] * 10 + [0] * 16 + [1] * 144)
print("agree {:.0%}, kappa {:.2f}".format(*kappa(person, judge)))
```

They agree in 87% of the cases, which sounds very good. Kappa is only about 0.6, because so many answers are good anyway. If it is important for you to find the bad ones, look at the recall as well. The judge has missed ten of forty.
:::

::: quiz
Q. What is the first step when you build evals?
+ Collect real cases, read the answers yourself, and note what is wrong | Yes. Only then do you know what the tests have to check.
- Choose the best LLM judge | A judge needs clear questions, and you don't have them yet.
- Look up the results of public tests | They say little about your own task.
Q. When is an LLM judge the wrong choice?
+ When a line of code can check the same thing | Yes. Code is free, fast and always gives the same verdict.
- When the answers are longer than one sentence | Judges can read long answers.
- Never | It makes mistakes, so use it only where you need it.
Q. 95% of the answers are good, and a judge agrees with a person in 95% of the cases. What do you know?
+ Very little, because a judge that always says "good" would reach the same | Yes. You need kappa or the recall for the bad answers.
- The judge is excellent | It could be worthless.
- The person has made mistakes | This may be, but the number doesn't show it.
Q. Why do we compare two versions on the same questions, case by case?
+ The difficulty of the questions cancels out, and smaller differences become visible | Yes. Only the cases in which the two differ tell us something.
- It is cheaper, because only half of the questions are needed | Both versions still have to answer all of them.
- Otherwise the judge gets confused | The judge doesn't notice how you calculate the result.
:::
