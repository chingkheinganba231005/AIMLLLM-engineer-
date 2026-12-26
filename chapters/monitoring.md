---
needs: web-services, metrics, distributions
---
An ordinary program, once it is correct, stays correct. A model gets old. It has learned how the world looked on the day when its data was collected, and the world goes on. New products appear, people change their habits, prices rise, and a disease keeps everybody at home for a year. The model doesn't notice any of this. It goes on giving answers with full confidence, and they slowly become worse.

So the work isn't finished when the model is online. In this chapter we look at how you can see that something is wrong, before your customers tell you.

## The four numbers of every service

Begin with the things that you would watch for any server. How many requests are coming in? How many of them fail? How long do the answers take? And how full are the machine, the memory and the graphics card?

For the time of the answers, the average is a poor guide. If 99 requests take 50 milliseconds and one takes 10 seconds, the average is about 150, which describes none of them. People look at ==percentiles== instead. The p50 is the time within which half of all requests are finished, and the p99 is the time that 99% of them stay below. The slowest one percent sounds unimportant, but it isn't.

::: fig tail
The waiting times of many requests. The lower part shows what happens when one page needs the answers of several services.
:::

If a page has to ask 20 services, and each of them is slow in one percent of the cases, then about 18% of the pages are slow. So the rare case becomes an everyday experience.

The usual tools for this are ==Prometheus==, which collects the numbers from all the servers every few seconds, and Grafana, which draws curves from them. In your program you only have to count and to measure.

```py
from prometheus_client import Counter, Histogram, make_asgi_app

REQUESTS = Counter("requests_total", "All requests", ["result"])
TIME = Histogram("answer_seconds", "Time for one answer")

@app.post("/v1/predict")
def predict(question: Question) -> Answer:
    with TIME.time():
        answer = calculate(question)
    REQUESTS.labels(result="ok").inc()
    return answer

app.mount("/metrics", make_asgi_app())       # here Prometheus looks
```

## Waking somebody up

A curve that nobody looks at is useless. So there are rules that send a message when a number leaves its range. This is called an alert.

Good alerts are rare. If your phone rings ten times a night for nothing, you will ignore it when the building is really on fire. Send an alert only if a person has to do something at once, and write into the message what this is. Everything else can wait for a list in the morning.

Teams often agree on a goal, for example "99.9% of all requests are answered correctly within 500 milliseconds". This is called a ==service level objective==, or SLO. It also says how much may go wrong. With 0.1%, this is about 43 minutes in a month. As long as you are well below, you can release new versions boldly. If the 43 minutes are used up, you stop with new things and repair the old ones first.

## When the world changes

Now we come to what is special about models. There are two ways in which a model can get old.

In the first case, the inputs change. A bank has trained its model on customers between 30 and 60, and after an advertising campaign many students come. This is called ==data drift==. The rules of the world are still the same, but the model has to judge people of a kind that it has rarely seen.

In the second case, the rules themselves change. The same message that was harmless last year is now a new kind of fraud. This is called ==concept drift==, and it is more dangerous, because the inputs may look exactly as before.

::: fig drift
The values of one input during the training, and now. Move the second distribution and see what the measure says.
:::

The first kind can be measured without knowing the right answers. You compare the distribution of each input today with the one from the training. A common measure is the ==population stability index==, or PSI. You divide the range into ten bins and compare the shares.

$$\text{PSI} = \sum_{\text{bins}} (q - p) \ln \frac{q}{p}$$

Here $p$ is the share of a bin in the training data and $q$ is its share now. People often say that a value below 0.1 is harmless, and that above 0.25 you should have a look.

```py run
import numpy as np
rng = np.random.default_rng(0)

def psi(old, new, bins=10):
    edges = np.quantile(old, np.linspace(0, 1, bins + 1))[1:-1]
    count = lambda x: np.bincount(np.searchsorted(edges, x), minlength=bins)
    p = np.maximum(count(old) / len(old), 1e-4)
    q = np.maximum(count(new) / len(new), 1e-4)
    return ((q - p) * np.log(q / p)).sum()

training = rng.normal(45, 10, 20_000)              # the age of the customers
for name, now in [("same people, other day", rng.normal(45, 10, 2000)),
                  ("a little younger", rng.normal(42, 10, 2000)),
                  ("many students", np.r_[rng.normal(45, 10, 1400),
                                          rng.normal(21, 2, 600)])]:
    print(f"{name:24} PSI = {psi(training, now):.3f}")
```

A changed input doesn't always mean a worse model. If an unimportant input changes, nothing happens. So use such numbers as a hint and not as a proof.

## The answers arrive late

The most honest test is to compare the predictions with what really happened. Unfortunately you often learn it much later. Whether a customer pays back a loan is known after years, and whether a payment was a fraud after some weeks.

Until then you help yourself with signs that arrive earlier. Has the distribution of the predictions changed? If the model used to call 2% of the payments suspicious, and today it is 9%, something has happened, either in the world or in your data. Are people using the answers? Do they correct them? And you can let people check a small random sample every day, which gives you a true picture for little money.

A surprisingly large part of all trouble has nothing to do with the world. Somebody has changed a unit from rupees to dollars, a field is empty since the last update, or a table wasn't loaded in the night. So the same checks that you use for the training data, as in [[data-pipelines]], also belong in front of the running model.

## What to do then

If the model has become worse, look for the reason before you do anything. If it is a mistake in the data, repair the mistake. If the world has changed, train again with fresh data.

Some teams train every week, whether it is needed or not. This is simple, and it works well if the whole way from the data to the release is automatic. But the new model has to win against the old one on fresh data before it takes over. An automatic training without this test is dangerous, because one bad week of data would then ruin the model.

## Watching a language model

For applications with language models, everything above is still true, and a few things are added. Count the tokens that go in and out, because they are the bill. Look at the time to the first token and at the tokens per second. Count how often the model refuses, how often the output has the wrong form, and how often a tool fails. And store traces, as described in [[evals]], so that you can read what happened.

Keep an eye on the costs for each request and each customer. In many teams the largest bill comes from a small mistake, such as an agent that runs in circles, or a prompt that has grown to 30,000 tokens without anybody noticing.

```py run
def cost(tokens_in, tokens_out, price_in=1.0, price_out=4.0, cached=0.0):
    """Price of a request in cents. The prices are dollars per million."""
    fresh = tokens_in * (1 - cached) + tokens_in * cached * 0.1
    return (fresh * price_in + tokens_out * price_out) / 1e6 * 100

for name, args in [("a short question", (300, 200)),
                   ("with 10 passages", (6_000, 300)),
                   ("an agent with 25 steps", (25 * 20_000, 25 * 200))]:
    print(f"{name:24}{cost(*args):8.3f} cents,",
          f"with a cache {cost(*args, cached=0.9):7.3f}")
```

The prices in this program are only an example. But the relation is typical. One run of an agent can cost as much as hundreds of short questions, and most of it is for reading the same history again and again.

::: try
A model for loans has been running for six months. The PSI of the income is 0.31, the PSI of all the other inputs is below 0.05, and the share of rejected customers has risen from 20% to 34%. What could have happened, and what do you check first?
---
Only a single input has changed, and it has changed a lot. If other people were applying, you would expect to see it in the age or the job as well. So a mistake in the data is more likely than a change in the world. Perhaps the income is now given per month and not per year, or the field is empty for some of the customers and is filled with a zero.

Look at the distribution of the income, today and six months ago. If there is a second heap at one twelfth of the usual values, you have found it. Repairing this takes an hour, and a new training on the broken data would have made everything worse.
:::

::: quiz
Q. Why do people look at the p99 and not only at the average?
+ The average hides that some requests take extremely long | Yes. And with several requests per page, many users meet a slow one.
- The p99 is easier to calculate | It is a little harder, because you have to store the distribution.
- The average can't be shown as a curve | It can, but it tells you too little.
Q. A new kind of fraud appears, and the inputs look the same as before. What is this called?
+ Concept drift | Yes. The connection between the input and the right answer has changed.
- Data drift | Here, the inputs themselves would look different.
- Overfitting | This happens during the training and has nothing to do with the time.
Q. What is a good reason for an alert in the night?
+ A person has to do something at once | Yes. Everything else can wait until the morning.
- A number is higher than yesterday | Numbers go up and down all the time.
- A new user has registered | This is good news, but nobody has to get up for it.
Q. You train a new model automatically every week. What must happen before it is used?
+ It has to be at least as good as the old one on fresh data | Yes. Otherwise one bad week of data ruins everything.
- Nothing, since new data is always better | It may contain mistakes.
- The old model has to be deleted | You may need it again very soon.
:::
