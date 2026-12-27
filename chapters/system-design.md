---
needs: monitoring, cloud, rag, metrics
---
You now know all the single parts. In a real project, and in many job interviews, somebody comes and says a sentence such as "We want to recommend videos to our users. How would you build this?" There is no right answer that you could learn by heart. But there is a good order in which to think, and in this chapter we go through it with one example.

## First ask, then build

Most projects that fail don't fail because of the model. They fail because the right thing was never made clear. So begin with questions.

What is the goal, and how will we notice that we have reached it? "Better recommendations" isn't a goal. "People come back more often in the next month" is one. This number is what the company cares about, and it is often far away from the numbers of the model, such as the AUC. You need both, and you should know that they can point in different directions. A model that shows only shocking videos gets many clicks, and after three months the users are gone.

What happens today, without a model? Perhaps an editor chooses the videos by hand. What does a mistake cost? For a film it is nothing, and for a medicine it can be a life. Who uses the system, and what do they do with the answer?

And finally, do we need machine learning at all? If you show everybody the ten most popular videos of the day, you may already have half of the possible profit, and it takes one afternoon. Always build this simple version first. It is your baseline, and it is also what you fall back on when the clever system breaks.

## The numbers on the back of an envelope

Before you draw anything, calculate roughly how large the problem is. A system for a hundred users looks different from one for a hundred million.

::: fig size
How many machines do you need? The peak is the busiest hour, compared with the average.
:::

Such an estimate doesn't have to be exact. It is enough to know whether you need one machine, ten or a thousand. A day has 86,400 seconds, and for a rough calculation you can take 100,000. So a million requests per day are only about ten per second, which is much less than most people expect.

```py run
def estimate(users, per_day, items, size, busy=3):
    average = users * per_day / 86_400
    print(f"{average:,.0f} requests per second on average,",
          f"{average * busy:,.0f} in the evening")
    print(f"vectors for {items:,} items with {size} numbers:",
          f"{items * size * 4 / 1e9:.1f} GB")
    print(f"clicks in a year at 100 bytes each:",
          f"{users * per_day * 5 * 365 * 100 / 1e12:.0f} TB")

estimate(users=5_000_000, per_day=8, items=10_000_000, size=128)
```

## The data

Where does the knowledge come from? For the videos it is the history, with everything that people have watched, skipped and liked. Ask what the label is. Is a click a good sign? Many clicks come from a misleading picture, and people leave after five seconds. "Watched at least half of it" is a better label.

Then think about leakage. For each example in the training, you may use only what was known at that moment. If you use the total number of views of a video, which includes the views of the following week, the test will look wonderful and the real system won't work.

The same numbers must be calculated in the same way during the training and later in use. This sounds obvious and goes wrong all the time, because the training is written in Python by one person and the server in Java by another. The error is called ==training-serving skew==. A ==feature store== is a tool that helps against it. Each input is defined once, and both sides get it from the same place.

## In two steps

There are ten million videos, and a user should see twenty of them within 200 milliseconds. A good model can't look at ten million videos in this time. So large systems work in stages. A cheap method throws away nearly everything, and an expensive one looks at the rest.

::: fig funnel
The way from ten million videos to the twenty that are shown. Tap on a stage.
:::

You know all the parts already. In the first stage, users and videos are vectors, and an approximate search finds the closest ones, as in [[rag]]. The ranking is done by a model that knows many details about the user, the video and the situation, often with boosted trees or a neural network. At the end there are plain rules. No more than two videos by the same person, nothing that the user has already seen, and nothing that is forbidden for children.

This plan of a coarse search and a careful ranking appears again and again. Search engines work like this, shops do, and so does a language model that answers questions about documents.

## Now or in advance?

Do you have to calculate the answer at the moment when it is needed? For some things, no. The list of similar videos for each video can be calculated once every night and stored in a table. This is called batch prediction. It is cheap and simple, and nothing can be slow at the moment of the request. But it doesn't know what the user has done in the last five minutes.

Many systems mix the two. The vectors of the videos are calculated every hour, and only the last step happens live. As a rule, calculate in advance whatever you can, and do live only what really has to be fresh.

Think also about the bad day. What does the user see when the ranking model doesn't answer? If you show the popular videos of the day, nobody notices anything. If you show an error, everybody does. A good system gets worse gently and doesn't break.

## The circle

A model that decides what people see also decides what it will learn from. If it never shows a video, nobody can click on it, and the model concludes that nobody likes it. In this way it becomes more and more sure of its own prejudices. This is called a ==feedback loop==.

The remedy is a little curiosity. For a small share of the requests, for example 1%, you show something random or something new. It costs a bit of profit today, and it gives you honest data for tomorrow.

To find out whether the whole thing helps, you compare it with the old system in an A/B test, as you learned in [[hypothesis-tests]]. Then you watch it, as described in [[monitoring]], and the work begins again from the start.

## A second example, much shorter

"We want an assistant that answers the questions of our employees about the company's rules." Let us go through the same steps.

| Question | Possible answer |
|---|---|
| Goal | fewer emails to the HR office, and no wrong answers about holidays or pay |
| Without a model | a page with the 20 most common questions, which already solves a part |
| Size | 3,000 employees, perhaps 500 questions a day, so one machine or a paid service is plenty |
| Data | 400 documents, some of them out of date, so the first task is to clean them up |
| Method | search in the documents, then a language model that names its sources |
| Rights | a manager may see different documents from a trainee, so the search must check this |
| Test | 100 real questions with the right passage, before and after each change |
| Bad day | if nothing is found, say so and give the address of the office |

Notice how little of this is about the choice of the language model.

## In an interview

You usually have 45 minutes. Use the first ten for questions and for the numbers, even if it feels slow. Say aloud what you assume. Draw the simplest system that works, from left to right, and explain it. Then ask which part you should go into.

Interviewers don't want to hear the most modern method. They want to see that you know why you choose something and what you give up for it. "I would begin with boosted trees, because they are fast and we have only tables. If we see that the text of the description matters, I would add vectors for it" is a very good answer. And speak about the things that beginners forget, namely how you will notice that something is wrong, and what happens then.

You find eleven more tasks of this kind, each with a short plan, in [[system-questions]].

::: try
A fruit company wants to find damaged mangoes. A camera above the conveyor belt takes a photo of each fruit, ten per second, and a small arm pushes the bad ones off the belt half a second later. The factory has no reliable internet. Design the system in ten sentences.
---
The goal is that few bad mangoes reach the customers and that few good ones are thrown away, and the company has to say which of the two is more expensive. Today people sort by hand, so their error rate is the baseline.

Ten photos per second and an answer within half a second is easy for a small convolutional network, and it has to run on a small computer in the factory because of the internet. There are probably only a few thousand photos, so we begin with a network that was trained on a large collection and replace the last layer. The people who sort today give us the labels, and for a part of the photos two of them judge the same fruit, so that we know how often people agree.

The light and the camera must be fixed, because otherwise the photos change from the morning to the evening. During the first weeks the system only makes suggestions and people check them. Later, ten random fruits per hour are still checked by hand. If the computer fails, the belt goes to the old place where people sort. Once a week the difficult photos are copied and used for the next training.
:::

::: quiz
Q. What should you build first?
+ The simplest version that could work, even without a model | Yes. It is the baseline, and it helps on the day when the model fails.
- The most modern model | You wouldn't know whether it is worth its cost.
- The dashboard for the monitoring | You will need it, but first there must be something to watch.
Q. A service has two million requests per day. How many are this per second?
+ About 23 on average | Yes. Two million divided by 86,400. In the evening it may be three times as many.
- About 2,000 | A day has many more seconds than one might think.
- Less than one | It is a little more than that.
Q. Why do large recommendation systems work in stages?
+ A good model is too slow to look at millions of things for each request | Yes. A cheap search leaves only a few hundred for it.
- So that several teams can work on it | This may be a nice side effect.
- Because the data is stored in several databases | The stages would be needed even with a single one.
Q. Why does a system show something random to a small share of the users?
+ It learns about things that the model would never have shown | Yes. Without this, the model only confirms what it already believes.
- To surprise the users | They may be surprised, but this isn't the reason.
- To save calculations | The saving would hardly be noticed.
:::
