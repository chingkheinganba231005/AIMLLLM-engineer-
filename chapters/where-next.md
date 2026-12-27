---
needs: system-design, system-questions
---
You have come a long way. In the first chapters you learned what a variable is, and a hundred chapters later you know how a large model lets a small one write ahead. If you have worked through the exercises, you now understand more about these machines than most people who use them every day.

But understanding isn't the same as being able to do it. Nobody has learned to swim from a book, and nobody gets hired because of the chapters that they have read. What you need now is practice, and something that you can show to others. This last chapter is about how to get both.

## Choose a direction

The field has become so large that nobody can be good at everything. Companies look for people with different strengths, and it helps to know which direction attracts you.

::: fig role
Different jobs and what they need. Tap on one.
:::

You don't have to decide for your whole life. Choose the direction that you would enjoy even on a rainy Tuesday, go deep there, and stay curious about the rest.

## Build things

One finished project is worth more than ten that you have begun. It doesn't have to be original, and it doesn't have to be large. But it must be yours, it must work, and you must be able to explain every decision in it. Here are some ideas that follow the parts of this book.

| Project | What you show with it |
|---|---|
| Predict something that you care about from a public table, such as the delay of trains or the price of rice, and put it online | clean data, honest testing, a running service |
| Write a tokeniser and a small GPT for your own language, and train it on texts that you have collected yourself | the whole way from the text to the model |
| Repeat one figure of a famous paper on a small scale, and write down where your result is different | careful work and honesty |
| Build an assistant that answers questions about the documents of a club or a school, with a collection of a hundred test questions | search, prompts, evals |
| Write a fast kernel for one operation, first in CUDA and then in Triton, and explain with the roofline model why it isn't faster | knowledge of the hardware |
| Serve an open model with vLLM, test it with more and more users, and show at which point it breaks | serving, measuring, costs |

Three of them, done well, are enough for an application.

For each project, write a page that a stranger can read in three minutes. What is the problem? What did you do? How good is it, compared with something very simple? What doesn't work? Put a picture at the top. People who hire look at dozens of such pages, and nearly all of them say only that everything is wonderful. The sentence "it fails for long texts, and I think that this is the reason" will be remembered.

## Work with others

Take part in a project that others use. Every large library has a list of small tasks for beginners. Start with a mistake in the documentation or a missing test. You will learn how a professional code base looks, how people discuss a change, and how to take criticism without being hurt. A few accepted changes in a well-known library say more about you than any certificate.

Find one or two people who are learning the same things. Explain a chapter to each other every week. You will notice very quickly which parts you have only read and which ones you have understood.

## The interviews

Most companies have several rounds, and each of them tests something else. The last five chapters follow these rounds. In one of them you write a program while somebody is watching, and you can practise this with [[leetcode]]. In another one the program is a piece of machine learning, as in [[ml-coding]]. Then there are conversations about models and mathematics, for which you have [[ml-questions]] and [[llm-questions]]. For many positions you also have to design a system, as in [[system-questions]]. And often there is a conversation about a project of yours, in which they dig until you no longer know the answer. This isn't mean. They want to see how you think at this point.

Ask the company in advance which rounds there will be. This is a normal question, and they will tell you. How you prepare then depends on the time that is left.

| Time left | What to do |
|---|---|
| three months | one question from LeetCode each day, two tasks from [[ml-coding]] each week, and most of your time for your own project |
| two weeks | the groups of questions that still feel hard, twenty answers aloud every evening, and two design plans on paper |
| two days | the numbers at the beginning of [[llm-questions]], your own project told in one minute and in ten, and the questions that you want to ask them |
| the evening before | nothing new. Check the link, the camera and the microphone, and go to bed early |

Practise aloud, if you can with another person who asks the questions. An answer that is clear in your head can fall apart when you say it for the first time.

If you don't know something, say so, and then say how you would find out. "I haven't used this, but I would expect that the memory is the limit here, because each weight is used only once" is a wonderful answer.

You will get rejections, and most of them will come without a reason. This happens to everybody, even to very good people. Write down each question that you couldn't answer, learn it on the same evening, and go to the next one.

## Staying up to date

Every week there is a new model, a new method and a new reason to feel that you are too late. You don't have to follow all of this. Most of the news will be forgotten in three months. What you have learned in this book changes slowly. Matrices, gradients, attention, memory and honest testing will still be there in ten years, and new things are nearly always a new combination of them.

So choose two or three sources that you trust, read them once a week, and ignore the rest. When something new appears, ask the questions that you now know. What is the bottleneck that it removes? What does it cost? What was it compared with? Once a month, read one paper properly, and once in a while, rebuild one.

## A plan for the next months

If you don't know where to begin, take this one and change it as you like.

1. In the first month, go back to the chapters in which you skipped the exercises, and do them.
2. In the second and third month, build your first project and put it online.
3. After that, choose your direction, and do the second project in it. During this time, solve one question from [[leetcode]] each day, for not more than half an hour.
4. In the fifth month, look for a library that you use and make your first contribution.
5. Then begin to apply, even if you don't feel ready. Nobody ever does.

Be patient with yourself. There will be weeks in which nothing works and everybody else seems to be faster. They have such weeks as well, and they only don't talk about it.

Models will go on getting better, and they will write more and more of the code. This makes it more important, and not less, that there are people who know what happens inside, who can see when an answer is wrong, and who ask whether a thing should be built at all. I hope that this book has helped you to become one of them.

::: try
Take a sheet of paper and write down three things. Which chapter was the hardest for you? Which one made you want to go on reading late at night? And what is the smallest project that would join the two?
---
There is no answer here, because only you can know it. But put the paper somewhere where you will see it tomorrow, and spend one hour on the project before the end of this week.
:::

::: quiz
Q. What helps the most in an application?
+ A few finished projects that you can explain in every detail | Yes. They show that you can bring something to an end.
- A long list of courses | It shows what you have heard, and not what you can do.
- A project that promises more than it can do | The first question in the interview will show it.
Q. In an interview, you don't know the answer. What do you do?
+ Say that you don't know, and think aloud about how you would find out | Yes. This is often more interesting for them than a right answer.
- Invent something that sounds good | They usually notice it, and then they don't believe the rest either.
- Say nothing and wait for the next question | They can't see how you think.
Q. Every week a new method is announced. How do you deal with it?
+ Follow a few good sources, and look more closely only when something lasts | Yes. The foundations change much more slowly than the news.
- Try out every one of them at once | You would never finish anything.
- Ignore everything that is newer than this book | Some of it will be important, so look at it now and then.
Q. What should the page about your project also contain?
+ What doesn't work, and why you think so | Yes. This shows that you have tested it honestly.
- Only the best results | Everybody does this, and nobody believes it.
- The complete code | It belongs in the repository, and the page should explain it.
:::
