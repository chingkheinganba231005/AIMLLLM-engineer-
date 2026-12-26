---
needs: inside-the-machine
---
A waiter in a restaurant takes the order of the first table and brings it to the kitchen. He doesn't stand there for twenty minutes until the food is ready. He goes on to the second table, then to the third, and when a dish is done he carries it out. One waiter can look after ten tables in this way, because most of the time each table needs nothing from him.

A program that talks to other computers is in the same position. It sends a question to a website, a database or a language model, and then it waits. The waiting can take a thousand times longer than the work itself. In the first half of this chapter you will learn how one Python program can look after many slow conversations at once. In the second half you will learn how to find out where a program really spends its time, because most people guess wrong.

## Waiting without standing still

::: fig waiter
Four requests. The solid parts are work, and the faint part between them is waiting for an answer from somewhere else.
:::

In Python, this style of programming is called ==asynchronous==, or async for short. Two words belong to it. You write `async def` in front of a function that may have to wait, and inside it you write `await` at each place where the waiting happens. The word `await` tells Python: I have to wait here, so please do something else in the meantime, and come back to me when the answer has arrived.

```py name:ask.py
import asyncio
import time

async def ask(question):
    await asyncio.sleep(1)          # stands for a slow server
    return f"answer to {question}"

async def main():
    start = time.perf_counter()
    for q in ["A", "B", "C"]:
        await ask(q)
    print(f"one by one: {time.perf_counter() - start:.1f} s")

    start = time.perf_counter()
    answers = await asyncio.gather(ask("A"), ask("B"), ask("C"))
    print(f"together:   {time.perf_counter() - start:.1f} s")
    print(answers)

asyncio.run(main())
```

```out
one by one: 3.0 s
together:   1.0 s
['answer to A', 'answer to B', 'answer to C']
```

In the first part, we wait for each answer before we ask the next question, and that takes three seconds. In the second part, `asyncio.gather` starts all three and waits until all of them are finished. The three waits overlap, so it takes one second.

The part of Python that keeps track of who is waiting for what is called the ==event loop==. It is the waiter. It runs one function until that function reaches an `await` where it has to wait, then it looks for another function that can go on, and so forth. The call `asyncio.run` starts the loop.

There is only one waiter, though. If a table asks him to sit down and peel ten kilos of potatoes, all the other tables go hungry. In the same way, if an async function does a long calculation, or uses an ordinary function that waits, such as `time.sleep`, then the whole program stands still. Inside async code you need libraries that were made for it, like `httpx` or `aiohttp` for web requests.

Two mistakes are very common. The first is to forget the `await`. Then you don't get the answer, you only get an object that could produce it, and Python prints a warning that something "was never awaited". The second is the one from the last paragraph, a slow piece of ordinary code that blocks the loop.

## Not too many at once

If you have ten thousand documents and you want to send each of them to a language model, you should not start ten thousand requests in the same moment. The service would refuse most of them. Use a ==semaphore==, which works like a fixed number of keys at a hotel desk. Whoever wants to go in needs a key, and when all keys are out, the next one has to wait.

```py name:many_requests.py
import asyncio
import random

desk = asyncio.Semaphore(8)            # at most 8 at a time

async def ask_politely(client, question):
    async with desk:
        for attempt in range(5):
            try:
                return await client.ask(question)
            except TooManyRequests:
                pause = 2 ** attempt + random.random()
                await asyncio.sleep(pause)
    raise RuntimeError("the service did not answer")
```

Look at what happens when the service says that it is too busy. We wait one second and try again, then two seconds, then four, then eight. This is called ==exponential backoff==. The bit of random time is there so that a thousand programs which were all refused at the same moment don't all come back at the same moment too. You will write this piece of code, or something close to it, in nearly every project that uses a language model through the internet.

## Async, threads or processes?

| Your program is slow because it | Use |
|---|---|
| waits for many network requests, and the library supports async | async |
| waits, but the library is an ordinary one | threads |
| does heavy calculations in Python | processes |
| does heavy calculations with arrays | NumPy or PyTorch, perhaps on a GPU |

## Measure first

Now to the second question. Your program takes ten minutes, and you would like it to take one. Where do you begin?

Most people look at the code and pick the part that looks complicated. They spend a day on it and make it twice as fast, and then the program takes nine minutes and fifty seconds, because that part had only ever needed twenty seconds. Always measure first.

For a single piece of code, take the time before and after it, as we have done a few times already with `time.perf_counter()`. For a whole program, use a ==profiler==. It watches the program while it runs and makes a list of how much time was spent in each function. Python has one built in, and you can use it without changing your code.

Here is a program that makes sixty thousand words tidy, counts them, and collects the ones that appear only once.

```py name:words.py
import random

def clean(words):
    return [w.strip().lower() for w in words]

def count(words):
    result = {}
    for w in words:
        result[w] = result.get(w, 0) + 1
    return result

def rare(words, counts):
    found = []
    for w in words:
        if counts[w] == 1 and w not in found:
            found.append(w)
    return found

def main():
    rng = random.Random(0)
    words = [f" Word{int(rng.random() ** 2 * 60000)} "
             for _ in range(60000)]
    words = clean(words)
    counts = count(words)
    print(len(rare(words, counts)), "rare words")

main()
```

And here is what the profiler said about it.

```out
$ python -m cProfile -s cumtime words.py
19730 rare words
   260628 function calls in 3.058 seconds

   ncalls  tottime  cumtime  function
        1    0.036    3.053  words.py:19(main)
        1    2.919    2.928  words.py:12(rare)
        1    0.025    0.047  words.py:3(clean)
        1    0.016    0.033  words.py:6(count)
    60017    0.017    0.017  {method 'get' of 'dict'}
    60000    0.011    0.011  {method 'lower' of 'str'}
```

The column `ncalls` says how often a function was called. `tottime` is the time spent in the function itself, and `cumtime` also includes the functions that it called. Almost the whole three seconds were spent in `rare`. It would have been a waste of time to work on anything else.

Now look at `rare` with the eyes of [[speed-of-programs]]. There is a hidden loop in `w not in found`, because `found` is a list. And the check isn't even needed, since a word that appears once can't be found twice. After I removed it, the profiler showed this.

```out
19730 rare words
   260628 function calls in 0.100 seconds
```

The program is thirty times faster, and only a few letters were deleted. Not every program holds such a present for you, but it happens more often than you would think.

When a program has been running for hours and you wonder what it is doing, the tool `py-spy` can look into it from outside, without stopping it. For memory there is a module called `tracemalloc`, which tells you which lines of your program asked for the most of it. And for programs that use a GPU there are special profilers, which we will need in [[profiling-gpus]].

## The part that you can't speed up

Suppose that a job takes one hour. Fifty minutes of it can be spread over many processors, and ten minutes can't, because the steps have to be done one after another. How fast can the job get? Even with a million processors, the ten minutes remain. So it can never be more than six times faster.

This is called ==Amdahl's law==. If a fraction $p$ of the work can be shared among $n$ workers, the job becomes this many times faster:

$$\text{speed-up} = \frac{1}{(1 - p) + \dfrac{p}{n}}$$

The time that is left has two parts. The part $1 - p$ stays as it was, and the part $p$ is divided by the number of workers.

::: fig amdahl
Change how much of the work can be shared, and see how soon more workers stop being useful.
:::

This little formula has a lot to say in the later parts of the book. People buy eight graphics cards and find that their training is only four times faster, because the cards wait for the data to be loaded or for messages from each other. When that happens, more cards don't help. You have to find the part that isn't shared and make that part smaller.

::: try
A training step takes 200 milliseconds. Loading the data takes 80 of them, and the calculation on the GPU takes 120. You can buy a GPU that calculates four times faster. Work out by hand how long the step will take and how much faster that is. Then think of something cheaper.
---
With the new GPU the calculation takes 30 milliseconds, so the step takes 80 + 30 = 110. That is only 1.8 times faster, although the card is four times faster. The cheaper idea is to load the next piece of data while the GPU is still busy with the current one. If the two overlap completely, the step takes 120 milliseconds with the old card. With both improvements it takes 80, because then the loading is what you wait for.
:::

::: quiz
Q. What does `await` tell Python?
+ This function has to wait here, so other functions may run in the meantime | Yes. The event loop goes on with something else and returns when the answer is there.
- Stop the whole program until the answer has arrived | That is what an ordinary waiting function does. The point of `await` is to avoid it.
- Run this line on another core of the processor | Async code runs on one core. It wins time because the waits overlap.
Q. You use `time.sleep(5)` inside an async function. What happens?
+ Everything stands still for five seconds | Yes. The ordinary `sleep` doesn't give control back to the event loop. You need `await asyncio.sleep(5)`.
- Only this function waits, and the others go on | This is what `await asyncio.sleep(5)` does. The ordinary one blocks the only waiter there is.
- Python stops with an error | There is no error, and so this mistake is easy to miss. The program is only much slower than it should be.
Q. A program takes 100 seconds, and one function uses 5 of them. You make it ten times faster. How long does the program take now?
+ 95.5 seconds | Yes. The function now takes half a second, and the other 95 seconds are as before. This is why you measure first.
- 10 seconds | Only that one function became faster. Most of the time was spent elsewhere.
- 50 seconds | You can't win more than the 5 seconds that the function used in the first place.
Q. 90 percent of a job can be shared among workers. What is the largest speed-up you can hope for?
+ 10 times | Yes. The remaining tenth is never shared, so the job can't take less than a tenth of the time.
- As much as you like, if you have enough workers | The part that can't be shared stays, however many workers there are.
- 90 times | Look at the part that can't be shared. One tenth remains, and 1 divided by a tenth is 10.
:::
