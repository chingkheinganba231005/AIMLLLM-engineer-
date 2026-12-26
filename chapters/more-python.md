---
needs: classes
---
You now know enough Python to write any program you like. This chapter is about something else. When you open the code of a real machine learning project, you will see some ways of writing that have not come up yet, and they can make a simple program look like a foreign language. None of them is difficult. Most of them are short forms of things that you can already do, so in this chapter I will put the long form next to the short one.

## Building a list in one line

Very often you want to make a new list out of an old one. You know how to do that with a loop.

```py run
prices = [40, 25, 60]
doubled = []
for p in prices:
    doubled.append(p * 2)
print(doubled)
```

Python has a shorter way, which is called a ==list comprehension==.

```py run
prices = [40, 25, 60]
print([p * 2 for p in prices])
print([p for p in prices if p > 30])
print({p: p * 2 for p in prices})
```

Read it from the middle. For every `p` in `prices`, put `p * 2` into the new list. If there is an `if` at the end, only the values that pass the question are used. The last line does the same thing for a dictionary.

A comprehension is pleasant to read when it is short. When it has two loops and three conditions in it, please go back to an ordinary loop, because the next reader will thank you for it.

## Going through two things together

If you need the position as well as the value, `enumerate` gives you both. If you have two lists that belong together, `zip` takes one value from each of them at every step, in the way that a zip on a jacket brings one tooth from each side together.

```py run
names = ["Sana", "Leima", "Tomba"]
marks = [71, 84, 58]
for i, name in enumerate(names):
    print(i, name)
for name, mark in zip(names, marks):
    print(name, "has", mark)
```

You will see both in training loops all the time. The line `for step, (x, y) in enumerate(data):` counts the steps and at the same time takes each pair of input and answer apart.

## Sorting by what you care about

The function `sorted` puts numbers in order of size and text in order of the alphabet. For anything else, you tell it what to look at. You do that by handing it a function under the name `key`.

```py run
students = [("Sana", 71), ("Leima", 84), ("Tomba", 58)]
print(sorted(students))
print(sorted(students, key=lambda s: s[1]))
best = max(students, key=lambda s: s[1])
print(best)
```

For every student, Python calls the function, gets the mark, and then sorts by the marks. Add `reverse=True` to get the largest first. The functions `max` and `min` understand `key` as well, so you can ask for the student with the best mark without sorting anything.

## Taking values apart

You have seen that `x, y = point` gives two names to the two values of a tuple. A star collects whatever is left over.

```py run
first, *rest = [10, 20, 30, 40]
print(first, rest)

def add(*numbers):
    return sum(numbers)

print(add(1, 2, 3))
print(add(*rest))
```

In the `def` line, the star means "take as many arguments as the caller gives and put them in a tuple". In a call it does the reverse and spreads a list out into separate arguments. Two stars do the same for arguments with names and for dictionaries. When you see `Model(**config)`, somebody has a dictionary with the settings and hands all of them to `Model` in one go.

## Making values only when they are needed

Suppose you want to go through the numbers up to a hundred million. If you build a list of them first, it will fill several gigabytes of memory, and you only ever look at one number at a time. A ==generator== solves this. It is a function that hands over one value, goes to sleep, and wakes up again when you ask for the next one.

```py trace
def countdown(n):
    while n > 0:
        yield n
        n = n - 1

for x in countdown(3):
    print(x)
```

The word `yield` is like `return`, with the difference that the function is not over. It stays where it is with all its local variables, and the next time a value is needed it goes on from that place. If you step through the example, you will see the program jump back and forth between the loop at the bottom and the inside of `countdown`.

::: fig lazy
A list is made completely before you start to use it. A generator makes the next value when you ask for it and keeps none of the old ones.
:::

This is how large amounts of data are read when a model is trained. The files may hold hundreds of gigabytes, and a generator reads a small part, hands it over, forgets it, and reads the next. There is also a short form that looks like a list comprehension with round brackets, such as `sum(x * x for x in numbers)`.

A generator can be used only once. When it has handed out its last value it is empty, and a second loop over it will do nothing, without any warning. If you need the values twice, make a list.

## Wrapping a function in another function

Now and then you want to add the same extra behaviour to many functions. You may want to know how long each of them takes, for example. You could add the same lines to all of them, but it is nicer to write the extra part once and wrap it around any function you like.

```py run
def announce(work):
    def wrapped(*args):
        print(f"Starting {work.__name__}")
        result = work(*args)
        print("Finished")
        return result
    return wrapped

@announce
def add(a, b):
    return a + b

print(add(2, 3))
```

`announce` takes a function and gives back a new one that prints a line, does the original work, and prints another line. The sign `@announce` above `add` is short for `add = announce(add)`, so from then on the name `add` belongs to the wrapped version. A function that is used in this way is called a ==decorator==.

You will write decorators only from time to time, but you will use them a lot. `@dataclass` in the last chapter was one. In PyTorch you will write `@torch.no_grad()` above a function that should not keep track of its calculations, and in a web service you will write something like `@app.get("/predict")` above a function that should answer requests.

## Cleaning up after yourself

We used `with open(...)` so that a file would be closed whatever happened. The same word works for other things that have a beginning and an end. You can write your own with a generator and a decorator from Python's library, and this short example uses it to measure time.

```py run
import time
from contextlib import contextmanager

@contextmanager
def timer(name):
    start = time.perf_counter()
    yield
    seconds = time.perf_counter() - start
    print(f"{name} took {'less' if seconds < 5 else 'more'} than 5 seconds")

with timer("Adding"):
    total = sum(range(1_000_000))
print(total)
```

Everything before `yield` happens when the `with` block begins, and everything after it happens when the block ends. A thing that can be used with `with` is called a ==context manager==. The underscores in `1_000_000` are only there to help the eye. Python ignores them.

## Saying what type you expect

In newer code you will often see types written next to the names.

```py run
def average(numbers: list[float]) -> float:
    return sum(numbers) / len(numbers)

def find(name: str, table: dict[str, int]) -> int | None:
    return table.get(name)

print(average([2, 4, 9]))
print(find("Sana", {"Leima": 4}))
```

These are called ==type hints==. `numbers: list[float]` says that the function expects a list of floats, and `-> float` says that it returns a float. The hint `int | None` means that you will get either an int or `None`.

Python itself does not check the hints when the program runs, so you could pass in something else and nothing would stop you. They are there for people and for tools. Your editor can use them to suggest methods and to underline mistakes while you type, and there are programs that check a whole project, which we will use in [[projects-and-tests]].

## One trap with default values

There is a well-known trap in Python that sooner or later catches everyone, so it is better to see it here first.

```py run
def add_item(item, basket=[]):
    basket.append(item)
    return basket

print(add_item("rice"))
print(add_item("oil"))
```

You would expect the second basket to hold only the oil. But the default value, the empty list, is made once when Python reads the `def` line, and every call without a basket uses that same list. The usual cure is to write `basket=None` and to make a new list inside the function when it is `None`.

::: try
Here are the temperatures of a week. Using one comprehension each, make a list of the days that were hotter than 30 degrees, and a dictionary from day to temperature in Fahrenheit, which is `c * 9 / 5 + 32`. Then find the hottest day with `max` and a `key`.

```py run
days = ["Mon", "Tue", "Wed", "Thu", "Fri"]
temps = [29, 33, 31, 27, 30]
```
---
```py run
days = ["Mon", "Tue", "Wed", "Thu", "Fri"]
temps = [29, 33, 31, 27, 30]
print([d for d, t in zip(days, temps) if t > 30])
print({d: t * 9 / 5 + 32 for d, t in zip(days, temps)})
print(max(zip(days, temps), key=lambda pair: pair[1]))
```
:::

::: quiz
Q. What does `[n * n for n in range(5) if n % 2 == 1]` give?
+ `[1, 9]` | Yes. The odd numbers below 5 are 1 and 3, and their squares are 1 and 9.
- `[1, 9, 25]` | `range(5)` stops at 4, so the 5 is never reached.
- `[0, 4, 16]` | Those are the squares of the even numbers. The condition keeps the numbers whose remainder is 1.
Q. Why would you use a generator to read a file of 200 gigabytes?
+ It holds only a small part of the file in memory at a time | Yes. It reads a part, hands it over and forgets it before it reads the next one.
- It reads the disk faster than an ordinary loop can | The disk is no faster than before. What you save is memory.
- It keeps the whole file ready, so you can use it twice | It keeps nothing. After one pass a generator is empty.
Q. What does `@timer` above `def train():` mean?
+ `train = timer(train)` | Yes. The function is handed to `timer`, and the name now belongs to whatever `timer` gives back.
- `train` is called once and its time is measured at once | Nothing is run at this point. The function is only wrapped, and it runs when you call it.
- `timer` is a method of `train` | The two are separate functions. One receives the other as an argument.
Q. A function has the hint `x: int`, and you call it with `"7"`. What does Python do?
+ It runs the function with the text `"7"` | Yes. Hints are not checked while the program runs. A separate tool can check them before.
- It stops with a `TypeError` before the function starts | Python does not check hints. You might get a TypeError later, if the function tries to do arithmetic with the text.
- It turns the text into the number 7 for you | Python never changes a value because of a hint.
:::
