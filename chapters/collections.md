---
needs: functions
---
So far each of our variables has held one value. Real programs deal with many values at once, such as the marks of a whole class, the words of a book or the dots of a photo. Python gives you four ways to keep many values together, and they are good at different things. If you pick the right one, the rest of the program often becomes short and easy, so it is worth getting to know all four.

## Lists

A ==list== keeps values in order. You write it with square brackets.

```py run
marks = [72, 65, 90, 48, 81]
print(marks[0])
print(marks[1])
print(marks[-1])
print(len(marks))
```

To get one value out of the list, you write its position in square brackets after the name. The position is called the ==index==. As with `range`, the counting starts at 0, so `marks[0]` is the first value and `marks[1]` is the second. If you use a minus sign, Python counts from the end, so `marks[-1]` is the last one. The function `len` tells you how many values there are. The list has five values, so its last index is 4, and `marks[5]` would give you an `IndexError`.

You can also take out a piece of a list, which is called a ==slice==. You write where the slice starts and where it stops.

::: fig slice
The easiest way to read a slice is to imagine that the numbers sit on the lines between the boxes. You cut at the two lines and keep what is in the middle.
:::

This picture also explains the odd rule that the last number is left out. If you cut at line 1 and at line 4, you keep the three boxes in between, and 4 - 1 is 3. The length of a slice is the difference of the two numbers. Another nice thing is that `marks[0:2]` and `marks[2:5]` fit together without a gap and without sharing a box. If you leave out the first number, Python starts at the beginning, and if you leave out the second, it goes on to the end. So `marks[:2]` means the first two values, and `marks[2:]` means all the rest.

A list can be changed after you have made it.

```py run
queue = ["Ibemhal", "Sana"]
queue.append("Chaoba")        # put at the end
queue.insert(0, "Thoibi")     # put at position 0
queue[1] = "Memcha"           # replace one
print(queue)
first = queue.pop(0)          # take out position 0
print(first, "has left")
print(queue, "Sana" in queue)
```

Words like `append` and `pop` are functions that belong to the list. You write the list, a dot, and then the name of the function. A function that belongs to a value like this is called a ==method==, and in [[classes]] you will learn to make your own.

## One list with two names

You know from [[first-python]] that a name is only a label on a value. With lists this has a consequence that surprises people.

```py trace
a = [1, 2, 3]
b = a
b.append(4)
c = a.copy()
c.append(5)
print(a, b, c)
```

The line `b = a` did not make a second list. It put a second label on the same list, so when we added 4 through the name `b`, we saw the change through the name `a` as well. This never came up with numbers, because a number can't be changed. You can only move the label to another number. A list can be changed, so it matters whether two names share one list. When you want a separate list, ask for one with `copy`.

The same thing happens when you hand a list to a function. The function gets a label on your list and not a copy of it, so if it changes the list, you will see the change after the call. Sometimes that is what you want, and sometimes it causes a mistake that takes an afternoon to find.

## Tuples

A ==tuple== is like a list that can't be changed. You write it with round brackets, or often with no brackets at all.

```py run
point = (3, 5)
x, y = point
print(x, y)
red = 200, 30, 30
print(red[0], len(red))
```

You might ask why anybody would want a list that can do less. A tuple is good for a few values that belong together and have a fixed meaning, like the two coordinates of a point or the red, green and blue of a colour. Because it can't change, you can hand it around without worrying that somebody will alter it. When a function returned two values in the last chapter, it was really returning one tuple. In machine learning you will meet tuples most often as the shape of a table of numbers, for example `(1000, 28, 28)` for a thousand pictures that are 28 dots high and 28 dots wide.

## Dictionaries

Suppose you want to find the phone number of a friend. In a list you would have to know the position, or go through all the entries from the start. A paper phone book is better, because you look up the name and the number is next to it. A Python ==dictionary== does this. It keeps pairs, and each pair has a ==key==, which is what you look up, and a value, which is what you get.

```py run
stock = {"rice": 20, "dal": 8, "oil": 3}
print(stock["dal"])
stock["salt"] = 12
stock["oil"] = stock["oil"] - 1
print(stock)
print("sugar" in stock)
print(stock.get("sugar", 0))
```

You write a dictionary with curly brackets, with a colon between each key and its value. Asking for a key that isn't there, like `stock["sugar"]`, gives a `KeyError`. When you are not sure, ask with `in` first, or use `get`, which lets you say what you would like to have in case the key is missing.

A dictionary finds a key quickly even when it holds millions of them, and it takes about the same time as with ten. You will see how it manages that in [[stacks-queues-hashing]].

One of the most common uses of a dictionary is counting. The program below counts how often each word appears. It is worth stepping through, because language models begin their life with counts like these, taken over a large part of the internet.

```py trace
text = "the cat saw the dog"
counts = {}
for word in text.split():
    counts[word] = counts.get(word, 0) + 1
print(counts)
```

The method `split` cuts the text at the spaces and gives a list of words. For each word we look up how often we have seen it so far, taking 0 if we haven't seen it, and then we store that number plus one.

To go through a dictionary, use `items`, which gives you the key and the value together.

```py run
prices = {"rice": 60, "dal": 110, "oil": 160}
for name, price in prices.items():
    print(f"{name:6} {price:5}")
print(sum(prices.values()))
```

## Sets

A ==set== holds each value only once and does not care about order. It is useful for two things. One is getting rid of repeats, and the other is asking which things two groups have in common.

```py run
monday = {"Leima", "Tomba", "Sana"}
friday = {"Sana", "Chaoba", "Leima"}
print(sorted(monday & friday))   # came on both days
print(sorted(monday | friday))   # came at least once
print(sorted(monday - friday))   # came only on Monday
print(len(set([3, 1, 3, 3, 2, 1])))
```

I put `sorted` around the sets because Python may show the values of a set in any order, and `sorted` turns them into a list from small to large. Checking whether something is in a set is as quick as looking up a key in a dictionary. Checking a long list is slow, because Python has to walk through it from the start. If your program asks "have I seen this before?" many times, keep what you have seen in a set.

## Lists inside lists

The values in a list can be anything, and they can be lists as well. This is how you store a table.

```py run
table = [
    [1, 2, 3],
    [4, 5, 6],
]
print(table[1])
print(table[1][2])
print(len(table), "rows,", len(table[0]), "columns")
```

`table[1]` gives the second row, which is a list, and `[2]` after it takes the third value from that row. You will also see lists of dictionaries very often, because that is how information usually arrives from a website: one dictionary for each customer, song or message.

## Which one should you use?

| You want to | Use |
|---|---|
| keep things in order, and add or remove some | a list |
| keep a few values together that won't change | a tuple |
| look something up by its name | a dictionary |
| know whether something is there, or remove repeats | a set |

::: try
You are given the marks of some students, and a student may appear more than once. Build a dictionary with the highest mark of each student, and then print the names of those whose highest mark is at least 70.

```py run
results = [("Sana", 64), ("Leima", 81), ("Sana", 77),
           ("Tomba", 58), ("Leima", 79), ("Tomba", 66)]
best = {}
# your code here
print(best)
```
---
```py run
results = [("Sana", 64), ("Leima", 81), ("Sana", 77),
           ("Tomba", 58), ("Leima", 79), ("Tomba", 66)]
best = {}
for name, mark in results:
    if mark > best.get(name, 0):
        best[name] = mark
print(best)
for name, mark in best.items():
    if mark >= 70:
        print(name)
```
:::

::: quiz
Q. What is `[10, 20, 30, 40][1:3]`?
+ `[20, 30]` | Yes. Cut at line 1 and at line 3, and keep the two boxes between them.
- `[10, 20, 30]` | The counting starts at 0, so position 1 is the 20, and the slice begins there.
- `[20, 30, 40]` | The slice stops just before position 3, so the 40 is left out.
Q. After `a = [1, 2]`, `b = a` and `b.append(3)`, what is `a`?
+ `[1, 2, 3]` | Yes. There is only one list, and it has two names. A change made through one name is seen through the other.
- `[1, 2]` | That would be right if `b` were a copy. The line `b = a` only adds a second label to the same list.
- An error, since `a` was changed from outside | Python allows this. It is a common source of confusion because there is no warning at all.
Q. You have a million usernames and need to check many times whether a name is taken. What do you keep them in?
+ A set | Yes. A set can tell you at once whether something is in it, however many values it holds.
- A list | It works, but for each question Python may have to walk through the whole million.
- A tuple | A tuple has the same problem as a list here, and you couldn't add new names to it either.
Q. What does `d.get("x", 0)` do when `"x"` is not a key of `d`?
+ It gives back 0 | Yes. The second value is what you get when the key is missing. The dictionary itself stays as it was.
- It stops with a `KeyError` | That is what `d["x"]` does. The method `get` is there so that you can avoid it.
- It adds the key `"x"` with the value 0 | `get` only looks. To add the pair you would write `d["x"] = 0`.
:::
