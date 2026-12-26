---
needs: stacks-queues-hashing
---
You are sitting in a dark cinema, and you would like to know the number of your row. You can't see far, but you can tap the person in front of you on the shoulder and ask, "Which row are you in?" That person doesn't know either, so they ask the person in front of them. The question travels forward until it reaches somebody in the first row, who can answer "one" without asking anyone. Then the answer comes back, and each person adds one to what they hear and passes it on. After a short while you know your row.

Nobody in this story did much work. Each person asked for the answer to a slightly smaller question, and added one. When a function works like this, by calling itself with a smaller problem, we speak of ==recursion==.

## A function that calls itself

```py trace
def row(people_in_front):
    if people_in_front == 0:
        return 1
    return row(people_in_front - 1) + 1

print(row(3))
```

Step through it and watch the pile of waiting calls grow and then shrink. This is the call stack from [[functions]]. Each waiting call has its own `people_in_front`, so they don't get in each other's way.

Every recursive function needs two parts. There must be a case that is so small that the answer is known at once, and it is called the ==base case==. In the cinema it is the first row. And every other case must call the function with something smaller, so that the base case is reached sooner or later. If you forget the base case, the function calls itself for ever, or rather until Python gives up with a `RecursionError`, which normally happens after about a thousand calls.

People who are new to recursion try to follow all the calls in their head, and then they feel dizzy. There is a better way to think about it. Pretend that the function already works for smaller problems, and ask yourself only one question: if somebody gave me the answer to the smaller problem, how would I get the answer to mine?

## Where recursion feels natural

You could have counted the rows with a loop, and it would have been simpler. Recursion is most useful when the thing you are working on is made of smaller things of the same kind. A folder contains files and other folders, which contain files and other folders again. Nobody can say in advance how deep it goes, so a fixed number of loops won't do.

```py run
folder = {
    "notes.txt": 4,
    "photos": {"river.jpg": 900, "old": {"school.jpg": 700}},
    "code": {"train.py": 12},
}

def size(thing):
    if isinstance(thing, int):
        return thing
    return sum(size(inside) for inside in thing.values())

print(size(folder))
```

If the thing is a file, its size is the number itself. If it is a folder, its size is the sum of the sizes of everything inside, and to get those we ask the same question again. The function has only three lines, and it works for folders of any depth.

Merge sort from [[speed-of-programs]] is recursive too. To sort a pile, sort both halves and put them together, and a pile with one card is the base case.

## When recursion does the same work again and again

Here is an old puzzle. You climb a staircase and you may take one step or two steps at a time. In how many different ways can you climb ten steps?

Think about the last move. Either you came from one step below, or you came from two steps below. So the number of ways to reach step 10 is the number of ways to reach step 9 plus the number of ways to reach step 8. The same is true for every other step, and there is one way to climb one step and two ways to climb two.

```py run
calls = 0

def ways(n):
    global calls
    calls += 1
    if n <= 2:
        return n
    return ways(n - 1) + ways(n - 2)

for n in [10, 20, 25]:
    calls = 0
    print(n, ways(n), "ways,", calls, "calls")
```

The answers are right, but look at the number of calls. For 25 steps the function was called about 150,000 times. For 50 steps it would be called more than twenty billion times. The figure shows why this happens.

::: fig calltree
Every circle is one call. The amber ones ask a question that has already been answered somewhere to the left.
:::

To find `ways(6)`, the function asks for `ways(5)` and `ways(4)`. But `ways(5)` asks for `ways(4)` as well, and so everything under it is worked out twice. The further down you look, the more often the same small question is asked again.

The cure is to write down every answer the first time you find it. When the same question comes up again, you read the answer from your notes. This is called ==memoisation==, and in Python you get it with one extra line.

```py run
from functools import lru_cache

@lru_cache(maxsize=None)
def ways(n):
    if n <= 2:
        return n
    return ways(n - 1) + ways(n - 2)

print(ways(50))
print(ways.cache_info().misses, "questions were worked out")
```

The decorator `lru_cache` keeps a dictionary from arguments to answers. Now each of the 50 questions is worked out only once, and the program needs $O(n)$ steps where it needed $O(2^n)$ before.

## Dynamic programming

You can also turn the whole thing around. If you begin with the small questions and work upwards, every answer you need is already there when you need it, and you don't have to use recursion at all.

```py run
def ways(n):
    table = [0, 1, 2]
    for i in range(3, n + 1):
        table.append(table[i - 1] + table[i - 2])
    return table[n]

print(ways(50))
```

Solving a big problem by first solving all the smaller ones and keeping their answers in a table is called ==dynamic programming==, or DP. The name was chosen in the 1950s, mostly because it sounded good, and it says nothing about what is going on, so don't look for a meaning in it.

DP problems have a bad name among students. They become much easier if you answer three questions on paper before you write any code. What does one box of the table mean? How do I get the value of a box from boxes that I already know? Which boxes can I fill in at the start? For the staircase, box `i` is the number of ways to reach step `i`, it is the sum of the two boxes before it, and the first two are 1 and 2.

## A second example, with coins

You have coins of 1, 3 and 4, and you want to pay 6 with as few coins as possible. Taking the largest coin first gives 4 + 1 + 1, which is three coins. But 3 + 3 needs only two. So always taking the largest one doesn't work, and we have to look more carefully.

Let `best[a]` be the smallest number of coins that pay the amount `a`. The last coin you put down is a 1, a 3 or a 4. Before you put it down, you had paid `a - 1`, `a - 3` or `a - 4`. So you look at those three boxes, take the smallest, and add one coin. And `best[0]` is 0, because you need no coins to pay nothing.

```py run
def fewest_coins(coins, amount):
    best = [0] + [None] * amount
    for a in range(1, amount + 1):
        options = [best[a - c] for c in coins
                   if c <= a and best[a - c] is not None]
        if options:
            best[a] = min(options) + 1
    return best

table = fewest_coins([1, 3, 4], 10)
for a, n in enumerate(table):
    print(a, n)
```

## How different are two words?

The last example has a table with rows and columns, and it is used a great deal in work with language. Suppose somebody typed `kitten` and meant `sitting`. How many letters do you have to change, add or remove to turn one word into the other? This number is called the ==edit distance==. Spelling checkers use it, and so do people who measure how good a speech recogniser is. They count the mistakes in what the machine wrote down compared with what was really said, and divide by the number of words.

Let the box in row `i` and column `j` be the distance between the first `i` letters of one word and the first `j` letters of the other. If the two last letters are equal, nothing has to be done, and the answer is the box that lies diagonally before it. If they are different, we have three choices. We can change the letter (the diagonal box plus one), remove one (the box above plus one), or add one (the box on the left plus one), and we take the cheapest.

::: fig editdistance
The table of edit distances for two words. The last box is the answer, and the coloured path shows which changes were made.
:::

```py run
def edit_distance(a, b):
    table = [[i + j for j in range(len(b) + 1)]
             for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                table[i][j] = table[i - 1][j - 1]
            else:
                table[i][j] = 1 + min(table[i - 1][j - 1],
                                      table[i - 1][j],
                                      table[i][j - 1])
    return table[-1][-1]

print(edit_distance("kitten", "sitting"))
```

The table has as many boxes as the length of one word times the length of the other, and each box takes a few steps to fill in. Trying all possible ways of changing the word would take far longer than you could wait.

::: try
A thief stands in a street of houses, and each house holds some money. If he enters two houses that are next to each other, the alarm goes off. What is the largest amount he can take? For `[6, 7, 1, 8, 2, 4]` the answer is 19, from the houses with 7, 8 and 4. Answer the three questions first. What does box `i` mean?

```py run
def most_money(houses):
    return 0

print(most_money([6, 7, 1, 8, 2, 4]))
```
---
Let box `i` be the most he can take from the first `i` houses. For the last of those houses he has two choices. He leaves it alone, and then he has what he could take from the houses before it. Or he takes it, and then he must skip its neighbour, so he has that house plus the best from everything before the neighbour. We only ever look back two boxes, so two variables are enough.

```py run
def most_money(houses):
    before, now = 0, 0
    for money in houses:
        before, now = now, max(now, before + money)
    return now

print(most_money([6, 7, 1, 8, 2, 4]))
```
:::

::: quiz
Q. What happens if a recursive function has no base case?
+ It keeps calling itself until Python stops with a `RecursionError` | Yes. There is nothing that would make it stop, and the pile of waiting calls grows until the limit is reached.
- It returns `None` after the first call | It never gets as far as returning, because each call starts another one first.
- It runs once and ignores the inner call | Python never ignores a call. It puts the current one on hold and does the new one first.
Q. Why is the first version of `ways` so slow?
+ It works out the same small questions many times | Yes. `ways(4)` is worked out again under every larger question that needs it.
- Python is slow at adding large numbers | The numbers are small, and adding them takes no time worth mentioning.
- It uses a table that becomes very large | It uses no table at all, and that is the trouble. With a table it would be fast.
Q. What does memoisation do?
+ It keeps answers that have been found, and looks them up the next time | Yes. It turns repeated work into a quick look in a dictionary.
- It replaces recursion with a loop | The function still calls itself. Only the repeated questions are answered from the notes.
- It uses less memory than plain recursion | It uses more memory, because it stores the answers. You pay with memory and get speed.
Q. In the coin table, how do you find `best[a]`?
+ Look at the boxes before each possible last coin, and add one to the smallest | Yes. Whatever the best way to pay is, it ends with some last coin.
- Take the largest coin that fits and go on with the rest | This gives three coins for 6 with coins 1, 3 and 4, although two are enough.
- Divide `a` by the largest coin | This only works when `a` is a multiple of it.
:::
