---
needs: trees-and-graphs
---
In an interview for a programming job, somebody gives you a small problem and asks you to solve it while they watch. There are thousands of these problems, and it is impossible to learn them all. Luckily, most of them are the same few ideas in different clothes. Once you know the ideas, you can recognise them.

This chapter goes through the ones that come up most often. You have met several of them already without a name. For each one I will show you a typical question, so that you know what to look for.

## Before you write any code

The people who fail these interviews often fail in the first minute, because they start typing too early. Please go through these steps, and say aloud what you are thinking, since the person opposite you can't look into your head.

1. Say the problem again in your own words, and ask about what is unclear. Can the list be empty? Can there be negative numbers? Can a value appear twice?
2. Work out one or two small examples by hand. While you do this, notice how you found the answer.
3. Describe the simplest method that works, even if it is slow, and say how slow it is.
4. Look for the wasted work in it. What are you calculating again and again? What would you like to know at each step?
5. Write the better method, and then walk through your code with one of the examples, line by line.

A slow program that works is worth much more than a fast one that doesn't. If you get stuck on the clever version, write the simple one.

## Remember what you have seen

Many problems become easy when you keep a dictionary or a set of the things you have passed. You used this in [[speed-of-programs]] to find two numbers with a given sum. Here is a question of the same kind. Put the words that are made of the same letters into groups.

```py run
def group_anagrams(words):
    groups = {}
    for w in words:
        key = "".join(sorted(w))
        groups.setdefault(key, []).append(w)
    return list(groups.values())

print(group_anagrams(["tea", "rat", "eat", "tar", "ate"]))
```

The trick is to find a key that is the same for all words that belong together. If you sort the letters of a word, then `tea`, `eat` and `ate` all become `aet`.

Look for this pattern when a question contains words like "duplicate", "pair", "seen before", "group" or "how often".

## Two pointers

When a list is sorted, you can often work from both ends towards the middle. Suppose we look for two numbers that add up to 14 in the sorted list 1, 3, 6, 8, 11, 15. Take the smallest and the largest. If their sum is too large, the largest number can't be part of any answer, because even the smallest partner was too much for it. So we drop it. If the sum is too small, we drop the smallest for the same reason. Every step removes one number, and no extra memory is needed.

```py trace
numbers = [1, 3, 6, 8, 11, 15]
left, right = 0, len(numbers) - 1
while left < right:
    total = numbers[left] + numbers[right]
    if total == 14:
        break
    if total > 14:
        right -= 1
    else:
        left += 1
print(numbers[left], numbers[right])
```

Look for this pattern when the data is sorted, or when sorting it first would help, and when you are asked about pairs, about removing things in place, or about whether a text reads the same from both ends.

## A window that slides

Some questions are about a piece of a list or a text. What is the longest piece without a repeated letter? Which seven days in a row had the most rain? The slow way looks at every possible piece from the start. The better way keeps a window over the data. The right edge moves forward one step at a time, and the left edge follows when it has to.

::: fig window
Finding the longest piece without a repeated letter. When the new letter is already in the window, the left edge moves until it isn't there any more.
:::

```py run
def longest_unique(text):
    inside = set()
    left = best = 0
    for right, c in enumerate(text):
        while c in inside:
            inside.remove(text[left])
            left += 1
        inside.add(c)
        best = max(best, right - left + 1)
    return best

print(longest_unique("abcabdeb"))
```

There is a loop inside a loop here, but it is still $O(n)$. Each letter enters the window once and leaves it at most once, so both edges together make at most $2n$ moves.

Look for this pattern when you read "longest", "shortest" or "largest" together with "in a row", "substring" or "subarray".

## Adding up in advance

You have the sales of every day of the year, and somebody asks you again and again for the sum from one day to another. You could add up the days each time. It is better to prepare a list in which each place holds the sum of everything before it. The sum of any stretch is then the difference of two of those values.

```py run
sales = [5, 3, 8, 6, 2, 7]
before = [0]
for s in sales:
    before.append(before[-1] + s)
print(before)
print(before[5] - before[2], sum(sales[2:5]))
```

These are called ==prefix sums==. You have used the same trick with the meter in a car. To find the length of a trip, you subtract the number at the start from the number at the end.

## Binary search on the answer

You know binary search as a way to find a value in a sorted list. It can do more than that. Whenever a question has the form "what is the smallest number that is enough?", and everything above the right answer is also enough, you can guess in the middle and check.

Here is an example. You want to read a few books, one after another, with a fixed number of pages per hour. You have eight hours, and in one hour you never start a second book. How slowly can you read and still be done in time?

```py run
def hours_needed(books, speed):
    return sum((pages + speed - 1) // speed for pages in books)

def slowest_speed(books, hours):
    low, high = 1, max(books)
    while low < high:
        middle = (low + high) // 2
        if hours_needed(books, middle) <= hours:
            high = middle        # enough, try slower
        else:
            low = middle + 1     # too slow
    return low

print(slowest_speed([30, 110, 70, 40], 8))
```

The expression `(pages + speed - 1) // speed` divides and rounds up. We never search in a list here. We search among the possible speeds, and we use the function `hours_needed` to find out whether a speed is enough.

## Trying everything, but in an orderly way

Some questions ask for all possibilities, such as all the ways to choose a few people from a group. You can't avoid trying them all, but you can do it without getting lost. Make a choice, go on with the rest by recursion, and then take the choice back and try the next one. This is called ==backtracking==.

```py run
def teams(people, size):
    found = []
    def choose(start, team):
        if len(team) == size:
            found.append(list(team))
            return
        for i in range(start, len(people)):
            team.append(people[i])
            choose(i + 1, team)
            team.pop()          # take the choice back
    choose(0, [])
    return found

print(teams(["Sana", "Leima", "Tomba", "Chaoba"], 2))
```

The number of possibilities grows very fast, so this is only for small inputs. If an interviewer tells you that the list has at most 20 items, that is a hint that trying everything is allowed.

## How to recognise what you need

| The question says | Try |
|---|---|
| pair, duplicate, count, group | a dictionary or a set |
| sorted list, pair, both ends | two pointers |
| longest or shortest piece in a row | a sliding window |
| sums of many stretches | prefix sums |
| smallest value that is enough | binary search on the answer |
| the k largest, the next most urgent | a heap |
| matching brackets, undo, nearest larger item | a stack |
| fewest steps, spreading out | breadth-first search |
| connected parts, islands, is there a way | depth-first search |
| number of ways, best total, with repeated smaller questions | dynamic programming |
| all combinations, at most about 20 items | backtracking |

## How to practise

Reading solutions gives you the feeling that you understand, and the feeling is often wrong. Take a problem from a site such as LeetCode and try it alone for about 25 minutes. If you are still stuck, read a solution, close it, and write it again from memory. Three days later do the same problem once more. One problem every day for three months, spread over the patterns in the table, prepares most people well enough. Many more than that is rarely needed for a job in machine learning, where the interviewers also want to talk about models and data. You find a list of good problems in [[leetcode]], but it is worth reading the rest of the book first or at the same time.

::: try
You are given a list of prices, one for each day. You may buy once and sell once, on a later day. What is the most you can earn? For `[7, 2, 5, 1, 6, 4]` it is 5, because you buy at 1 and sell at 6. First think of the slow way. Then ask yourself what you would like to know on each day.

```py run
def best_trade(prices):
    return 0

print(best_trade([7, 2, 5, 1, 6, 4]))
```
---
On each day, you would like to know the lowest price so far. If you keep it in a variable while you go along, one loop is enough.

```py run
def best_trade(prices):
    lowest = prices[0]
    best = 0
    for p in prices:
        lowest = min(lowest, p)
        best = max(best, p - lowest)
    return best

print(best_trade([7, 2, 5, 1, 6, 4]))
```
:::

::: quiz
Q. "Find the longest stretch of days in which the total rain stays below 100 mm." Which pattern fits?
+ A sliding window | Yes. It asks for the longest piece in a row that keeps to a rule. Rain is never negative, so the window can grow on the right and shrink on the left.
- Backtracking | You would try far too many possibilities. The days have to be next to each other, and a window uses that.
- A heap | A heap gives you the largest or smallest item. Here we need a stretch of neighbouring days.
Q. Why does the method with two pointers need a sorted list?
+ Only then do we know which number can be thrown away | Yes. If the sum is too large, the largest number is of no use, and we know that only because of the order.
- Python can only read a list from both ends if it is sorted | Python can read any list from both ends. It is the reasoning that needs the order.
- Sorting makes the list shorter | The length stays the same. The order is what helps us.
Q. What should you do first when you get a problem in an interview?
+ Make sure that you understand it, with questions and a small example | Yes. A clever solution to the wrong problem doesn't help anyone.
- Write the fastest solution that you know | If you misunderstood the question, all of that work is lost.
- Say which pattern it is and begin to type | Naming the pattern is a good step, but it comes after you have understood the question.
Q. A question says that the list has at most 15 items. What does this tell you?
+ Trying all combinations is probably fine | Yes. Fifteen items have about 33,000 subsets, and a computer goes through them in a moment.
- The answer must be found with binary search | The small size says nothing about order or about halving.
- The list is already sorted | You would have to ask. The number of items doesn't tell you anything about the order.
:::
