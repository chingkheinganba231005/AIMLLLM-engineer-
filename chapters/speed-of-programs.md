---
needs: collections
---
Two programs can give the same answer and still be very different. One of them may need a second and the other a hundred years. Buying a faster computer makes little difference in such a case, because the trouble is in the method. In this chapter you will learn how to look at a program and tell, before you run it, how it will behave when the amount of data grows.

## Guess the number

I think of a number between 1 and 1000, and you have to find it. After each guess I say "higher", "lower" or "right".

You could ask about 1, then 2, then 3, and so on. With bad luck you need a thousand guesses. Or you could start with 500. If I say "higher", you know that all the numbers up to 500 are out, and that was half of them. You then ask about 750, and half of the rest are gone as well. After ten guesses at most, you have my number, because if you halve a thousand ten times there is only one number left.

These are two methods for the same job. The first is called ==linear search==, and the second is called ==binary search==. Choose a box below and let both of them look for it.

::: fig search
Thirty-one numbers in order. Tap a number to hide the treasure there, and then let both methods look for it step by step.
:::

With thirty-one boxes, the slow way needs up to 31 looks and the clever way needs up to 5. That isn't a big difference. But let us see what happens when the number of boxes grows. Whenever you double the number of boxes, linear search needs twice as many looks, while binary search needs only one more. With a million boxes it is a million looks against twenty.

Binary search has a price. It only works when the values are in order, because otherwise "higher" and "lower" tell you nothing.

## Counting steps

To compare methods we don't measure seconds, since they depend on the computer. We count steps, and we ask how the number of steps grows when the size of the problem grows. People call the size $n$. It may be the length of a list, the number of customers, or the number of words in a book.

```py run
def linear(numbers, wanted):
    steps = 0
    for x in numbers:
        steps += 1
        if x == wanted:
            break
    return steps

def binary(numbers, wanted):
    low, high, steps = 0, len(numbers) - 1, 0
    while low <= high:
        steps += 1
        middle = (low + high) // 2
        if numbers[middle] == wanted:
            break
        if numbers[middle] < wanted:
            low = middle + 1
        else:
            high = middle - 1
    return steps

for n in [10, 1000, 100_000]:
    numbers = list(range(n))
    print(n, linear(numbers, n - 1), binary(numbers, n - 1))
```

The number of steps of the first method grows in the same way as $n$. We write this as $O(n)$, and we say "order n". The second method grows like the number of times you can halve $n$. That number is called the ==logarithm== of $n$, and we write $O(\log n)$. This way of describing growth is called ==big O notation==.

Two things are left out on purpose. If a method needs $3n + 20$ steps, we still call it $O(n)$, because the 3 and the 20 don't change the shape of the growth. And we usually think of the worst case, when the thing we are looking for is in the last place, or isn't there at all.

## How the common ones grow

Let us say that a computer does a hundred million simple steps in a second, which is about right for ordinary code. Move the slider and look at how long each kind of method would take.

::: fig growth
The time needed for a problem of size n, if the computer does a hundred million steps in a second. Watch what happens to the lower rows.
:::

It is worth learning to recognise each row.

- $O(1)$ means that the size makes no difference. Looking up a key in a dictionary or taking `numbers[5]` out of a list is like that.
- $O(\log n)$ is binary search. It hardly grows at all.
- $O(n)$ means going through everything once, with one loop.
- $O(n \log n)$ is what good sorting methods need. In practice it is nearly as good as $O(n)$.
- $O(n^2)$ usually means a loop inside a loop, for example when everything is compared with everything else. It is fine for a thousand items and hopeless for a million.
- $O(2^n)$ appears when a program tries every possible combination. Each new item doubles the work, and with 50 items you will not live to see the end.

## Reading the growth from the code

You can often see the growth without counting. A single loop over the data gives $O(n)$. A loop inside a loop over the same data gives $O(n^2)$. If there are several parts one after the other, only the slowest of them matters. And if each round throws away half of what is left, there is a logarithm in it.

You also need to look out for loops that are hidden inside a single word. When you write `x in some_list`, Python has to walk through the list, so this short piece of code is $O(n)$ by itself. If it is inside a loop, you have $O(n^2)$ without seeing any loop inside a loop. Other hidden loops are `list.pop(0)` and `list.insert(0, x)`, where all the other items have to move by one place, and `sum`, `max` and `sorted`.

Here is a program that finds the names that appear in two lists. The first version walks through `b` again and again. The second one makes a set first, and looking something up in a set is $O(1)$.

```py run
import time

a = list(range(0, 8000, 2))
b = list(range(0, 8000, 3))

start = time.perf_counter()
slow = [x for x in a if x in b]
middle = time.perf_counter()
b_set = set(b)
fast = [x for x in a if x in b_set]
end = time.perf_counter()

print(len(slow), len(fast), slow == fast)
ratio = (middle - start) / (end - middle)
print("At least 20 times faster:", ratio > 20)
```

The lists have only a few thousand items, and the difference is already large. With a hundred thousand items in each list, the first version would need minutes, and the second would still be done before you noticed.

## Sorting

Sorting is the best-known example of a job with a slow and a fast method, so let us look at one of each.

The slow one is what many people do with a hand of playing cards. You go from left to right, take each card, and push it to the left until it is in the right place among the cards you have already sorted. This is called ==insertion sort==. In the worst case every card has to pass all the others, so it is $O(n^2)$.

The fast one uses a different idea. If you have two piles that are already sorted, it is easy to make one sorted pile out of them. You look at the two top cards, take the smaller one, and repeat. So you cut the cards into two halves, sort each half, and put the halves together. And how do you sort a half? In the same way, by cutting it into halves. When a pile has only one card, it is sorted by itself, and there is nothing left to do. This is called ==merge sort==. The number of times you can halve $n$ cards is $\log n$, and putting everything together costs $n$ steps on each level, so it is $O(n \log n)$.

::: fig sorts
The same bars, sorted in two ways. The number of comparisons is what counts.
:::

You will almost never write a sorting method yourself, because `sorted` in Python uses a very good one. But the idea behind merge sort, which is to cut a problem into halves and to put the answers together, is used all over computer science, and we will meet it again.

## Memory grows too

The same way of thinking works for memory. A program that keeps one running total needs $O(1)$ extra memory, however long the list is. A program that makes a table with a row and a column for every item needs $O(n^2)$, and for a hundred thousand items that is ten billion places, which doesn't fit on any normal computer. You can often save time by using more memory, as we did with the set. In [[attention]] you will see a method that compares every word of a text with every other word, and the $O(n^2)$ in it is one of the main reasons why long texts are expensive for language models.

One word of caution. Big O tells you how things grow, and it does not tell you what is fastest for small amounts. For ten items a simple loop is often quicker than something clever. So write the clear version first, measure it if it is too slow, and only then make it complicated.

::: try
You get a list of numbers and a target. Find out whether two different numbers in the list add up to the target. The simple way uses a loop inside a loop. Can you do it with only one loop? Think about what you would like to know at the moment when you look at each number.

```py run
def has_pair(numbers, target):
    for i in range(len(numbers)):
        for j in range(i + 1, len(numbers)):
            if numbers[i] + numbers[j] == target:
                return True
    return False

print(has_pair([8, 3, 11, 6], 14), has_pair([8, 3, 11, 6], 13))
```
---
When you look at a number `x`, you would like to know whether you have already seen `target - x`. A set can tell you that at once, so the whole thing becomes $O(n)$. Many interview questions are solved with this one idea.

```py run
def has_pair(numbers, target):
    seen = set()
    for x in numbers:
        if target - x in seen:
            return True
        seen.add(x)
    return False

print(has_pair([8, 3, 11, 6], 14), has_pair([8, 3, 11, 6], 13))
```
:::

::: quiz
Q. A method is $O(n^2)$, and it needs one second for 10,000 items. About how long for 100,000 items?
+ 100 seconds | Yes. The size is ten times larger, and ten squared is a hundred.
- 10 seconds | That would be right for $O(n)$. With a square, ten times the size means a hundred times the work.
- 2 seconds | That would be close for a logarithm. A square grows much faster.
Q. How many looks does binary search need for a million sorted numbers, at most?
+ About 20 | Yes. If you halve a million twenty times, you are down to one.
- About 1,000 | A thousand is the square root of a million. Halving is much quicker than that.
- About 500,000 | That is the average for linear search, which looks at one number after the other.
Q. What is the growth of `for x in a: if x in b: ...` when `a` and `b` are lists of length $n$?
+ $O(n^2)$ | Yes. The word `in` walks through the list `b`, so there is a hidden loop inside the visible one.
- $O(n)$, because there is only one loop | There is a second loop hiding in `x in b`. Making `b` a set removes it.
- $O(\log n)$, because `in` uses binary search | Python doesn't know that a list is sorted, so `in` looks at every item from the start.
Q. A method needs $5n + 300$ steps. What do we call it?
+ $O(n)$ | Yes. When $n$ becomes large, the 300 hardly matters, and the 5 doesn't change the shape of the growth.
- $O(5n)$ | We leave out factors like 5, because they depend on the computer and on small details of the code.
- $O(300)$ | For large $n$ the part with $n$ is the one that counts.
:::
