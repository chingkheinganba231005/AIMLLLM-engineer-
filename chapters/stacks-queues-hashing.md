---
needs: speed-of-programs, classes
---
You already use lists and dictionaries, and they do what you ask without telling you how. In this chapter we will look inside them, and we will meet a few other ways to arrange data. A way of arranging data in memory is called a ==data structure==. Choosing a good one is often what decides whether a program is $O(n)$ or $O(n^2)$, and questions about them come up in almost every interview for a programming job.

## Stacks

Think about a pile of plates in a kitchen. You put a clean plate on top, and when you need one you take it from the top. The plate that was put down last is the first one to be used again. A ==stack== is a list that is used in this way.

A ==queue== is the opposite, and it works like the line in front of a shop. New people join at the end, and the person who has waited longest is served first.

::: fig stackqueue
Add a few items to both, and then take some out. The same items leave in a different order.
:::

In Python an ordinary list makes a good stack. You put something on top with `append`, and you take it off with `pop`. Both take the same short time however long the list is.

Stacks turn up whenever you have to go back to what you were doing before. The undo button of an editor is a stack of your last actions. The call stack from [[functions]] is one too. Here is a use that interviewers like to ask about. A program should check whether the brackets in a text fit together, so that `([])` is fine, and `(]` or `(()` are not.

```py run
def brackets_ok(text):
    partner = {")": "(", "]": "[", "}": "{"}
    stack = []
    for c in text:
        if c in "([{":
            stack.append(c)
        elif c in partner:
            if not stack or stack.pop() != partner[c]:
                return False
    return not stack

for t in ["f(x[0])", "(]", "(()"]:
    print(t, brackets_ok(t))
```

Whenever a bracket opens, we put it on the stack. Whenever one closes, it has to fit the one that was opened last, and that is the one on top. At the end the stack must be empty, or else something was opened and never closed.

## Queues

You could use a list as a queue as well, with `append` at one end and `pop(0)` at the other. It works, but it is slow, and the reason is worth understanding. A list keeps its items next to each other in memory, without gaps. If you take away the first one, there is a gap at the front, and every other item has to move by one place to close it. For a list with a million items, that is a million moves for one `pop(0)`.

Python has a structure for this, which is called `deque` (say it like "deck"). It is short for "double-ended queue", and you can add and remove at both ends in $O(1)$.

```py run
from collections import deque

line = deque(["Sana", "Leima"])
line.append("Tomba")
print(line.popleft(), "is served")
print(list(line))
```

Queues are everywhere in the later parts of this book. When a hundred people send a question to a language model in the same second, the questions wait in a queue.

## Linked lists

There is another way to keep things in order. Imagine a treasure hunt, where each piece of paper tells you where the next piece is hidden. You only need to know where the first one is. A ==linked list== works like that. Each item is an object of its own, somewhere in memory, and it holds a value and a reference to the next item.

```py run
class Node:
    def __init__(self, value, next=None):
        self.value = value
        self.next = next

third = Node("oil")
second = Node("dal", third)
first = Node("rice", second)

node = first
while node is not None:
    print(node.value)
    node = node.next
```

::: fig linked
Putting a new item into the second place. In an ordinary list the later items have to move. In a linked list only two arrows change.
:::

If you are already standing at the right place, you can put a new item into a linked list, or take one out, by changing one or two arrows. Nothing has to move. On the other hand, you can't jump to item number 500. You have to follow 500 arrows. An ordinary list is the reverse of this. It can jump anywhere at once, because the items lie side by side and Python can work out where number 500 must be, but putting something in the middle is slow.

In everyday Python you will hardly ever write a linked list. Interviewers like them all the same, because they show whether you can think clearly about references. The most famous question of them all is to turn a linked list around. Step through this solution and follow the three names. Before we bend the arrow of a node backwards, we have to remember where it pointed to, since otherwise the rest of the list would be lost.

```py trace from:9
class Node:
    def __init__(self, value, next=None):
        self.value = value
        self.next = next
    def __repr__(self):
        return f"{self.value}, {self.next}"

node = Node(1, Node(2, Node(3)))
before = None
while node is not None:
    after = node.next
    node.next = before
    before = node
    node = after
print(before)
```

## How a dictionary finds things so fast

Now for the most useful structure of all. Suppose you run a library with a million books, and the books stand on the shelves in the order in which they arrived. To find one, you have to walk past all of them. If you sort them by title, you can use binary search. But there is something even better. Imagine that you could take a title, do a short calculation with it, and get the number of the shelf where the book must be. Then you would walk straight to that shelf.

This is what a dictionary does. The calculation is called a ==hash function==. It takes a key and turns it into a whole number, and the same key always gives the same number. The dictionary has a row of numbered places, which are often called buckets. It divides the hash by the number of buckets, and the remainder tells it which bucket to use.

::: fig hash
A tiny dictionary with eight buckets. The hash here is the sum of the numbers of all the letters. Add some names and see where they go.
:::

To store something, Python works out the bucket and puts the pair there. To look something up, it works out the bucket again and looks only in that one. It doesn't matter whether there are ten keys or ten million, because the calculation takes the same time. This is why looking up a key is $O(1)$.

It can happen that two different keys get the same bucket, and this is called a ==collision==. You have probably made one in the figure by now. The dictionary then keeps both of them and compares the keys to find the right one. A few collisions do no harm. If there were many of them, we would be back to searching through a list, so a dictionary gets more buckets and spreads everything out again as soon as it becomes too full.

A good hash function spreads the keys evenly, even if they look alike. The one in the figure is a poor one. It only adds up the letters, so words with the same letters in a different order, such as `tar` and `rat`, always collide. The one in Python is much better.

This also explains a rule that you may have run into. The key of a dictionary must be something that can't change, like a string, a number or a tuple. If you could use a list as a key and then added something to the list, its hash would be different, and Python would look for it in the wrong bucket.

```py run err
visited = {}
visited[(3, 5)] = True      # a tuple is fine
print(visited)
visited[[3, 5]] = True      # a list is not
```

A set is the same thing without the values. It has buckets and hashes, and that is why asking whether something is in a set is so quick.

## What each structure is good at

| | List | Linked list | Dictionary or set | deque |
|---|---|---|---|---|
| Get item number i | $O(1)$ | $O(n)$ | not possible | $O(n)$ |
| Find a value or key | $O(n)$ | $O(n)$ | $O(1)$ | $O(n)$ |
| Add at the end | $O(1)$ | $O(1)$ | $O(1)$ | $O(1)$ |
| Add or remove at the front | $O(n)$ | $O(1)$ | no front | $O(1)$ |

::: try
A cache keeps the results of slow work, so that the work needn't be done again. Since memory is limited, it can hold only a few results, and when it is full it throws out the one that hasn't been used for the longest time. This is called an LRU cache (least recently used), and it is one of the most popular interview questions. A Python dictionary remembers the order in which keys were added. Can you use this to write a cache with `get` and `put`?

```py run
class LRU:
    def __init__(self, size):
        self.size = size
        self.data = {}
    # get(key) returns the value or None
    # put(key, value) stores it and throws out the oldest if needed
```
---
Whenever a key is used, we take it out and put it back in, so that it becomes the newest. The oldest key is then always the first one in the dictionary.

```py run
class LRU:
    def __init__(self, size):
        self.size = size
        self.data = {}

    def get(self, key):
        if key not in self.data:
            return None
        value = self.data.pop(key)
        self.data[key] = value
        return value

    def put(self, key, value):
        self.data.pop(key, None)
        if len(self.data) == self.size:
            oldest = next(iter(self.data))
            del self.data[oldest]
        self.data[key] = value

c = LRU(2)
c.put("a", 1)
c.put("b", 2)
c.get("a")
c.put("c", 3)
print(c.data)
```

The key `"b"` was thrown out, because `"a"` had been used more recently.
:::

::: quiz
Q. You push 1, 2 and 3 onto a stack and then pop twice. Which values come out?
+ 3, then 2 | Yes. The last one in is the first one out.
- 1, then 2 | That is the order of a queue, where the first one in is the first one out.
- 3, then 1 | After the 3 is gone, the 2 is on top of the pile. The 1 is still under it.
Q. Why is `list.pop(0)` slow for a long list?
+ All the other items have to move by one place | Yes. The items lie side by side in memory, and the gap at the front has to be closed.
- Python has to search for the first item | The first item is found at once. What takes time is moving the others.
- The list has to be sorted again afterwards | Lists don't sort themselves. The items keep their order and only move forward.
Q. How does a dictionary know where to look for a key?
+ It calculates a number from the key, and the number tells it the bucket | Yes. The same calculation was done when the key was stored, so it leads to the same place.
- It keeps the keys sorted and uses binary search | That would be $O(\log n)$. A hash leads straight to the place without any searching.
- It looks at all the keys, but very quickly | Then it would become slower as it grows. The time stays the same because it looks in one bucket only.
Q. What is a collision?
+ Two different keys end up in the same bucket | Yes. The dictionary keeps both and compares the keys to tell them apart.
- The same key is stored twice | A key can only be there once. Storing it again replaces the old value.
- Two programs use the same dictionary | That can cause other kinds of trouble, but it isn't what the word means here.
:::
