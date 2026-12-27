---
needs: problem-patterns, trees-and-graphs, sql
---
Nobody who is learning to drive goes through every street of the city. You practise the few situations that can come up anywhere, such as parking between two cars, starting on a hill and turning at a busy crossing, until your hands do them without much thinking. Then you can drive in streets that you have never seen.

The questions in coding interviews are like those streets. LeetCode is a website with thousands of them. You write a function in the browser and press a button, and the site runs it on many examples. Some of the examples are very large, so that a slow method fails even if its answers are right. Every question has a level, which is easy, medium or hard.

You need only a small part of them, and this chapter is a list of 150. The first 75 are the ones that I would do before any interview. The other 75 are for later, when you have more time, or when a company is known for its hard questions.

Most of them are also in two lists that a great many people have used before you, called Blind 75 and NeetCode 150. I have left out some that teach little new, and I have added others that are close to your future work, such as drawing random samples, working with grids of numbers and asking a database. You can solve all of them with a free account.

## How to use the list

Go from the top to the bottom. The groups come in roughly the same order as the chapters of this book, and a later group often needs an earlier one. If a group needs an idea that you haven't met yet, I explain it there. Some of the questions will look familiar, because the book has already solved them as examples. Do them again from memory. They are a good way to warm up.

One question a day is a good speed, and with it the first 75 take about eleven weeks. Give each question 25 minutes of your own thinking. If you are still stuck, read a solution, close it, and write it again from memory. Tick a box only when you have solved the question without any help. If you needed help, come back to it after three days.

Speak while you work, even when nobody is in the room. It feels silly on the first day. But in an interview you will have to think and talk at the same time, and you can practise this like anything else.

The ticks are kept in this browser.

::: progress leet
:::

## Counting and remembering

This is the idea that you will need most often. While you go through the data, you keep a dictionary or a set of what you have seen, as in [[problem-patterns]]. If your first solution has a loop inside a loop, ask yourself what the inner loop is looking for, and whether a dictionary could tell you at once.

::: leetcode
217 | Does any value appear twice?
242 | Are two words made of the same letters?
1 | Find two numbers in a list that add up to a given one.
49 | Put the words together that are made of the same letters.
347 | Find the k values that appear most often. The vocabulary of a language model begins with a count like this.
238 | For each place, give the product of all the other numbers, without dividing.
560 | How many pieces of the list have a given sum? This one joins prefix sums with a dictionary.
---
169 | Which value fills more than half of the list?
303 | Answer many questions about the sum from one place to another.
128 | Find the longest run of numbers that follow each other, without sorting.
:::

## Two pointers

One finger starts at each end and they move towards each other, or both start on the left and one of them runs ahead. The first question on this list needs nothing but this picture. For the fourth one you sort the list, hold one number fixed, and use two pointers for the rest.

::: leetcode
125 | Does a text read the same from both ends?
283 | Push all the zeros to the end without a second list.
167 | Find two numbers with a given sum in a sorted list.
15 | Find all groups of three numbers that add up to zero.
11 | Which two walls hold the most water between them?
---
88 | Merge two sorted lists into the free space at the end of the first one.
75 | Sort a list of 0, 1 and 2 in a single pass.
42 | How much rain stays between walls of different heights?
:::

## A window that slides

You know this one from [[problem-patterns]] as well. Say aloud what has to be true for everything inside the window. The right edge always moves on, and the left edge moves as soon as the rule is broken.

::: leetcode
121 | Buy once and sell once later. What is the most you can earn?
643 | Find the best average of k values in a row. A moving average is calculated in the same way.
3 | Find the longest piece without a repeated letter.
209 | Find the shortest piece whose sum is large enough.
424 | How long can a run of one letter get if you may change k letters?
---
567 | Does a text contain the letters of a word in any order, side by side?
76 | Find the shortest piece that contains all the letters you need.
239 | Give the largest value of every window. This is max pooling with one dimension.
:::

## Stacks

A stack helps whenever the newest thing has to be finished first, as with the brackets in [[stacks-queues-hashing]]. There is a second way to use a stack, and it is worth learning because it turns up in so many disguises.

You have the temperature of each day, and for every day you want to know how long you have to wait for a warmer one. The slow way looks forward from each day. The better way lets the days wait. Every day sits down on a stack. When a new day arrives, it looks at the day on top. If that day was colder, its waiting is over and it leaves. The new day goes on like this until it finds one that was at least as warm as itself. Then it sits down on top of it and waits too.

::: fig warmer
Each day waits on the stack until a warmer one comes.
:::

```py run
def days_until_warmer(temperatures):
    wait = [0] * len(temperatures)
    stack = []                       # days that are still waiting
    for day, t in enumerate(temperatures):
        while stack and temperatures[stack[-1]] < t:
            earlier = stack.pop()
            wait[earlier] = day - earlier
        stack.append(day)
    return wait

print(days_until_warmer([21, 19, 18, 20, 24, 23]))
```

The days on the stack are always in order, with the warmest one at the bottom, and so this is called a ==monotonic stack==. Each day sits down once and leaves at most once, so the method is $O(n)$ although there is a loop inside a loop. Think of it when somebody asks for the next or the last item that is larger or smaller.

::: leetcode
20 | Do the brackets in a text fit together?
155 | Build a stack that always knows its smallest item.
150 | Work out a formula that is written like `3 4 + 2 *`.
739 | For each day, how long is it until a warmer one?
---
394 | Turn `3[ab]` into `ababab`, also when there are brackets inside brackets.
227 | Work out `3+2*2` in the right order.
84 | Find the largest rectangle that fits into a row of bars.
:::

## Binary search

Everybody understands binary search, and nearly everybody gets it wrong when they write it under pressure. Learn one version by heart, for example the one in [[problem-patterns]], and use it for everything. Several of these questions don't look like a search at all. They ask for the smallest number that is enough, and you search among the possible answers.

::: leetcode
704 | Find a value in a sorted list.
74 | Find a value in a table whose rows continue each other.
875 | What is the slowest speed that is still fast enough?
33 | Search in a sorted list that has been cut and put together the wrong way round.
---
69 | Find a square root without a library. Try it with Newton's method too.
34 | Find the first and the last place of a value.
153 | Find the smallest value in a sorted list that has been cut and swapped.
981 | What was the value of a key at a given time? Feature stores answer this question all day.
410 | Cut a list into k pieces so that the largest sum is as small as possible. When you spread the layers of a model over several GPUs, you have the same problem.
4 | Find the median of two sorted lists without merging them.
:::

## Linked lists

Draw the boxes and the arrows on paper, because nobody can keep them in their head. Most mistakes happen when an arrow is changed before its old end has been saved.

One idea is new. Two runners start together, and one of them is twice as fast. If they run along a straight road, the slow one is in the middle at the moment when the fast one arrives at the end. If they run in a circle, the fast one comes up from behind sooner or later, and they meet. So with two names, one of which moves two steps at a time, you can find the middle of a list, and you can find out whether it goes round in a circle. You need no extra memory for it.

::: fig runners
The blue runner takes one step at a time, and the red one takes two.
:::

```py run
class Node:
    def __init__(self, value, next=None):
        self.value = value
        self.next = next

def goes_in_a_circle(first):
    slow = fast = first
    while fast and fast.next:
        slow = slow.next
        fast = fast.next.next
        if slow is fast:
            return True
    return False

c = Node("c")
a = Node("a", Node("b", c))
print(goes_in_a_circle(a))
c.next = a.next            # now c points back to b
print(goes_in_a_circle(a))
```

::: leetcode
206 | Turn a list around.
21 | Merge two sorted lists into one.
141 | Does the list go round in a circle?
146 | Build a cache that throws out what has not been used for the longest time.
---
876 | Find the middle in one pass.
19 | Remove the item that is n places from the end, in one pass.
143 | Put the items in the order first, last, second, second from the end, and so on.
2 | Add two numbers whose digits are stored in lists.
138 | Copy a list in which every item also points to some other item.
23 | Merge k sorted lists into one.
:::

## Trees

Nearly all of these are solved by a short function that calls itself. Pretend that it already works for the left side and for the right side, and ask yourself how to put the two answers together. If you catch yourself following all the calls in your head, stop and go back to [[recursion-and-dp]].

One kind of tree is new. When you type the first letters of a word, your phone suggests words that begin with them. It can do this quickly if the words are stored letter by letter, in such a way that words with the same beginning share the same path. A tree like this is called a ==trie==, and most people say it like "try".

::: fig trie
Six words are added one after another. Where a word begins like an earlier one, it uses the letters that are already there.
:::

```py run
def add(trie, word):
    for letter in word:
        trie = trie.setdefault(letter, {})
    trie["end"] = True

def words_in(trie, beginning=""):
    found = [beginning] if "end" in trie else []
    for letter in trie:
        if letter != "end":
            found += words_in(trie[letter], beginning + letter)
    return found

trie = {}
for w in ["rice", "ride", "rides", "road", "tea", "ten"]:
    add(trie, w)
print(words_in(trie["r"]["i"], "ri"))
```

Dictionaries inside dictionaries are all you need. Some tokenisers use a trie to find the longest piece that they know at the beginning of a text.

::: leetcode
104 | How many levels does a tree have?
226 | Swap left and right everywhere.
543 | How long is the longest way between two nodes?
102 | List the values level by level.
98 | Is this really a search tree?
236 | Find the lowest node that has two given nodes below it.
208 | Write a trie with the functions insert, search and "does any word begin like this?".
---
100 | Are two trees the same?
572 | Is one tree a part of the other?
199 | What do you see if you look at a tree from the right?
230 | Find the kth smallest value in a search tree.
105 | Build a tree again from two lists of its nodes.
124 | Find the path with the largest sum.
297 | Turn a tree into text and back again.
211 | Write a dictionary in which a dot can stand for any letter.
:::

## Heaps

You need a heap when you want the largest or the smallest item again and again while the data changes, as in [[trees-and-graphs]]. For "the k largest" there is a small trick that surprises people at first. You keep a heap of only k items with the smallest one on top, because that is the one which has to leave when something better comes.

::: leetcode
703 | Keep the kth largest number while new ones arrive.
215 | Find the kth largest number without sorting all of them.
973 | Find the k points that are closest to the centre. This is half of the nearest neighbour method.
295 | Keep the median while new numbers arrive. Two heaps, one for each half, do it.
---
1046 | Always take the two heaviest stones and break them against each other.
621 | Plan jobs on a machine that needs a pause between two jobs of the same kind.
:::

## Trying everything

If a question asks for all possibilities, make a choice, go on with the rest, and take the choice back. The program `teams` in [[problem-patterns]] is the pattern for all of these. The work lies in deciding what a choice is, and in noticing early that a path can't lead anywhere.

::: leetcode
78 | List all the subsets of a set.
46 | List all the orders in which some numbers can stand.
39 | Find all combinations that add up to a given number.
79 | Is a word hidden in a grid of letters?
---
17 | Which words can a phone number spell?
22 | List all the correct ways to write n pairs of brackets.
131 | Cut a word into pieces that read the same from both ends, in every possible way.
51 | Put n queens on a board so that none of them can attack another.
:::

## Graphs

Many of these questions show you a grid and don't mention a graph at all. Each cell is a node, and its neighbours are the cells next to it. For most of them you need one of the two walks from [[trees-and-graphs]]. Take breadth-first search if the question asks for the fewest steps, and otherwise the one that you can write faster.

There is one more tool that you haven't seen. Imagine a party where nobody knows anybody at first. When two people shake hands, their groups become one group. Now and then somebody asks whether two of the guests belong together. You could search the whole graph each time. It is faster if every group has a leader. Each guest remembers one person who is closer to the leader, and the leader remembers himself. To find out which group you are in, you ask along this chain until you reach the leader. To join two groups, one leader begins to follow the other. This is called ==union-find==.

::: fig groups
Tap on two guests to let them shake hands. The arrows show whom each of them follows.
:::

```py run
def find(follows, x):
    while follows[x] != x:
        follows[x] = follows[follows[x]]    # shorten the chain
        x = follows[x]
    return x

def join(follows, a, b):
    a, b = find(follows, a), find(follows, b)
    follows[a] = b
    return a != b        # False if they were together already

follows = list(range(6))
for a, b in [(0, 1), (2, 3), (1, 3), (0, 2)]:
    print(a, b, join(follows, a, b))
print(len({find(follows, x) for x in range(6)}), "groups")
```

In the line with the comment, everybody skips one person on the way to the leader, and because of this the chains stay very short. Look at the last handshake. It joined two people who already belonged together, so it closed a circle in the graph. One of the questions below asks for exactly that.

::: leetcode
733 | Fill an area with a new colour, as in a paint program.
200 | How many islands are on the map?
994 | How many minutes does it take until every orange is rotten?
133 | Copy a whole graph.
207 | Can you take all the courses if some of them need others first?
743 | How long does it take until a signal has reached everybody?
---
695 | How large is the largest island?
547 | How many groups of connected cities are there?
210 | Give an order in which you can take all the courses. PyTorch orders the steps of a network in the same way.
684 | Which line closes a circle?
417 | From which places does the water flow into both oceans?
399 | You know a/b and b/c. What is a/c?
787 | Find the cheapest flight with at most k stops.
127 | Get from one word to another by changing one letter at a time.
:::

## Dynamic programming

This is the group that people fear the most, and the only cure is to do many of them. Before you write any code, answer the three questions from [[recursion-and-dp]] on paper. What does one box of the table mean? How does it follow from boxes that you already know? Which boxes can you fill in at the start? If you can answer these, the program has about five lines.

::: leetcode
70 | In how many ways can you climb a staircase?
198 | Take as much as you can without entering two houses side by side.
53 | Find the piece of a list with the largest sum.
322 | Pay an amount with as few coins as possible.
139 | Can a text be cut into words from a list? A tokeniser has the same problem.
300 | Find the longest sequence that keeps rising.
62 | In how many ways can you walk through a grid?
1143 | Find the longest sequence of letters that two texts have in common. A well-known score for summaries, ROUGE-L, is built on this.
72 | How many changes turn one word into another? Speech recognisers are judged by it.
---
213 | The houses again, but now they stand in a circle.
5 | Find the longest piece of a text that reads the same from both ends.
91 | If A is 1 and Z is 26, in how many ways can you read 226?
152 | Find the piece of a list with the largest product.
64 | Find the cheapest way through a grid.
416 | Can the numbers be divided into two groups with the same sum?
221 | Find the largest square of ones in a grid.
:::

## Times that overlap, and greedy choices

A room is booked from 9 to 11, from 14 to 15 and from 10 to 12. When is it in use? As long as the times are in no order, a question like this is confusing. So the first step is nearly always to sort them by their beginning. After that, you have to compare each one only with the last one that you have kept. If it begins before that one is over, the two are joined. If not, something new begins.

::: fig times
The times are sorted first, and then they are joined one after another.
:::

```py run
def in_use(times):
    joined = []
    for start, end in sorted(times):
        if joined and start <= joined[-1][1]:
            joined[-1][1] = max(joined[-1][1], end)
        else:
            joined.append([start, end])
    return joined

print(in_use([(9, 11), (14, 15), (10, 12)]))
```

Other questions in this group are solved by taking what looks best at the moment, without ever going back. A method like that is called ==greedy==. You have seen that it can go wrong, when we wanted to pay with few coins. It is right only if you can say why an early choice never hurts you later. Suppose that many meetings overlap and you want to keep as many of them as you can. Then keep the one that ends first, because no other choice leaves more time for the rest. If you can't find a sentence like this, try dynamic programming.

::: leetcode
56 | Join all the times that overlap.
435 | How many meetings must be cancelled so that no two overlap?
55 | Every number says how far you may jump. Can you reach the end?
---
57 | Put a new time into a list that is already sorted.
45 | Reach the end with as few jumps as possible.
134 | At which petrol station must you start so that the petrol lasts for the whole round?
763 | Cut a text into pieces so that each letter appears in only one of them.
:::

## Grids and bits

A photo is a grid of numbers, and so is a matrix. NumPy does all of this in one line, and here you do it by hand. The questions are not deep, but it is easy to be wrong by one at the border. Write down which row and column a cell has before and after the change, and look for the rule.

Three of the questions are about the single bits of a number, which you know from [[what-a-computer-does]]. The most useful tool for them is `^`. It compares two numbers bit by bit, and gives 0 where they are equal and 1 where they differ. So a number that meets itself disappears.

```py run
alone = 0
for n in [5, 9, 5, 3, 9]:
    alone ^= n
print(alone)
```

Every number that comes twice cancels out, and the one without a partner is left.

::: leetcode
867 | Swap the rows and the columns.
48 | Turn a picture by 90 degrees without a second one.
54 | Read a grid in a spiral, from the outside to the centre.
2373 | Give the largest value of every 3 by 3 window. This is max pooling with two dimensions.
---
566 | Give a matrix another shape, as `reshape` does.
661 | Replace every pixel by the average of the pixels around it. This is a convolution.
73 | If a cell is zero, clear its whole row and column.
304 | Answer many questions about the sum of a rectangle.
50 | Calculate a high power with very few multiplications.
136 | Every number has a partner except one. Which one?
191 | How many ones does a number have when it is written in bits?
268 | Which number is missing?
:::

## Drawing at random

You won't find much of this in other lists, but it is close to what you will do every day. A language model draws its next token at random, and a data loader shuffles its examples.

How do you draw when the chances are not equal? Take a strip of paper and cut it into pieces, and give each piece a length that fits its chance. Then drop a needle somewhere on the strip and look which piece it has hit. In a program, the borders between the pieces are prefix sums, and binary search finds the piece.

::: fig needle
A strip of paper with four words. After many needles, the shares come close to the chances.
:::

```py run
import random
from bisect import bisect
from itertools import accumulate

def draw(weights):
    borders = list(accumulate(weights))
    return bisect(borders, random.random() * borders[-1])

random.seed(1)
count = [0, 0, 0]
for _ in range(10_000):
    count[draw([1, 3, 6])] += 1
print(count)
```

And how do you choose one item fairly from a stream when you don't know how long it will be? Take the first item. When the second one comes, swap with a chance of one half. When the third one comes, swap with a chance of one third, and so on. At every moment, each of the items so far has the same chance of being the one in your hand. This is called ==reservoir sampling==, and it is how you take a fair sample from a log that is too long to store.

::: leetcode
384 | Shuffle a list so that every order is equally likely.
528 | Draw a place with a chance that fits its weight. A language model chooses its next token like this.
382 | Choose a random item from a list whose length you don't know.
---
380 | Add, remove and draw at random, each of them in constant time.
470 | You have a fair die with seven sides. Make one with ten sides from it.
:::

## Asking a database

For many jobs with data there is a round about SQL, and [[sql]] has prepared you for it. LeetCode shows you a few small tables and tells you what the result should look like. Before you write anything, look for the traps. Are there people without any order? Are there two people with the same salary? What should come out if the table is empty? You can also solve these with pandas, which is good practice for [[pandas]].

::: leetcode
175 | List all people with their address, also those who have none.
183 | Who has never ordered anything?
197 | On which days was it warmer than on the day before?
570 | Which managers have at least five people under them?
176 | Find the second highest salary, or nothing if there is none.
184 | Who earns the most in each department?
---
180 | Which numbers come at least three times in a row?
1934 | What share of the messages did each person confirm?
178 | Rank the scores, with the same rank for equal ones.
185 | Who earns one of the three highest salaries in each department?
550 | What share of the players came back on the next day?
1204 | Who is the last person that the bus can still carry?
1321 | Calculate an average over seven days that moves along.
262 | What share of the trips was cancelled on each day, without the blocked users?
:::

## With an assistant beside you

Some companies now have a round in which you may use an AI assistant. The problem is larger then, and often it is a small project with several files. They watch how you divide the work, how you test what the assistant has written, and whether you notice when it is wrong. But the older kind of round, in which you are on your own, is still there in most places, and you often get both. You will need the ideas from this chapter in either case, because it is very hard to judge a program if you couldn't have written it.

::: try
Before you open LeetCode, find out whether you can recognise the ideas. To which group of this chapter does each of these questions belong?

1. A garage writes down when each car comes and when it leaves. How many cars were there at the same time, at most?
2. The cables between some computers are laid one after another. After which cable are all the computers connected?
3. In a street, every house looks to the right. How far can it see until a taller house is in the way?
4. Find all the files whose names begin with "report".
5. A radio station wants to give a prize to one of its callers. It doesn't know how many people will call before the show is over.
6. Find the shortest piece of a text that contains every vowel.
---
1. The times overlap, so you sort. Here it helps to sort all the arrivals and departures together. You count one up when a car comes and one down when a car leaves, and remember the largest count.
2. Groups grow together, which means union-find. Every successful `join` leaves one group less, and you stop when there is only one.
3. You look for the next item that is larger, and that is the monotonic stack.
4. A trie, or a sorted list with binary search.
5. Reservoir sampling. The nth caller replaces the earlier one with a chance of one in n.
6. A window that slides. It grows until all the vowels are inside, and then it shrinks from the left.
:::

::: quiz
Q. When should you tick a question on the list?
+ When you have solved it without any help | Yes. If you have read the solution, come back after a few days and try again.
- As soon as you have understood the solution | Understanding a solution feels like being able to write it, but it isn't the same.
- When your program has passed the tests on LeetCode | It may have done so with a lot of help. The question is whether you can do it alone.
Q. What does the stack hold in the method for the warmer days?
+ The days that are still waiting for a warmer one | Yes. They are always in order, with the warmest one at the bottom.
- The warmest days so far | A cold day sits on the stack too, until a warmer one comes.
- All the days from the beginning | A day leaves the stack as soon as its question is answered.
Q. In union-find, `join` returns False for two people. What do you know?
+ They were already in the same group | Yes. In a graph, this means that the new line closes a circle.
- They have never met anybody | Then each of them would be a group of one, and `join` would put them together.
- One of them is the leader | This can happen in either case. What counts is whether both have the same leader.
Q. You sort the meetings by their end and keep every one that begins after the last one that you kept. What kind of method is this?
+ A greedy one | Yes. It takes the meeting that ends first and never goes back. This works because no other choice would leave more time.
- Dynamic programming | There is no table here and no smaller question that is asked again.
- Backtracking | Backtracking would take choices back and try others.
:::
