---
needs: recursion-and-dp
---
Lists are good for things that come one after another. Many things in life have a different shape. A company has a boss, the boss has managers, and each of the managers has a team. A city has streets that meet at crossings, and you can go from one place to another in many ways. The first shape is a tree and the second is a graph. Both of them will follow us to the end of this book, because a decision tree is a tree, and a neural network, seen in the right way, is a graph.

## Trees

A ==tree== begins with one item at the top, which is called the ==root==. Every item can have some items below it, and we call those its children. An item without children is a ==leaf==. In computer science trees are drawn upside down, with the root at the top, and nobody remembers why.

In [[recursion-and-dp]] you worked out the size of a folder. Folders are a tree, and the method we used there works for all trees. Do something with this item, and then do the same with each of its children.

```py run
class Person:
    def __init__(self, name, team=()):
        self.name = name
        self.team = list(team)

boss = Person("Ibemhal", [
    Person("Sana", [Person("Tomba"), Person("Leima")]),
    Person("Chaoba"),
])

def show(person, depth=0):
    print("   " * depth + person.name)
    for p in person.team:
        show(p, depth + 1)

def count(person):
    return 1 + sum(count(p) for p in person.team)

show(boss)
print(count(boss), "people")
```

## A tree that keeps things in order

In a ==binary tree== every item has at most two children, a left one and a right one. If we add one more rule, the tree becomes a tool for searching. Everything on the left of an item must be smaller than the item, and everything on the right must be larger. Such a tree is called a binary search tree.

To find a number, start at the root. If your number is smaller, go left, and if it is larger, go right. At each step you leave one whole side of the tree behind you, so this is binary search again, drawn as a picture. To add a number, you walk down in the same way until you come to an empty place, and you put it there.

::: fig bst
Add numbers and watch each of them find its place. Then start again and add 10, 20, 30, 40, 50 in this order to see what can go wrong.
:::

When the tree is bushy, it has about $\log n$ levels, and finding or adding something takes $O(\log n)$. But if you add numbers that are already in order, every new one goes to the right of the last one, and the tree turns into a long chain. Then you are back at $O(n)$. There are clever versions of the tree that rearrange themselves to stay bushy, and databases use a relative of these to find one row among millions. You will see that in [[sql]].

## Heaps

Sometimes you don't need everything in order. You only want to know which item is the smallest, again and again, while new ones keep arriving. A hospital has this problem. The most urgent patient goes next, and at any moment another patient may come in.

A ==heap== is made for this. It is a binary tree with a weaker rule: every item is smaller than its children. So the smallest is always at the root, and you can look at it at once. Beyond that, the heap makes no promises about the order. Adding an item or taking out the smallest needs $O(\log n)$ steps, because the item only has to travel up or down one branch of the tree.

In Python, a heap is an ordinary list that is looked after by the functions of the module `heapq`.

```py run
import heapq

waiting = []
heapq.heappush(waiting, (3, "sore throat"))
heapq.heappush(waiting, (1, "heart attack"))
heapq.heappush(waiting, (2, "broken arm"))

while waiting:
    print(heapq.heappop(waiting))
```

A very common use is to find the largest few out of a very long list. Suppose you have a million search results with scores, and you want the best ten. You could sort all of them, but that is a waste. Keep a heap with the ten best so far. For each new score, compare it with the smallest of the ten, and swap if the new one is better. This needs only one pass, and the heap never has more than ten items. Python has it ready as `heapq.nlargest(10, scores)`. We will come across this again when a language model has to choose among its most likely next words.

## Graphs

A ==graph== is a set of points with lines between some of them. The points are called ==nodes== and the lines are called ==edges==. Your friends form a graph, where an edge means that two people know each other. So do the web pages of the internet, where an edge is a link. Sometimes the edges have a direction, because a page can link to another one without being linked back. Sometimes they have a number on them, such as the length of a road.

The usual way to store a graph in Python is a dictionary that gives you the neighbours of each node.

```py run
roads = {
    "home": ["market", "school"],
    "market": ["home", "station"],
    "school": ["home", "station", "library"],
    "station": ["market", "school"],
    "library": ["school"],
}
print(roads["school"])
```

A tree is a graph too, but a very tidy one, because there is only one way to get from the root to any item. In a general graph you can walk in circles. Whenever you explore a graph, you therefore have to remember where you have already been, or you may walk for ever.

## Two ways to explore

Imagine you are in a maze and you want to visit every corner of it. There are two natural plans.

The first plan is to follow one path as far as it goes. When you get stuck, you go back to the last crossing where there was another way and try that one. This is ==depth-first search==, or DFS.

The second plan is to be careful and to spread out evenly. First visit all the places that are one step away, then all the places that are two steps away, and so on, like the ring that spreads when you drop a stone into water. This is ==breadth-first search==, or BFS.

::: fig maze
The numbers show the order in which the places are visited, starting from the blue one. The green place is the goal, and the line shows the path that was found.
:::

You might expect that the two need very different programs. In fact there is only one difference between them. Both keep a collection of places that they have seen but not yet visited. DFS takes the newest one, so it uses a stack. BFS takes the oldest one, so it uses a queue.

```py run
from collections import deque

def bfs(graph, start, goal):
    came_from = {start: None}
    waiting = deque([start])
    while waiting:
        here = waiting.popleft()
        if here == goal:
            break
        for there in graph[here]:
            if there not in came_from:
                came_from[there] = here
                waiting.append(there)
    path = [goal]
    while came_from[path[-1]] is not None:
        path.append(came_from[path[-1]])
    return path[::-1]

print(bfs(roads, "home", "library"))
```

The dictionary `came_from` does two jobs. It remembers which places have been seen, and it remembers for each place where we came from, so that at the end we can walk back from the goal to the start. The `[::-1]` turns a list around. If you replace `popleft()` with `pop()`, the program becomes a depth-first search.

Because BFS spreads out evenly, the first time it reaches a place, it has done so with the smallest number of steps. So when somebody asks you for the shortest way in a graph where every step counts the same, the answer is BFS. DFS gives you some way, and it may be a long one. On the other hand, DFS is easy to write with recursion, and it is good for questions like "is there any way at all?" and "does this graph have a circle in it?"

## When the edges have lengths

If the roads have different lengths, the way with the fewest steps may not be the shortest one. We need one small change. We always go on from the place that is nearest to the start so far, and for "give me the smallest again and again" we have the heap. This method is called ==Dijkstra's algorithm==, after the Dutch computer scientist who thought of it in a café in 1956.

```py run
import heapq

km = {
    "home": {"market": 2, "school": 7},
    "market": {"home": 2, "school": 3, "station": 8},
    "school": {"home": 7, "market": 3, "station": 1},
    "station": {"market": 8, "school": 1},
}

def shortest(graph, start):
    best = {}
    waiting = [(0, start)]
    while waiting:
        far, here = heapq.heappop(waiting)
        if here in best:
            continue
        best[here] = far
        for there, length in graph[here].items():
            heapq.heappush(waiting, (far + length, there))
    return best

print(shortest(km, "home"))
```

The direct road from home to school is 7 kilometres long, but going through the market takes only 5, and the program found that.

## Doing things in the right order

Here is one more job for graphs, and it is one that matters for deep learning. You want to cook a meal, and some steps have to be done before others. The rice must be washed before it is boiled, and the vegetables must be cut before they are fried. If you draw an arrow from each step to the steps that have to wait for it, you get a graph with directions. An order in which every step comes after everything it needs is called a ==topological order==.

```py run
needs = {
    "wash rice": [],
    "boil rice": ["wash rice"],
    "cut vegetables": [],
    "fry vegetables": ["cut vegetables"],
    "serve": ["boil rice", "fry vegetables"],
}

def order(needs):
    done = []
    def visit(step):
        if step in done:
            return
        for before in needs[step]:
            visit(before)
        done.append(step)
    for step in needs:
        visit(step)
    return done

print(order(needs))
```

This is a depth-first search. Before a step is written down, everything that it needs is written down. It only works when there is no circle in the graph, because if A has to wait for B and B has to wait for A, nobody can ever begin.

When PyTorch trains a neural network, it records every calculation as a node in a graph, with arrows to the calculations that use its result. To find out how each number influenced the final error, it walks through this graph in reverse topological order. You will write a small version of that yourself in [[backpropagation]], and it will have a function that looks almost the same as `visit`.

::: try
You are given a picture made of rows of text, where `#` is land and `.` is water. How many islands are there? Two pieces of land belong to the same island if they touch along an edge. Whenever you find land that hasn't been seen yet, you have found a new island, and you should then visit all of it so that it isn't counted twice.

```py run
sea = ["##..#",
       "#...#",
       "..#..",
       ".##.#"]
```
---
```py run
sea = ["##..#",
       "#...#",
       "..#..",
       ".##.#"]

def count_islands(sea):
    seen = set()
    islands = 0
    for r in range(len(sea)):
        for c in range(len(sea[0])):
            if sea[r][c] == "#" and (r, c) not in seen:
                islands += 1
                stack = [(r, c)]
                while stack:
                    a, b = stack.pop()
                    if (a, b) in seen:
                        continue
                    seen.add((a, b))
                    for x, y in [(a+1, b), (a-1, b), (a, b+1), (a, b-1)]:
                        if 0 <= x < len(sea) and 0 <= y < len(sea[0]):
                            if sea[x][y] == "#":
                                stack.append((x, y))
    return islands

print(count_islands(sea))
```
:::

::: quiz
Q. In a binary search tree with 50 at the root, where is the number 30?
+ Somewhere on the left side | Yes. Everything on the left of an item is smaller than the item.
- Directly under the root, on the left | It could be, but it may also be further down on that side, depending on the order in which the numbers were added.
- On either side, depending on when it was added | The order of adding changes how deep it sits. It doesn't change the side.
Q. You want the way with the fewest changes of train. Which search do you use?
+ Breadth-first search | Yes. It visits all places that are one step away, then two, so it finds the goal with the fewest steps.
- Depth-first search | It follows one line to the end first, and may reach the goal by a long detour.
- Binary search | That one is for values in order. A railway map has no such order.
Q. Why do we have to remember visited nodes in a graph?
+ A graph can contain circles, and we could go round for ever | Yes. In a tree this can't happen, because there is only one way to each item.
- To be able to print them at the end | You may want to do that, but the search needs it for a more important reason.
- Because a dictionary can't hold the same key twice | This is true of dictionaries, but it is not the reason why the search needs a memory.
Q. What is a heap good for?
+ Getting the smallest item again and again while new ones arrive | Yes. Looking at the smallest is immediate, and adding or removing takes $O(\log n)$.
- Keeping all items in order from small to large | A heap only promises that the smallest is on top. The rest is only loosely ordered.
- Finding out quickly whether a value is present | For that you would use a set. In a heap you would have to look through everything.
:::
