---
needs: speed-of-programs, terminal
---
In the first chapter we compared the computer to a kitchen. The cook was the processor, the worktop was the memory, and the store room was the storage. That picture is good enough to write programs. To write fast programs, and to understand graphics cards later, we have to look a little closer. You will see that a modern processor spends most of its life waiting for data, and that a kitchen can have more than one cook.

## The ladder of memory

There are many kinds of memory in a computer, and they form a ladder. At the top they are tiny and very fast. The lower you go, the larger and slower they get. The processor can only calculate with numbers that are at the very top, in its registers, so everything has to climb the ladder before it can be used.

The times are so short that it is hard to feel the differences. So let us pretend that one step of the processor, which really takes about a third of a nanosecond, lasts one second. A nanosecond is a billionth of a second.

::: fig ladder
How long the processor waits for a piece of data, in real time and in a world where one step of the processor takes a second. The numbers are typical for a computer of today.
:::

Look at the step from the cache to the main memory, and then at the one from the main memory to the disk. If the thing you need is in the nearest cache, you wait a few seconds. If it is in the main memory, you have time to make a cup of tea. If it is on the disk, you can go on holiday for a few days. So a program that keeps asking for things far down on the ladder is slow, even if it does very little arithmetic.

## Caches

The steps between the registers and the main memory are called ==caches==. They hold copies of the data that was used most recently, because a program that has just used something will probably use it again soon. There are usually three of them, called L1, L2 and L3. You don't control them from your program. The processor fills them by itself. But you can write your program so that it gets on well with them.

When the processor fetches one number from the main memory, it doesn't bring only that number. It brings the whole stretch of 64 bytes around it, which is called a ==cache line==. That is eight ordinary numbers of 8 bytes each. The reason is the same as when you go to a shop that is far away. If you have to walk all the way for the milk, you also bring the eggs and the bread that stand next to it.

So if you go through memory in order, one trip serves the next eight numbers. If you jump around, each number needs a trip of its own.

::: fig lines
A table is stored row after row. Going along the rows uses everything that each trip brings. Going down the columns throws most of it away.
:::

You can measure this. The two parts below add up the same numbers, once by rows and once by columns. `numpy` is a package for tables of numbers, and we will get to it properly in [[numpy]].

```py run
import time
import numpy as np

a = np.ones((3000, 3000))

def by_rows():
    return sum(a[i, :].sum() for i in range(3000))

def by_columns():
    return sum(a[:, j].sum() for j in range(3000))

def best_time(work):
    times = []
    for _ in range(3):
        start = time.perf_counter()
        work()
        times.append(time.perf_counter() - start)
    return min(times)

print("Same sum:", by_rows() == by_columns())
print("Rows are faster:", best_time(by_rows) < best_time(by_columns))
```

On the machine where I tried it with a table of 6000 by 6000, the rows took 0.03 seconds and the columns took 0.08. The arithmetic is the same. All of the difference is waiting.

## Why a Python list is slow for numbers

A Python list of a million numbers doesn't hold the numbers. It holds a million references, and each of them points to a number object somewhere else in memory. When Python adds them up, it has to follow each reference, look at what type of thing it finds there, and only then add. A NumPy array stores the bare numbers side by side.

```text
list:    [ * ][ * ][ * ]          array:  [ 7 ][ 2 ][ 9 ]
           |    |    |
           v    v    v
          (7)  (2)  (9)
```

The list with its number objects takes about 36 megabytes, and the array takes 8. And because the values lie side by side, the processor can use them eight at a time. This is the main reason why all machine learning in Python is done with arrays.

## More than one cook

For a long time, processors became faster every year. Around 2005 this came to an end, because they would have got too hot. Since then the makers have put several processors into one chip, and each of them is called a ==core==. A laptop has perhaps eight or twelve, and a large server can have more than a hundred. If you want your program to be quicker, you have to give work to more than one of them, and there are two ways to do that.

One way is to open a second kitchen. You start another process, with its own cook and its own worktop. The two can't get in each other's way, because they share nothing. But if one of them needs something from the other, it has to be packed up and carried across.

The other way is to put a second cook into the same kitchen. This is called a ==thread==. All the threads of a process share the same memory, so they can use each other's data without copying it. The price is that they can bump into each other.

## When two cooks reach for the same bowl

Suppose two threads count visitors, and both of them use the same variable. To add one, a thread reads the number, adds one to it, and writes it back. These are three steps, and the other thread can come in between.

::: fig race
Two threads each want to add one. The result should be 7. Step through both orders of events.
:::

This is called a ==race condition==. It is one of the nastiest kinds of mistake, because the program is right most of the time and wrong only when the timing is unlucky. When you try to find the mistake, it doesn't show itself.

The usual remedy is a ==lock==. A thread must take the lock before it touches the shared variable, and it gives the lock back afterwards. While it has the lock, everybody else who wants it must wait.

```py name:with_a_lock.py
import threading

count = 0
lock = threading.Lock()

def visitor():
    global count
    with lock:
        count += 1
```

Locks bring a trouble of their own. If thread A holds the first lock and waits for the second, and thread B holds the second and waits for the first, they will wait for each other for ever. This is called a ==deadlock==. The simplest way to avoid it is to let all threads take the locks in the same order, or to share as little as possible in the first place.

## Python and its one microphone

Python has a peculiarity that you need to know about. Imagine a meeting with only one microphone, where people may only speak while they are holding it. The usual version of Python has such a microphone, and it is called the ==GIL== (global interpreter lock). However many threads you start, only one of them can run Python code at any moment.

Here is what I measured with a small program on a machine with two cores. The first job only waits, as a program does when it is waiting for an answer from a website. The second job counts to twenty million in Python.

```out
waiting, one by one          4.0 s
waiting, 8 threads           0.5 s
counting, one by one         1.3 s
counting, 2 threads          1.5 s
counting, 2 processes        0.8 s
```

A thread that is waiting puts the microphone down, so eight of them can wait together, and threads help a great deal. A thread that is calculating needs the microphone the whole time, so two threads are no faster than one, and even a little slower because they keep passing it back and forth. Two processes each have their own Python with its own microphone, and they really do run side by side.

This sounds worse than it is. NumPy and PyTorch put the microphone down while they are busy with their calculations, because those are not written in Python. There is now also a version of Python without the GIL, but many packages are still being adapted to it.

So here is a rule that will serve you well for a long time. If your program is slow because it waits for many things, use threads, or the method from the next chapter. If it is slow because it calculates, first see whether NumPy can do the calculation, and if it can't, use several processes.

```py name:many_processes.py
from concurrent.futures import ProcessPoolExecutor

def work(n):
    return sum(i * i for i in range(n))

if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        for answer in pool.map(work, [10**6, 10**6, 10**6]):
            print(answer)
```

## One instruction for many numbers

There is one more way to do several things at once, and it happens inside a single core. Modern processors have wide registers that hold eight numbers next to each other, and instructions that add all eight in one step. This is called ==SIMD==, which stands for "single instruction, multiple data". You rarely use it directly, but NumPy does, and it is one of the reasons why it is so quick.

Keep this idea in the back of your mind. A graphics card takes it much further. It has thousands of small calculating units that all follow the same instructions on different numbers, and part 7 of this book is about how to use them.

::: quiz
Q. A program reads numbers that lie side by side in memory. Why is this faster than jumping around?
+ Each trip to memory brings the neighbours along | Yes. Memory is fetched in lines of 64 bytes, so the next few numbers are already in the cache.
- The processor adds neighbouring numbers without errors | The arithmetic is the same wherever the numbers lie. The difference is in the waiting.
- Numbers side by side take up less space | They take the same space. What you save is trips to the main memory.
Q. What is the main difference between threads and processes?
+ Threads share their memory, and processes each have their own | Yes. Sharing saves copying, but it makes mistakes like race conditions possible.
- Threads run on the graphics card and processes on the processor | Both of them run on the ordinary processor.
- A process can only do one thing, and a thread can do many | It is more the other way round. One process can contain many threads.
Q. You need to download 200 web pages in Python. What helps?
+ Threads, since nearly all the time is spent waiting | Yes. A waiting thread gives up the GIL, so many of them can wait at the same time.
- Nothing helps, because of the GIL | The GIL only stops threads from calculating side by side. Waiting is no problem.
- Sorting the addresses first | The order makes no difference to the waiting.
Q. Two threads run `count += 1` a thousand times each without a lock. What can happen?
+ The result is less than 2000 | Yes. If both read the same old value, one of the two additions is lost.
- The result is more than 2000 | An addition can get lost, but nothing here can be counted twice.
- Python stops with an error | There is no error message. This is what makes race conditions so hard to find.
:::
