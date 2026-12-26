---
needs: inside-the-machine, matrices
---
Graphics cards were made for games. To show a picture sixty times per second, a computer has to calculate the colour of millions of pixels, and the calculation is the same for each of them. So the engineers built a chip with thousands of small calculating units that all work at the same time. Around 2007, NVIDIA opened these chips for other purposes with a system called ==CUDA==. A few years later, people noticed that neural networks consist almost entirely of the kind of work that such a chip loves. Without this accident of history, there would probably be no large language models today.

If you want to write fast programs, or only understand why some are slow, you have to know how this chip thinks. It thinks very differently from the processor that you met in [[inside-the-machine]].

## Few professors or many children

Imagine that you have ten thousand simple additions to do. You could ask eight professors. Each of them is very fast, can work alone, and understands even complicated instructions. Or you could ask five thousand schoolchildren. Each child is slow and can only follow simple orders. But there are so many of them that they finish long before the professors.

Now take another task, a detective story in which each clue leads to the next one. Here the professors win, because five thousand children can't read one book faster than one child.

The normal processor, the ==CPU==, has a few strong cores, perhaps 8 or 64. The graphics card, the ==GPU==, has thousands of weak ones.

::: fig race
The same amount of work for both. Choose whether the tasks can be done at the same time or only one after another.
:::

So the first question is always whether the parts of the work are independent of each other. In a matrix multiplication each number of the result can be calculated without the others. That is why neural networks fit so well.

## How the chip is built

Let us look at the H100 from NVIDIA, which has been the workhorse of many data centres since 2022. The chip has 132 small processors, and each of them is called a ==streaming multiprocessor==, or SM. You can imagine an SM as a classroom.

In each classroom there are 128 simple calculating units, which are called CUDA cores. That makes 16,896 in the whole chip. There are also four ==tensor cores==. These are special units that can do nothing except multiply small matrices, but they do it extremely fast, and nearly all the work of a neural network is done by them.

Every classroom has its own small blackboard, which is a fast memory that all the children in the room can see. It is called the ==shared memory==. Outside, in the corridor, there is a larger memory for the whole chip, and next to the chip there is the main memory of the card with 80 GB.

## Warps, the rows of children

Now comes the rule that surprises everybody at first. The children don't work alone. They sit in rows of 32, and a row is called a ==warp==. The teacher gives an order, and all 32 children of a row do the same thing at the same moment, each with its own numbers. Such a way of working is called ==SIMT==, which stands for "single instruction, multiple threads".

What happens when the program contains an `if`? Suppose that half of the children have a positive number and half have a negative one. The teacher can't give two orders at once. So first the children with the positive numbers work, and the others sit still. Then it is the other way round.

::: fig warp
A row of 16 threads goes through a program with an `if`. Grey threads are waiting.
:::

This is called ==divergence==. The row needs the time for both ways, although each child goes only one of them. If all the children of a row take the same way, nothing is lost. So on a GPU you avoid branches, or you make sure that neighbours decide in the same way.

## Waiting without wasting time

The main memory of the card is far away from the children. When a row asks for numbers from there, it takes several hundred steps until they arrive. A CPU tries to avoid such waiting with large caches and clever guessing. A GPU does something simpler. It puts this row aside and lets another row work, which has all its numbers already. When the numbers have arrived, the first row goes on.

For this to work, there must be many more rows than can work at the same time. So a GPU is only happy when it has tens of thousands of threads. We can even calculate how many. The memory of the H100 delivers 3,350 billion bytes per second, and each request is on its way for roughly half a microsecond.

```py run
bandwidth = 3.35e12            # bytes per second
waiting = 500e-9               # seconds, roughly
on_the_way = bandwidth * waiting
print(f"{on_the_way / 1e6:.1f} MB must be on the way at any moment,")
print(f"which is {on_the_way / 4:,.0f} numbers with 4 bytes each")
```

If fewer numbers are requested at the same time, the memory isn't fully used. A small task with a thousand numbers is therefore often slower on a GPU than on a CPU. The card only shows what it can do when it gets a lot of work at once.

## The memory ladder

As in a normal computer, there are several kinds of memory, and the fast ones are small.

::: fig ladder
The memories of an H100 and the way to the rest of the computer. The bars show how many bytes per second they can deliver. The scale is logarithmic, and the values for the memories inside the chip are rough.
:::

The most important number in this picture is the relation between the calculating units and the main memory. The H100 can do nearly $10^{15}$ calculations per second with 16-bit numbers, but its memory delivers only about $1.7 \cdot 10^{12}$ such numbers per second. So for each number that comes from the memory, the chip could do almost 600 calculations. If your program does only one, the chip is bored for most of the time.

This explains one of the most important rules for fast programs. Moving numbers is expensive, and calculating is cheap. A good program brings a number into the fast memory once and then uses it as often as possible. You will see this again in [[cuda-memory]] and in [[profiling-gpus]].

The slowest step of all is the way from the memory of the computer to the card. If your program sends small pieces back and forth all the time, even the best card is useless.

## The generations

New cards appear nearly every year. The names change quickly, but look at the trend.

| Card | Year | Memory | Bytes per second |
|---|---|---|---|
| A100 | 2020 | 40 or 80 GB | 1.6 to 2.0 trillion |
| H100 | 2022 | 80 GB | 3.35 trillion |
| H200 | 2023 | 141 GB | 4.8 trillion |
| B200 | 2024 | 192 GB | 8 trillion |
| B300 | 2025 | 288 GB | 8 trillion |

In 2026 NVIDIA introduced the next generation with the name Rubin. AMD makes similar cards, for example the MI300X, and Google builds its own chips, which are called TPUs. The ideas in this chapter apply to all of them.

A card for games, such as the ones with RTX in their name, has the same architecture with less memory. It is a perfect tool for learning CUDA. And if you have none, you can use one for free for a few hours in Google Colab.

::: try
You want to add up a million numbers. On the CPU this takes about 0.2 milliseconds. On the GPU, the calculation itself would take about 0.01 milliseconds. The numbers are in the memory of the computer, and the connection to the card delivers about 50 GB per second. Is it worth it?
---
A million numbers with 4 bytes each are 4 MB. To send them takes $4 \cdot 10^6 / (50 \cdot 10^9) = 0.08$ milliseconds. Together with the calculation this makes 0.09 milliseconds, plus a little time to start the work on the card. So the GPU would be about twice as fast, and most of its time would be spent on the transport.

If the numbers are already on the card, the calculation is 20 times faster. This is why programs send everything to the card once at the beginning and bring back only the result. If you do only one small thing with each number, the transport costs more than you can ever win.
:::

::: quiz
Q. For which task is a GPU a bad choice?
+ A calculation in which every step needs the result of the step before | Yes. Thousands of workers can't help if only one of them has something to do.
- A multiplication of two large matrices | This is what it does best.
- The same formula for ten million pixels | This is what it was made for.
Q. A row of 32 threads meets an `if`, and one single thread goes the other way. What does it cost?
+ The time for both ways | Yes. The 31 others have to wait while the one is working.
- Almost nothing | If all 32 go the same way, it costs nothing. One exception is enough to spoil it.
- The program stops with an error | It works correctly, only more slowly.
Q. Why does a GPU need so many threads?
+ While some of them wait for the memory, others can work | Yes. In this way the long waiting times are hidden.
- Each thread is assigned to one CUDA core for ever | There are many more threads than cores, and they take turns.
- To use up all the memory | The threads need memory, but this isn't their purpose.
Q. Each number that comes from the memory is used for only one addition. What limits the speed?
+ The memory | Yes. The calculating units are waiting most of the time.
- The number of CUDA cores | They have far too little to do.
- The size of the memory | The size decides whether the data fits, and not how fast it moves.
:::
