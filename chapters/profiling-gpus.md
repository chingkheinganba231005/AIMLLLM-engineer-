---
needs: fast-pytorch, cuda-memory
---
Your program is slow, and you have a feeling why. Your feeling is probably wrong. This isn't an insult. Even people who have written fast programs for twenty years guess badly, and so they have made it a rule never to improve anything before they have measured it. In this chapter you will learn the tools for measuring, and a simple drawing that tells you how fast your program could be at best.

## The first look

The command `nvidia-smi` shows all the cards in the computer and how busy they are. It looks something like this.

```out
| GPU  Name              Temp   Pwr: Usage/Cap |   Memory-Usage | GPU-Util |
|   0  NVIDIA H100 80GB   41C   212W / 700W    | 61530MiB / 81559MiB |  98% |
```

Many people look at the last number, see 98%, and are happy. But this number only says for how much of the time at least one kernel was running. If a single small kernel uses one of the 132 SMs, it still counts as busy. The number for the power is more honest. A card that is allowed to use 700 watts and uses only 212 isn't working hard. When the tensor cores are really busy, the card gets close to its limit.

## Who takes the time?

The next step is to find out which operations take the time. PyTorch has a tool for this, which is called a ==profiler==.

```py torch
import torch
from torch import nn
from torch.profiler import profile, ProfilerActivity

model = nn.TransformerEncoder(
    nn.TransformerEncoderLayer(d_model=256, nhead=8, batch_first=True),
    num_layers=4, enable_nested_tensor=False)
x = torch.randn(8, 256, 256)
model(x).sum().backward()                       # warm up

with profile(activities=[ProfilerActivity.CPU]) as prof:
    for _ in range(5):
        model(x).sum().backward()

rows = sorted(prof.key_averages(), key=lambda r: -r.self_cpu_time_total)
total = sum(r.self_cpu_time_total for r in rows)
print(f"{'operation':34} {'calls':>6} {'share':>6}")
for r in rows[:7]:
    print(f"{r.key[:34]:34} {r.count:6} {r.self_cpu_time_total / total:6.0%}")
```

The names look a little strange, because they are the names of the C++ functions inside PyTorch. In our list you can find `bernoulli_`, which draws the random numbers for the dropout. Most people would never have guessed that this takes a noticeable part of the time, and this is why we measure.

On a graphics card you add `ProfilerActivity.CUDA` to the list and look at `self_device_time_total`. In a healthy transformer, the matrix multiplications are at the top. If you find something else there, such as copying, a softmax, or a function that you had forgotten, you have found your first task.

## Looking at the timeline

A list tells you what takes the time, but not where the gaps are. For this you look at a timeline, in which every kernel is a small bar. With `prof.export_chrome_trace("trace.json")` you store it, and you can open the file in a browser at the address `ui.perfetto.dev`. NVIDIA has its own program for this, Nsight Systems, which also shows the transports and the processor.

::: fig gaps
Four timelines that you will see again and again. Choose one, and think about the cause before you read the text.
:::

## What is possible at best?

Suppose that a kernel takes 3 milliseconds. Is this good or bad? You can only say this if you know how fast it could be. There are two limits. The chip can't do more calculations per second than its units allow, and the memory can't deliver more bytes per second than its bandwidth. Which of the two is reached first depends on the kernel.

The important number is how many calculations a kernel does for each byte that it gets from the memory. This is called its ==arithmetic intensity==. When we add two lists of numbers with 32 bits, we read 8 bytes and write 4 for a single addition, so the intensity is $1/12$. In a multiplication of large matrices, each number is used many times, and the intensity can be over a thousand.

$$\text{speed} \le \min\big(\text{peak of the chip},\; \text{bandwidth} \times \text{intensity}\big)$$

If you draw this formula with logarithmic axes, you get a slope and then a flat line. It looks like the roof of a house, and so it is called the ==roofline model==.

::: fig roof
The roof of an H100 for numbers with 16 bits. Tap on an operation to see its limit.
:::

If your kernel is under the slope, the memory is the limit, and more calculating units wouldn't help at all. You need to use each byte more often, with tiling or fusion. If it is under the flat part, the units are the limit. Then smaller numbers help, or a better use of the tensor cores. And if it lies far below the roof, something else is wrong, and it is worth looking closer.

```py run
PEAK, BAND = 989e12, 3.35e12               # H100 with 16-bit numbers

def limit(name, flops, bytes_moved):
    i = flops / bytes_moved
    best = min(PEAK, BAND * i)
    why = "memory" if BAND * i < PEAK else "calculation"
    print(f"{name:32} {i:8.2f} per byte  {best / PEAK:7.2%} of the peak  ({why})")

n = 4096
limit("add two lists", 1, 3 * 2)
limit("multiply matrices, 4096", 2 * n**3, 3 * n**2 * 2)
limit("matrix times one vector", 2 * n**2, n**2 * 2)
limit("matrix times 64 vectors", 2 * n**2 * 64, (n**2 + 2 * n * 64) * 2)
```

Look at the last two lines, because they explain a lot about language models. When a model writes for a single user, each weight is fetched from the memory and used only for one token. This is a matrix times one vector, and the card reaches less than one percent of its peak. If it writes for 64 users at the same time, each weight is fetched once and used 64 times. This is why services for language models collect many requests, as you will see in [[batching-and-paging]].

## How much can you win?

Suppose that you make one part of your program ten times faster, and this part took 60% of the time. How much faster is the whole program?

::: fig amdahl
The share that you improve, and how much faster it gets.
:::

The other 40% take as long as before. So the whole program needs $0.4 + 0.06 = 0.46$ of the old time, which is only 2.2 times faster. Even if the part took no time at all, you would never get beyond 2.5. This is ==Amdahl's law==. So always work on the part that takes the longest. A clever trick for something that needs 3% of the time isn't worth an afternoon.

$$\text{gain} = \frac{1}{(1 - p) + p / s}$$

Here $p$ is the share of the part and $s$ says how many times faster it has become.

## An order that works

First, measure the time of a whole step, and write it down. Then look at the timeline. Are there gaps, or is the card busy all the time? If there are gaps, look at the data loading and at the places where the processor waits, as described in the last chapter. If there are none, look at the list of the operations, take the largest one, and ask what its limit is according to the roofline. Change one single thing. Measure again. If it didn't help, take it back.

For a single kernel that you have written yourself, there is Nsight Compute. It tells you how often the threads were waiting and for what, how much of the shared memory you use, and where in your source code the time is lost.

And at some point, stop. A training run that takes ten hours and not eleven is nice, but a better idea for the data may save you the whole training.

::: try
A step of your training takes 200 ms. The profiler says that 90 ms are spent on matrix multiplications, 60 ms on waiting for data, 30 ms on the attention, and 20 ms on everything else. You can halve the time of the multiplications in a week, or remove the waiting in an hour. How fast is a step in both cases, and what do you do first?
---
```py run
def gain(p, s):
    return 1 / ((1 - p) + p / s)

print(f"multiplications twice as fast: {200 / gain(90 / 200, 2):.0f} ms")
print(f"no more waiting:               {200 / gain(60 / 200, 1e9):.0f} ms")
```

With the first you get to 155 ms and with the second to 140 ms. So you remove the waiting, which brings more and takes only an hour. After this, the multiplications make up 64% of the time, and it is a good moment to think again.
:::

::: quiz
Q. `nvidia-smi` shows a utilisation of 100%, but the card uses only 200 of 700 watts. What does this mean?
+ There is always some kernel running, but the card is far from its limit | Yes. The power tells you more than the percentage.
- Everything is perfect | The card could do much more.
- The card is broken | It does what it is told. The program doesn't use it well.
Q. A kernel does one calculation for every ten bytes. What limits it?
+ The bandwidth of the memory | Yes. The calculating units are waiting for numbers most of the time.
- The number of calculating units | They would be the limit at several hundred calculations per byte.
- The size of the memory | This matters for whether the data fits, and not for the speed.
Q. You make a part ten times faster that took 10% of the time. How much faster is the whole?
+ About 1.1 times | Yes. The other 90% haven't changed.
- 10 times | This would only be true if the part were the whole program.
- 5 times | Look at the formula of Amdahl again.
Q. Why is it slow when a language model writes for a single user?
+ Each weight is fetched from the memory and used for only one token | Yes. With many users at once, the same transport does much more work.
- One user types too slowly | The model doesn't wait for the typing while it writes.
- The softmax takes most of the time | It is only a small part of the work.
:::
