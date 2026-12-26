---
needs: how-gpus-work, networks
---
One graphics card is a wonderful thing, but it has limits. A model with 400 billion weights doesn't fit into its memory, and even if it did, the training would take about three thousand years. So large models are trained on hundreds or thousands of cards that work together on one single task. This last part of the book is about how they do it.

The difficulty isn't the calculation. Each card is fast enough. The difficulty is that they have to talk to each other all the time, and talking is slow. So before we divide any work, we look at how the cards talk.

## Many copies of one program

You don't write one program that commands a thousand cards. You write an ordinary program, and it is started once for each card. All the copies run the same code at the same time. Each copy has a number, which is called its ==rank==, and it knows how many there are in total, which is called the ==world size==. The copies differ only in what they do with their number. For example, the copy with rank 3 takes the fourth part of the data.

With PyTorch, the tool `torchrun` starts the copies. The following program can run with any number of processes, and you don't even need a graphics card to try it. With "gloo" the processes talk over the ordinary processor, and with "nccl" they use the graphics cards.

```py made ranks:4 name:talk.py
import torch
import torch.distributed as dist

dist.init_process_group("gloo")          # on graphics cards: "nccl"
rank, world = dist.get_rank(), dist.get_world_size()

x = torch.tensor([float(rank + 1)] * 3)  # each process has its own numbers
dist.all_reduce(x, op=dist.ReduceOp.SUM)

for r in range(world):                   # print one after another
    if r == rank:
        print(f"rank {rank} of {world} has {x.tolist()}", flush=True)
    dist.barrier()
dist.destroy_process_group()
```

It was started with `torchrun --nproc_per_node=4 talk.py`. Before the call, the four processes had 1, 2, 3 and 4. After it, all of them have the sum, which is 10.

## The common patterns

Cards rarely send messages like people who write letters to each other. Nearly always, all of them take part in a pattern at the same moment. These patterns are called ==collective operations==, and there are only a few that you have to know.

::: fig coll
Four cards before and after a collective operation. Each colour belongs to the card where the numbers came from.
:::

==Broadcast== sends the numbers of one card to all the others, for example the starting weights. ==All-gather== collects the pieces of all the cards, and in the end everybody has the complete set. ==All-reduce== adds up the numbers of all the cards, and everybody gets the sum. This is the most important one, because it is used for the gradients. ==Reduce-scatter== also adds up, but each card gets only a part of the sum. If you do a reduce-scatter and then an all-gather, you have an all-reduce, and in fact this is how it is usually built. With ==all-to-all==, every card sends something different to every other card, which is needed for mixtures of experts.

Every card has to take part. If one of them forgets to call the function, or calls another one, the others wait for ever. When a large training run hangs without any message, this is one of the first things to suspect.

## Going round in a ring

How would you add up the gradients of eight cards? The simple way is that seven cards send everything to the first one, which adds them up and sends the result back. But then the first card has to receive seven times as much as the others, and everybody waits for it.

A better way is to put the cards in a circle and to cut the numbers into as many pieces as there are cards. Each card sends one piece to its right neighbour and gets another one from the left. It adds what it has got to its own piece and passes it on in the next step.

::: fig ring
Four cards add up their numbers in a ring. Each has four pieces. The number shows how many cards are already contained in a piece.
:::

With $N$ cards this takes $2(N-1)$ steps, and each card sends in total about twice the size of the gradients, no matter how many cards there are. That is the beauty of it. Nobody is overloaded, and every connection is busy in every step.

## Few large messages

Each message has two costs. There is a fixed time until the first byte arrives, which is called the ==latency==, and then the time for all the bytes, which depends on the bandwidth.

$$\text{time} = \text{latency} + \frac{\text{size}}{\text{bandwidth}}$$

```py run
def send(total, pieces, latency=5e-6, bandwidth=50e9):
    return pieces * (latency + total / pieces / bandwidth)

for pieces in (1, 100, 10_000, 1_000_000):
    t = send(1e9, pieces)
    print(f"1 GB in {pieces:9,} messages: {t * 1000:9.1f} ms")
```

If you send a gigabyte in a million small messages, almost all of the time is spent on waiting for the first byte. It is as if you brought home a bag of rice from the shop, one grain at a time. So all the libraries collect small tensors until they have a few megabytes, and then they send them together.

## The roads between the cards

Not all connections are equally good.

| Connection | Between | Bytes per second |
|---|---|---|
| NVLink | cards in one computer | about 900 billion |
| PCIe | a card and the processor | about 64 billion |
| InfiniBand or fast Ethernet | computers in one hall | 50 to 100 billion |
| normal network | computers in an office | about 1 billion |

Inside one computer, usually with eight cards, ==NVLink== is more than ten times faster than the way to the next computer. So the work has to be divided with this map in mind. What needs to talk a lot should stay inside one computer, and what talks rarely can be spread over many. The newest systems connect 72 cards with NVLink, so that they behave almost like one gigantic card.

==InfiniBand== is a network that was made for such halls. A card can write directly into the memory of a card in another computer, without disturbing the processors. This is called RDMA. There is also a version that runs over special Ethernet switches.

## The slowest one decides

There is one more thing that changes when many cards work together. In each step, all of them have to wait until the last one is ready. If one card out of a thousand is 10% slower, because it is too hot for example, then the whole training is 10% slower. Such a card is called a straggler, and people who run large systems spend a lot of time hunting for them.

::: try
Eight cards have to add up their gradients, which have a size of 14 GB. Each connection carries 400 GB per second. How long does the ring take, if we ignore the latency? How long would it take if one card had to receive everything from the others and send the result back over its one connection?
---
In the ring, there are $2 \cdot 7 = 14$ steps, and in each one a card sends an eighth of the gradients, which is 1.75 GB. That makes 24.5 GB in total, and with 400 GB per second it takes about 61 milliseconds.

In the simple way, the first card receives $7 \cdot 14 = 98$ GB and sends the same amount back. This takes 245 milliseconds in each direction, so about half a second. With more cards, the ring takes only a little longer, and the simple way gets slower and slower.
:::

::: quiz
Q. After an all-reduce with a sum, what does each card have?
+ The sum of the numbers of all the cards | Yes, and all of them have the same one.
- The numbers of all the cards, one after another | This is the result of an all-gather.
- A part of the sum | This is the result of a reduce-scatter.
Q. What is a rank?
+ The number of a process in the group | Yes. It decides which part of the work the process does.
- The speed of a card | The word sounds like it, but it has nothing to do with it.
- The size of a message | This is measured in bytes.
Q. Why are many small tensors packed together before they are sent?
+ Each message has a fixed cost, no matter how small it is | Yes. With one large message, you pay it only once.
- Small tensors are less exact | Their numbers are as exact as all others.
- The network accepts only large messages | It accepts small ones too, but they are inefficient.
Q. Which cards should exchange the most data with each other?
+ The ones in the same computer | Yes. NVLink is more than ten times faster than the network.
- The ones that are furthest apart | This would be the slowest choice.
- It makes no difference | The connections are very different.
:::
