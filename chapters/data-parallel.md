---
needs: gpus-talking, pytorch
---
The simplest way to use eight graphics cards is to give each of them a complete copy of the model and a different part of the data. A batch of 512 photos is divided into eight groups of 64. Each card calculates the gradient for its own photos. Then the eight gradients are averaged, and every card takes the same step. This is called ==data parallel training==. As long as the model fits into the memory of a single card, this is the way to go.

## Why it gives the same result

The gradient of a batch is the average of the gradients of its examples. If you calculate the average of each group first, and then the average of the eight results, you get the same number, as long as all the groups have the same size. So eight cards with 64 examples each do exactly what one enormous card with 512 examples would do, only faster.

All the copies start with the same weights, and in every step they get the same average gradient. So they stay equal for ever, without anybody having to send the weights around. Only the gradients travel.

::: fig ddp
One step with four cards.
:::

Let us check this with a real program. Four processes calculate the gradient, each for its own part of the data, and then we compare the average with the gradient of the complete batch.

```py made ranks:4 name:same_gradient.py
import torch
import torch.distributed as dist
from torch import nn

dist.init_process_group("gloo")
rank, world = dist.get_rank(), dist.get_world_size()

torch.manual_seed(0)                              # the same everywhere
model = nn.Sequential(nn.Linear(10, 32), nn.Tanh(), nn.Linear(32, 1))
x, y = torch.randn(64, 10), torch.randn(64, 1)

loss = ((model(x) - y) ** 2).mean()               # the complete batch
whole = torch.autograd.grad(loss, model.parameters())

mine = slice(rank * 16, (rank + 1) * 16)          # my quarter of it
loss = ((model(x[mine]) - y[mine]) ** 2).mean()
part = torch.autograd.grad(loss, model.parameters())
for g in part:
    dist.all_reduce(g)                            # add up
    g /= world                                    # and take the average

largest = max((a - b).abs().max().item() for a, b in zip(whole, part))
if rank == 0:
    print(f"loss of rank 0 alone {loss.item():.3f}")
    print(f"largest difference between the gradients {largest:.1e}")
dist.destroy_process_group()
```

The difference is only a rounding error, although each process has seen only a quarter of the examples.

## In practice

You don't have to write the all-reduce yourself. PyTorch has a wrapper for the model that does it, with the name `DistributedDataParallel`, or DDP. This is a complete training script.

```py name:train.py
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

dist.init_process_group("nccl")
local = int(os.environ["LOCAL_RANK"])             # which card in this computer
torch.cuda.set_device(local)

model = DDP(make_model().cuda(), device_ids=[local])
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
sampler = DistributedSampler(data, shuffle=True)
loader = DataLoader(data, batch_size=64, sampler=sampler,
                    num_workers=8, pin_memory=True, drop_last=True)

for epoch in range(10):
    sampler.set_epoch(epoch)                      # a new order each time
    for x, y in loader:
        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()                           # DDP averages in here
        opt.step()
    if dist.get_rank() == 0:                      # only one of them saves
        torch.save(model.module.state_dict(), f"epoch{epoch}.pt")
dist.destroy_process_group()
```

```sh
torchrun --nproc_per_node=8 train.py
```

Compared with a program for one card, only a few lines are new. The `DistributedSampler` gives each process a different part of the data. If you forget it, all the cards calculate the same thing, and you pay for eight cards and get the work of one. If you forget `set_epoch`, each epoch has the same order. And only the process with rank 0 prints and saves, or you get everything eight times.

DDP is cleverer than our little program. It doesn't wait until the backward pass is finished. As soon as the gradients of the last layers are ready, it packs them into parcels of about 25 MB and begins to send them, while the card is still working on the earlier layers. In this way, a large part of the sending costs no extra time.

## How much faster is it?

With eight cards you would like to be eight times faster. You don't quite get there, because the sending takes time.

::: fig speed
How much faster the training becomes with more cards. The dashed line would be perfect.
:::

In the figure, the batch for each card stays the same, and so the total batch grows with the number of cards. This is the comfortable case. The other possibility is to keep the total batch the same. Then each card gets less and less to do, while the sending takes as long as before, and at some point more cards don't help any more.

## The batch gets larger

If you go from one card to eight and keep 64 examples per card, your batch now has 512 examples. The gradient is less noisy, and there are eight times fewer steps in each epoch. If you change nothing else, the model learns less in the same number of epochs.

So the learning rate has to grow. For SGD, people multiply it by the same factor, and for Adam by the square root of it, and a longer warm-up helps to survive the beginning. But this only works up to a certain size. At some point the gradient is already so exact that more examples don't improve it, and you only waste electricity.

## Things to watch

Batch normalisation calculates the mean over the examples on one card only. With 64 examples this is fine. With 4 it isn't, and then you use `nn.SyncBatchNorm`, which takes the mean over all the cards. Layer normalisation has no such problem.

If you want to add up the gradients over several small batches, as in [[fast-pytorch]], the cards would send them after each of these batches, although it is needed only at the end. With `with model.no_sync():` around the first ones, you avoid this.

Every process has to do the same number of steps. If one of them has less data and stops earlier, the others wait for it at the next all-reduce for ever. The setting `drop_last=True` in the DataLoader prevents the most common form of this.

And one last piece of advice. First make your program run well on a single card. Everything that is slow or wrong there will be slow and wrong on eight cards too, only more expensive and harder to find.

::: try
In the program that compares the gradients, give the processes different numbers of examples, for example 10, 18, 16 and 20. Is the average of the four gradients still right? How would you repair it?
---
No, it isn't. The simple average gives every process the same weight, although one of them has seen twice as many examples as another. An example on the first card then counts twice as much as one on the last card.

The repair is to use the sum of the losses and not the mean, to add up all the gradients, and to divide by the total number of examples, which is 64 here. This matters for language models, where the texts on the different cards may contain different numbers of tokens that count for the loss.
:::

::: quiz
Q. What do the cards send to each other in data parallel training?
+ The gradients | Yes. Because all of them take the same step, the weights stay equal.
- The weights | They are sent only once, at the beginning.
- The training data | Each card reads its own part.
Q. You forget the `DistributedSampler`. What happens?
+ Every card trains on the same examples | Yes. The training is as slow as with one card, and there is no error message.
- The program stops | It runs without any complaint.
- The cards get different weights | They stay equal, but the additional cards are useless.
Q. You use 16 cards and not one, with the same batch for each card. What should you think about?
+ The total batch is 16 times larger, so the learning rate has to be adjusted | Yes. And there are 16 times fewer steps in each epoch.
- The model must become 16 times smaller | Each card still has the complete model.
- Nothing, it works exactly as before | The steps are different, because each uses far more examples.
Q. When is data parallel training not enough?
+ When the model doesn't fit into the memory of one card | Yes. Every card needs a complete copy. The next two chapters are about this case.
- When you have more than eight cards | It works with many more.
- When the data is too large for one computer | Each card only reads its part, so this isn't a problem.
:::
