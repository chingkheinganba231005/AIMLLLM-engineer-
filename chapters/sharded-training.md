---
needs: data-parallel, scaling-laws
---
In the last chapter every card had a complete copy of the model. For a model with 8 billion weights this no longer works. You know from [[scaling-laws]] that the training needs about 16 bytes for each weight, which makes 128 GB, and an H100 has 80. What can we do, although we have eight of these cards standing next to each other?

If you look closely, data parallel training is quite wasteful. All eight cards store the same weights, the same gradients and the same averages of Adam. The same 128 GB exist eight times. The idea of this chapter is simple. Each card stores only its own part of everything, and gets the rest from the others at the moment when it is needed.

## Where the memory goes

For each weight, four numbers have to be stored during the training, namely the weight itself, its gradient, and the two running averages of Adam. With 32 bits each, this makes 16 bytes. On top of this come the activations, which the backward pass needs.

In 2019, researchers at Microsoft described a method in three stages, called ==ZeRO==. Each stage divides one more thing among the cards.

::: fig zero
The memory that each card needs for the weights, the gradients and the averages of Adam. The dashed line is the memory of an H100.
:::

In the first stage, the averages of Adam are divided. This is easy, because they are only needed in the optimiser. Each card updates only its own share of the weights and then sends the new values to the others. In the second stage, the gradients are divided as well. Each card only needs the sum for its own share, which is a reduce-scatter and not a complete all-reduce. Both stages cost hardly any additional sending.

In the third stage, the weights are divided too. Now no card has the complete model any more. Before a layer is calculated, all the cards collect its weights with an all-gather. After the layer, they throw away everything that doesn't belong to them, and collect the next one. So at any moment, only one or two layers exist completely.

## With PyTorch

The third stage is built into PyTorch and is called ==FSDP==, for fully sharded data parallel. To shard means to break into pieces. You tell it which parts of the model should be collected and thrown away together, and these are usually the blocks of the transformer.

```py made ranks:4 name:shards.py
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

dist.init_process_group("gloo")
rank, world = dist.get_rank(), dist.get_world_size()
mesh = init_device_mesh("cpu", (world,))             # or "cuda"

torch.manual_seed(0)
model = nn.Sequential(*[
    nn.Sequential(nn.Linear(128, 512), nn.GELU(), nn.Linear(512, 128))
    for _ in range(4)])
total = sum(p.numel() for p in model.parameters())
for block in model:
    fully_shard(block, mesh=mesh)
fully_shard(model, mesh=mesh)

opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
torch.manual_seed(rank)                              # different data
x = torch.randn(64, 128)
for step in range(1, 101):
    loss = ((model(x) - x) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if rank == 0 and step in (1, 100):
        print(f"step {step:3}  loss {loss.item():.3f}", flush=True)

mine = sum(p.to_local().numel() for p in model.parameters())
for r in range(world):
    if r == rank:
        print(f"rank {rank} stores {mine:,} of {total:,} weights", flush=True)
    dist.barrier()
dist.destroy_process_group()
```

The training loop looks exactly as before. Each of the four processes stores a quarter of the weights, and the same is true for the gradients and the averages of Adam.

On real cards, there is one trick that makes this fast. While layer 5 is being calculated, the weights of layer 6 are already on their way. If the connection is fast enough, the card never has to wait. Inside one computer with NVLink, this works very well. Between computers it depends on the network, and then it can be better to split the model in another way, as you will see in the next chapter.

Another library for the same purpose is DeepSpeed, which comes from the people who invented ZeRO. You choose the stage in a small file with settings.

## Forgetting and calculating again

After dividing the weights, the activations are often the largest remaining part. In the forward pass, each layer has to keep its inputs, because the backward pass needs them, as you saw in [[backpropagation]]. For a deep model with long texts, this can be more than the weights.

There is a strange and very useful trick against this. We keep only the input of each block and forget everything that is calculated inside. When the backward pass arrives at the block, we simply calculate its forward pass once more. This is called ==activation checkpointing==.

::: fig redo
A network with 12 layers. The amber squares are activations that are in memory. Compare the two ways, and watch the backward pass.
:::

```py torch
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

blocks = nn.ModuleList([
    nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 1024), nn.GELU(),
                  nn.Linear(1024, 256)) for _ in range(12)])

def run(x, redo):
    for block in blocks:
        x = x + (checkpoint(block, x, use_reentrant=False) if redo
                 else block(x))
    return x.pow(2).mean()

def stored(redo):
    own = {id(p) for p in blocks.parameters()}
    seen = {}
    def keep(t):                          # called for everything that is kept
        if id(t) not in own and t.dim() > 1:
            seen[t.data_ptr()] = t.numel() * t.element_size()
        return t
    x = torch.randn(64, 256, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(keep, lambda t: t):
        loss = run(x, redo)
    return sum(seen.values()) / 1e6

print(f"keep everything      {stored(False):5.1f} MB")
print(f"calculate it again   {stored(True):5.1f} MB")
```

With the first way, the results inside of all the blocks are kept. With the second, only the inputs of the twelve blocks are left, and this is a small fraction.

The price is one additional forward pass. Since the backward pass takes about twice as long as the forward pass, the whole step gets longer by about a third. In return, you can use a batch or a text that is several times larger. Most training runs of large models do this at least for some of the layers.

## Other places to store things

If it still doesn't fit, you can move parts to the memory of the computer, which is much larger than that of the cards. This is called offloading. The averages of Adam are a good candidate, since they are needed only once per step. But you know from [[how-gpus-work]] how slow this way is, so it is a solution for people with few cards and much patience.

You can also choose an optimiser that stores less. There are versions of Adam that keep the averages with only 8 bits. And with LoRA from [[fine-tuning]], most of the weights are frozen, so that they need neither gradients nor averages. Then the whole question often disappears.

::: try
You want to train a model with 13 billion weights on cards with 80 GB. The activations of your batch need 25 GB on each card. How many cards do you need with ZeRO stage 3? How many would you need with stage 1?
---
All together, the weights, the gradients and the averages take $13 \cdot 16 = 208$ GB. With stage 3 they are divided evenly. On each card, $80 - 25 = 55$ GB are free, so you need $208 / 55 = 3.8$, which means at least 4 cards. In practice you would take 8, because you also need some space for the layer that is being collected and for the libraries.

With stage 1, each card still has all the weights and all the gradients, which are already 104 GB. This doesn't fit, no matter how many cards you have.
:::

::: quiz
Q. What does the first stage of ZeRO divide among the cards?
+ The running averages of the optimiser | Yes. They are half of the memory and are needed only once per step.
- The weights | They are divided only in the third stage.
- The training data | This was already divided in ordinary data parallel training.
Q. How does a card calculate a layer whose weights it doesn't have with FSDP?
+ All cards collect the weights just before the layer and throw them away afterwards | Yes. Usually the next layer is already on its way during this time.
- It skips the layer | All the layers are calculated on all the cards.
- It asks another card to calculate it | This would be a different method, which you find in the next chapter.
Q. What do you pay for activation checkpointing?
+ A part of the forward pass is calculated twice | Yes. So it exchanges time for memory.
- The gradients become less exact | They are the same as before.
- More memory for the weights | The weights aren't touched by it.
Q. What makes FSDP slow?
+ A slow connection between the cards, because the weights have to be collected in every step | Yes. Inside one computer it is fast, and over a weak network it isn't.
- A small number of layers | This has no direct influence.
- A large batch | A large batch even helps, since there is more calculating for the same amount of sending.
:::
