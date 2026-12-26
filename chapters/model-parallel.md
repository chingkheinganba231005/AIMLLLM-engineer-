---
needs: sharded-training, transformer
---
With FSDP, every card still calculates every layer. It only stores a part of the weights and borrows the rest for a moment. In this chapter the cards divide the work itself. One card does one part of a layer, or only some of the layers, or only some of the words of a text. For the largest models, all of these methods are used at the same time.

## Cutting a layer into pieces

A layer is mostly a matrix multiplication, and a matrix multiplication can be cut. Suppose that we calculate $Y = XW$. If we cut $W$ into two halves by its columns, each half gives us one half of the columns of $Y$. So two cards can work next to each other without talking, and in the end we put the two halves side by side.

We can also cut $W$ by its rows. Then the input has to be cut as well, and each card gets a result with the full size. But it is only a part of the sum, so the two results have to be added.

::: fig split
Two ways to divide the matrix of one layer among two cards.
:::

```py run
import numpy as np
rng = np.random.default_rng(0)
X, W = rng.normal(size=(4, 6)), rng.normal(size=(6, 8))

left, right = X @ W[:, :4], X @ W[:, 4:]                 # by columns
print(np.allclose(X @ W, np.concatenate([left, right], axis=1)))

top, bottom = X[:, :3] @ W[:3], X[:, 3:] @ W[3:]         # by rows
print(np.allclose(X @ W, top + bottom))
```

This is called ==tensor parallelism==. In a transformer the two ways fit together perfectly. The MLP has two layers. The first one is cut by columns and the second one by rows. Then the result of the first layer is already divided in just the way that the second one needs, and nothing has to be sent in between. Only at the end of the block do the cards add up their parts with an all-reduce. For the attention, each card simply takes some of the heads.

So there are two all-reduces in each block, one after the attention and one after the MLP. For a model with 80 blocks, this makes 160 in the forward pass alone. The cards talk all the time, so this method is used only inside one computer, where they are connected by NVLink.

## An assembly line

The second way is to give each card some of the layers. The first card does layers 1 to 20, the second one 21 to 40, and so on. Only the activations at the borders have to be sent, and that isn't much. This is called ==pipeline parallelism==.

But there is a catch. While the first card works on the batch, the other three have nothing to do. When the fourth one works, the first three are waiting. With four cards, each of them would be busy for only a quarter of the time.

A car factory solves the same problem with an assembly line. As soon as the first car has moved on to the second station, the next one comes to the first station. So we cut the batch into small pieces, which are called micro-batches, and send them through one after another.

::: fig pipe
Four cards with different layers. The numbers are micro-batches, and the empty places are lost time.
:::

At the beginning and at the end, some cards are still empty. With $p$ cards and $m$ micro-batches, the share of the lost time is

$$\frac{p - 1}{m + p - 1}$$

The more micro-batches there are, the smaller the loss. But they can't become too small, because then each card has too little to do at a time. Pipeline parallelism sends little, so it works well between different computers.

## Dividing the text

What if the text itself is too long? With a million tokens, the activations of a single example don't fit onto one card. Then the text is divided, and each card takes care of some of the tokens. For the MLP this is easy, since it looks at each token alone. For the attention, every token must see all the earlier ones, which may lie on other cards.

In the method called ring attention, the cards sit in a circle, as in [[gpus-talking]]. Each card keeps its own queries and passes its keys and values on to the next one. After one round, every query has met every key. Together with the tiles of FlashAttention from [[fast-pytorch]], this makes texts of almost any length possible, if you have enough cards. This is called ==sequence parallelism== or context parallelism.

## Dividing the experts

A mixture of experts from [[modern-llms]] has its own natural way. Each card gets some of the experts. The router decides for each token where it has to go, and then all the tokens travel to the cards with their experts and back again. For this the cards need an all-to-all, which is the most demanding of all the patterns. A good part of the art of training such models is to keep the number of tokens for each expert equal, because the card with the most tokens decides how long everybody has to wait.

## All of them together

Large training runs combine the methods. You can think of the cards as a box with several directions. Suppose we have 1,024 cards.

| Method | Cards | Where |
|---|---|---|
| tensor parallel | 8 | inside one computer |
| pipeline parallel | 4 | between neighbouring computers |
| data parallel | 32 | in the whole hall |

Eight cards share each layer, four such groups form the line of layers, and there are 32 copies of the whole. $8 \cdot 4 \cdot 32 = 1024$.

The order follows from the map of the connections. What talks the most stays closest together. In PyTorch you describe such a box with a `DeviceMesh`.

```py
from torch.distributed.device_mesh import init_device_mesh

mesh = init_device_mesh("cuda", (32, 4, 8),
                        mesh_dim_names=("data", "pipeline", "tensor"))
tensor_group = mesh["tensor"].get_group()
```

You will rarely program these methods yourself. The libraries Megatron-LM and Megatron Core from NVIDIA, TorchTitan from the makers of PyTorch, and DeepSpeed contain them all. But you have to choose the numbers, and for this you need to understand what each method costs.

## How to choose

Begin with the simplest thing that fits. If the model and its training fit onto one card, use data parallel training. If not, use FSDP inside one computer. For models with up to a few tens of billions of weights, this is usually enough. If you have many computers with a slower network between them, add tensor parallelism inside each computer, and a pipeline if necessary. And if the texts are very long, divide them as well.

When you compare two settings, don't look at the theory. Measure how many tokens per second each of them processes in a short run, and take the faster one.

::: try
You have a pipeline with 8 cards. How many micro-batches do you need so that at most 10% of the time is lost? What happens to the memory if you use twice as many micro-batches with the same size?
---
We need $7 / (m + 7) \le 0.1$, so $m \ge 63$.

That is a lot. With twice as many micro-batches, the total batch is twice as large. The activations of all the micro-batches that are on their way have to be kept until their backward pass comes, so the first card needs more memory. This is why newer methods mix the forward and backward passes in a clever order, so that the activations are used up early. Another good remedy is a shorter pipeline, with fewer cards in the line and more copies of it.
:::

::: quiz
Q. You cut the matrix $W$ by its columns. How do you get the complete result?
+ You put the parts side by side | Yes. Each card has calculated some of the columns.
- You add the parts | This is right if the matrix was cut by its rows.
- You multiply the parts | This would give something meaningless.
Q. Why is tensor parallelism used only inside one computer?
+ The cards have to talk twice in every block, and only NVLink is fast enough for this | Yes. Over the network they would wait most of the time.
- The computers don't have the same clock | This isn't necessary, because they wait for each other anyway.
- The matrices are too small to be cut | They are huge, and that is the reason for cutting them.
Q. What are micro-batches good for in a pipeline?
+ While one card works on the second piece, the next one can already work on the first | Yes. So most of the cards are busy most of the time.
- They make the gradients more exact | The result is the same as with the whole batch.
- They need no backward pass | Every micro-batch goes through the line twice, once forward and once backward.
Q. You have 256 cards, with 8 for tensor parallelism and 4 for the pipeline. How many copies of the model are there for data parallel training?
+ 8 | Yes. $256 / (8 \cdot 4)$.
- 32 | This is the number of cards for one copy.
- 256 | Then every card would need the complete model.
:::
