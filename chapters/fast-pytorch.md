---
needs: number-formats, gpu-libraries, pytorch
---
You rent a graphics card for three dollars an hour, start your training, and it is busy for only 30% of the time. This is not an extreme example. It is what usually happens when nobody has looked. In this chapter we go through the things that make a PyTorch program slow, in the order in which you should check them. Most of the repairs need only one or two lines.

## Measure in the right way

Before you change anything, you need a clock that you can trust. You know from [[cuda-sync]] that the processor only gives orders to the card and doesn't wait for the result. So before you look at the time, you have to call `torch.cuda.synchronize()`. The first runs are always slower, because memory is reserved and programs are loaded, so leave them out. And repeat the measurement a few times.

```py torch
import time
import torch

def clock(f, *inputs, times=10):
    f(*inputs)                                  # warm up
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(times):
        f(*inputs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()                # wait for the card
    return (time.perf_counter() - start) / times * 1000

x, W = torch.randn(2000, 64), torch.randn(64, 64)

def one_by_one(x):
    return torch.stack([torch.relu(W @ row) for row in x])

def all_together(x):
    return torch.relu(x @ W.T)

print(f"loop in Python  {clock(one_by_one, x):8.3f} ms")
print(f"one operation   {clock(all_together, x):8.3f} ms")
print("same result:", torch.allclose(one_by_one(x), all_together(x), atol=1e-5))
```

This also shows the first rule. Never go through the elements of a tensor with a loop in Python. Each small operation has a fixed cost for calling it, and on a graphics card this cost is even larger than here. Express the calculation with whole tensors, as you learned in [[numpy]].

## Is the card waiting for data?

In very many programs the card is fine, but it gets its data too slowly. Opening a photo, making it smaller and changing it at random takes the processor a few milliseconds, and a batch has 256 of them.

There is an easy test. Take one batch, keep it on the card, and train on it again and again. If this is much faster than your normal training, the loading of the data is the problem.

```py
loader = DataLoader(data, batch_size=256, shuffle=True,
                    num_workers=8, pin_memory=True,
                    persistent_workers=True, drop_last=True)
for x, y in loader:
    x = x.to("cuda", non_blocking=True)
    y = y.to("cuda", non_blocking=True)
```

With `num_workers=8`, eight processes prepare the batches at the same time. The pinned memory and `non_blocking` let the transport run while the card calculates. If this isn't enough, do the slow work once in advance. Make the photos smaller before the training, or turn the texts into tokens and store them in one large file, as we did in [[pretraining-data]].

## Don't ask too often

The processor hurries ahead and puts orders into a list, and the card works through them. This is very efficient, as long as nobody interrupts it. But a line such as `print(loss.item())` needs the real number. So the processor has to wait until the card has finished everything, and only then can it prepare new orders. Meanwhile the card has nothing to do.

::: fig sync
The processor gives the orders, and the card carries them out. The red gaps are lost time.
:::

The same happens with `.cpu()`, with `if loss > 5:`, and with `print(tensor)`. Collect the losses on the card and look at them every hundred steps.

```py
total += loss.detach()                 # stays on the card
if step % 100 == 0:
    print(total.item() / 100)          # one interruption in 100 steps
    total.zero_()
```

## Use the whole card

If the card has 24 GB and your program uses 5, you are wasting it. Make the batch larger until the memory is nearly full. The card then calculates more in each step without needing much more time, and remember to raise the learning rate a little, as in [[optimisers]].

If the opposite is true, and the batch that you would like doesn't fit, you can split it. You calculate the gradients for four small batches one after another, let them add up, and make only one step. This is called ==gradient accumulation==.

```py
for i, (x, y) in enumerate(loader):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = loss_fn(model(x), y) / 4
    loss.backward()                    # the gradients add up
    if (i + 1) % 4 == 0:
        opt.step()
        opt.zero_grad()
```

You also see the mixed precision from the last chapter here. If you aren't using it yet, begin with it, because it brings the most for the least work.

## Let a compiler do it

Normally PyTorch runs your model line by line. Each line starts one kernel, which reads its input from the slow memory and writes its result back. The function ==torch.compile== looks at the whole model first. It joins neighbouring operations into one kernel, which is the fusion from [[gpu-libraries]], and leaves out everything that isn't needed.

```py torch
def chain(a, b):
    x = a * 2 + b
    x = x * x - a
    x = x * 0.5 + b * 3
    x = x - a * b
    return (x * x + 1).sqrt()

fast = torch.compile(chain)
a, b = torch.randn(4_000_000), torch.rand(4_000_000)
print(f"line by line  {clock(chain, a, b):.1f} ms")
print(f"compiled      {clock(fast, a, b):.1f} ms")
```

These numbers are from an ordinary processor with two cores. Line by line, eleven operations each go through the whole memory. After the compilation there is only one pass, in which everything is done together. On a graphics card it works in the same way. If the operations themselves are expensive, such as a sine or a sigmoid, the gain is much smaller, because then the memory isn't the limit. For a complete model you write `model = torch.compile(model)`, and nothing else has to be changed.

The first call takes long, sometimes a minute, because the compiler has to do its work. If the shape of the input changes, it has to work again. So try to use a few fixed lengths for your texts and not a different one for each batch. And if there is something in the model that the compiler doesn't understand, such as a `print` or an `if` that depends on a value, the model is cut into pieces at this place. This is called a graph break. With `torch.compile(model, fullgraph=True)` you get an error message in this case, which shows you the place.

## Attention without the big table

In [[attention]] we calculated a table with the scores of every token with every other token, then the softmax, and then the product with the values. For a long text this table is enormous.

::: fig flash
The table of the attention for one layer with 32 heads and 2 bytes for each number. The small square, which is drawn much too large here, is what has to be in memory at any moment when the work is done in tiles.
:::

In 2022, Tri Dao and his colleagues noticed that nobody needs the table itself. We only want the final result. So they cut the work into tiles, as in [[cuda-memory]]. For a small tile of queries and keys, the scores are calculated in the fast memory, used at once, and forgotten. Only the running result for each query is kept. The method is called ==FlashAttention==. It calculates exactly the same result, not an approximation, and it needs far less memory and time.

In PyTorch you get it by using `F.scaled_dot_product_attention`, as we have always done in this book. It chooses the fastest version that your card supports.

## A few small switches

- `torch.optim.AdamW(..., fused=True)` does the step for all the weights in a few large kernels and not in thousands of small ones.
- `torch.set_float32_matmul_precision("high")` lets the card use its tensor cores for numbers with 32 bits, with a little less accuracy.
- For convolutional networks, `model.to(memory_format=torch.channels_last)` stores the pictures in an order that suits the card better.
- Create new tensors directly on the card with `torch.zeros(n, device="cuda")`, and don't create them on the processor and send them over.

If you have done all of this and it is still too slow, you need to look more closely, and this is the subject of the next chapter.

::: try
Find five things that make this training slow.

```py
for epoch in range(10):
    for x, y in DataLoader(data, batch_size=8):
        x, y = x.cuda(), y.cuda()
        noise = torch.randn(x.shape).cuda()
        loss = loss_fn(model(x + noise), y)
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(loss.item())
        print(step, loss.item())
        torch.cuda.empty_cache()
```
---
The DataLoader has no workers, so the card waits for every batch. The batch with 8 examples is probably much too small for the card. The noise is made on the processor and then sent over, although `torch.randn(x.shape, device="cuda")` would do it on the card. The two calls of `.item()` stop everything in each step. And `empty_cache()` gives the reserved memory back to the system, only to ask for it again in the next step, which is slow and useless.

There are also no mixed precision and no compilation. With all of these repairs, such a program can easily become ten times faster.
:::

::: quiz
Q. You train on one single batch that stays on the card, and it is five times faster than your normal training. What does this tell you?
+ The loading of the data is too slow | Yes. The card itself could do much more.
- The model is too large | Then the test with one batch would be just as slow.
- The learning rate is too small | It has no influence on the speed of a step.
Q. Why is `print(loss.item())` in every step a bad idea?
+ The processor has to wait for the card each time, and the card then runs out of work | Yes. Do it only every hundred steps.
- Printing needs a lot of memory | It needs almost none.
- It changes the value of the loss | The value stays the same.
Q. What does FlashAttention give up to be faster?
+ Nothing, because the result is the same | Yes. It only does the calculation in a cleverer order.
- It looks only at the nearest tokens | This is sliding window attention, which is a different method.
- It rounds the scores | They are calculated as before.
Q. The first step after `torch.compile` takes a minute. What do you do?
+ Nothing, this is the time for the compilation | Yes. The following steps are faster, and for a long training it is quickly made up.
- Switch it off again, because it makes everything slower | You have to look at the later steps.
- Make the batch smaller | This has nothing to do with it.
:::
