---
needs: how-gpus-work, optimisers
---
A computer can't store most decimal numbers exactly. It has 32 places, or 16, or 8, and each place can only be 0 or 1. So it stores the nearest number that it can write in this way. For a long time nobody in machine learning thought much about this, and everybody used 32 bits. Then it turned out that neural networks don't mind a little roughness, and that numbers with fewer bits make everything faster and smaller. A large part of the speed that graphics cards have gained in the last ten years comes from this.

But it can also go wrong. If you have ever seen a loss of `nan` after an hour of training, a number with too few bits was perhaps the reason. In this chapter we open such a number and look inside.

## Like the notation in physics

You know the way in which scientists write very large and very small numbers. The mass of the earth is $5.97 \cdot 10^{24}$ kilograms. There is a sign, a few digits, and a power of ten that says where the point belongs. A ==floating point number== works in the same way, only with powers of two. It has three parts.

- One bit for the sign.
- Some bits for the ==exponent==, which says how large or small the number is.
- The rest for the digits, which are called the fraction or mantissa.

Together they give

$$\text{value} = \pm\, 1.\text{fraction} \times 2^{\text{exponent}}$$

::: fig bits
Type a number and choose a format. You see the bits and the value that is really stored.
:::

More bits for the exponent mean a larger range. More bits for the fraction mean more digits. With a fixed number of bits, you have to decide what is more important to you, and this is the whole difference between the formats.

## The usual formats

| Name | Exponent | Fraction | Largest value | Digits |
|---|---|---|---|---|
| FP32 | 8 bits | 23 bits | $3.4 \cdot 10^{38}$ | about 7 |
| FP16 | 5 bits | 10 bits | 65,504 | about 3 |
| BF16 | 8 bits | 7 bits | $3.4 \cdot 10^{38}$ | 2 to 3 |
| FP8, called E4M3 | 4 bits | 3 bits | 448 | 1 to 2 |

==FP32== is the careful one. ==FP16== has half the size, but a small range. ==BF16== was invented at Google for neural networks. It has the same exponent as FP32, so it can hold equally large and small numbers, but with fewer digits. For training, this is the better choice, because a network can live with rough numbers and not with numbers that overflow. The newest cards also calculate with ==FP8== and even with 4 bits.

Let us see what this means in practice.

```py run
import numpy as np
f16, f32 = np.float16, np.float32

print(f"0.1 is really {f32(0.1):.20f}")
print(f"with 16 bits  {f16(0.1):.20f}")
print("2048 + 1 =", float(f16(2048) + f16(1)))
with np.errstate(over="ignore"):
    print("60000 + 10000 =", float(f16(60000) + f16(10000)))
print("0.00000001 becomes", f16(1e-8))

s16, s32 = f16(0), f32(0)
for _ in range(10_000):
    s16, s32 = s16 + f16(0.001), s32 + f32(0.001)
print("adding 0.001 ten thousand times:", s32, "and", s16)
```

Go through these lines slowly, because every one of them is a mistake that has cost somebody a week.

The number 0.1 can't be stored exactly in any of the formats, just as 1/3 can't be written with a few decimal digits. Above 2,048, FP16 can only store every second whole number, so adding 1 changes nothing. Above 65,504 comes infinity. Very small numbers become zero. And in the last line the sum got stuck. When it had grown large enough, 0.001 was smaller than half the distance to the next possible number, and from then on every addition was rounded away.

## Mixing the formats

This last effect is important for training. A weight may have the value 0.5, and one step of the optimiser changes it by 0.0001. In BF16 the next number after 0.5 is 0.5039. The change is much too small and is lost every time. So the network doesn't learn, although all the gradients are right.

```py torch
import torch

w16 = torch.tensor(0.5, dtype=torch.bfloat16)
w32 = torch.tensor(0.5, dtype=torch.float32)
for _ in range(1000):
    w16 -= 0.0001
    w32 -= 0.0001
print("BF16:", w16.item(), "  FP32:", round(w32.item(), 4))
```

The solution is called ==mixed precision==. The weights are kept in FP32. For the forward and the backward pass they are turned into BF16, where the large matrix multiplications are done quickly. The optimiser then adds the small changes to the exact version. Some operations that are sensitive, such as the softmax and the loss, are also done in FP32.

In PyTorch you need one additional line.

```py torch
from torch import nn

model = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 10))
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
x, y = torch.randn(32, 64), torch.randint(0, 10, (32,))

with torch.autocast("cpu", dtype=torch.bfloat16):   # or "cuda"
    scores = model(x)
    loss = nn.functional.cross_entropy(scores, y)
loss.backward()
opt.step()
print("scores", scores.dtype, "  loss", loss.dtype,
      "  weights", model[0].weight.dtype)
```

Inside the block, PyTorch decides for each operation which format is good enough. The backward pass stays outside of the block, as you can see. It uses the same formats automatically.

What do you gain? The calculations run about twice as fast on the tensor cores, and the activations need half the memory. In most training runs, this one line helps more than a day of careful tuning.

## Loss scaling

If your card is older and knows only FP16, there is another problem. Many gradients are smaller than 0.00000006, and in FP16 they become zero. So before the backward pass the loss is multiplied by a large number, for example 65,536. All the gradients are then larger by the same factor and survive. Before the step of the optimiser, they are divided by it again. If the factor was too large and something becomes infinite, the step is left out and the factor is halved. In PyTorch, `torch.amp.GradScaler` does all of this. With BF16 you don't need it, and this is another reason why people like it.

## Even smaller

Since the H100, the cards can multiply matrices in FP8. There are only 256 different values, so each block of numbers needs a scale, by which it is multiplied to fit into the range. DeepSeek trained its model V3 mostly in FP8, and showed that it works for very large models as well.

For using a finished model, people go down to 4 bits. How this is done without ruining the model is a subject of its own, and you find it in [[quantisation]].

There is a nice observation behind all this. The energy and the space that a multiplier needs on the chip grow with the square of the number of digits. With half the bits you can put about four times as many multipliers on the same chip. This is why the makers of the cards push so hard for smaller numbers.

## When you see nan

A few pieces of advice for the day when it happens. Check whether the trouble disappears if you switch off the autocast. If it does, one of your operations goes out of the range. Look for exponentials, for divisions by something that can be close to zero, and for sums over very many elements. Do these parts in FP32 by writing `x.float()`. A small number that protects a division, such as `1e-8`, is zero in FP16, so use `1e-6` or something larger there.

Don't compare such numbers with `==`. Two ways to calculate the same thing will differ in the last digits, especially on a graphics card, where the order of the additions changes. Use `torch.allclose`, which allows a small difference.

::: try
Why is $0.1 + 0.2$ not equal to $0.3$ in Python? And in which order should you add up a list with one large number and many tiny ones?
---
```py run
print(0.1 + 0.2 == 0.3, 0.1 + 0.2)

numbers = [np.float32(1e8)] + [np.float32(1.0)] * 1000
total = np.float32(0)
for v in numbers:
    total += v
other = np.float32(0)
for v in reversed(numbers):
    other += v
print(total, other)
```

All three numbers are rounded when they are stored, and the errors don't cancel out exactly.

For the list, begin with the tiny ones. If the large number comes first, each 1 is lost, because the next number after 100,000,000 in FP32 is 100,000,008. If the tiny ones come first, they grow together to 1,000, and this is large enough to be noticed. The function `sum` in NumPy adds in pairs, as in the reduction of [[cuda-sync]], and this makes the error small without any thinking.
:::

::: quiz
Q. FP16 and BF16 both have 16 bits. What is the difference?
+ BF16 has a larger range and fewer digits | Yes. It takes 8 bits for the exponent, just like FP32.
- BF16 is more exact | It is less exact, but it doesn't overflow so easily.
- BF16 stores only whole numbers | Both of them store numbers with a fraction.
Q. Why are the weights kept in FP32 when you train with mixed precision?
+ The small changes of the optimiser would be rounded away in 16 bits | Yes. The network would stop learning.
- The card can't store weights with 16 bits | It can, and for using a finished model this is normal.
- To save memory | It needs more memory and not less.
Q. What is the largest number in FP16?
+ 65,504 | Yes. Anything clearly larger becomes infinity.
- 32,767 | This is the largest value of a whole number with 16 bits and a sign.
- There is no limit | Every format has one.
Q. What does loss scaling do?
+ It keeps tiny gradients from becoming zero in FP16 | Yes. They are multiplied by a large number and divided again later.
- It makes the loss smaller, so that the model learns faster | The result for the weights is the same as without it.
- It chooses the learning rate | The learning rate isn't touched.
:::
