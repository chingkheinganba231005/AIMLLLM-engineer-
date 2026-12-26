---
needs: number-formats, serving-llms
---
You have learned that the speed of a language model depends mostly on how many bytes have to be fetched for each token. So the easiest way to make it faster is to make the weights smaller. A model that was trained with 16 bits for each number is stored with 8 or even with 4 bits. It then needs a quarter of the memory, it is up to four times faster, and it answers almost as well as before. This is called ==quantisation==.

It is a little like a photo that you store with fewer colours. With 16 million colours it is perfect, with 256 you hardly notice a difference if they are chosen well, and with 4 it looks strange. In this chapter you will see how to choose the colours well.

## Rounding on a ladder

With 4 bits you can write only 16 different values. But the weights of a layer are decimal numbers such as 0.0137 or −0.42. So we take a ladder with 16 steps and round each weight to the nearest step. We store the number of the step, and also how far the steps are apart. This distance is called the ==scale==.

$$q = \text{round}\!\left(\frac{w}{s}\right) \qquad \hat{w} = s \cdot q$$

Here $q$ is a whole number, for example from −7 to 7, and $\hat{w}$ is the value that we get back when we need it. The usual choice for the scale is the largest weight of the group, divided by 7.

::: fig ladder
Real weights from our little GPT, and the ladder to which they are rounded. Change the number of bits, and add one very large weight.
:::

You see the main problem when you add a single large weight. The ladder has to become so long that its steps are far apart, and all the normal weights are rounded to only a few values. A few outliers ruin the accuracy of everybody else.

The remedy is to use many ladders. We don't take one scale for the whole matrix, but one for each row, or one for each group of 32 or 128 weights. A large weight then only spoils its own small group. The scales need a little space too, but with one scale of 16 bits for 32 weights this is only half a bit per weight.

## Trying it on a real model

Let us do this with our little GPT and look at the loss on the test text.

```py torch
import copy
import sys
import torch
import torch.nn.functional as F
from urllib.request import urlopen, urlretrieve

base = ("https://raw.githubusercontent.com/chingkheinganba231005/"
        "AIMLLLM-engineer-/main/models/")
for name in ("little_gpt.py", "little-gpt.pt"):
    urlretrieve(base + name, name)
sys.path.insert(0, ".")
from little_gpt import load, encode

url = ("https://raw.githubusercontent.com/karpathy/char-rnn/master/"
       "data/tinyshakespeare/input.txt")
text = encode(urlopen(url).read().decode()[-100_000:])
torch.manual_seed(0)
at = torch.randint(0, len(text) - 129, (200,))
rows = torch.stack([text[i:i + 129] for i in at])

@torch.no_grad()
def loss(model):
    return F.cross_entropy(model(rows[:, :-1]).flatten(0, 1),
                           rows[:, 1:].flatten()).item()

def squeeze(w, bits, group):
    top = 2 ** (bits - 1) - 1                     # 7 for 4 bits
    g = w.reshape(-1, group)
    scale = g.abs().amax(dim=1, keepdim=True) / top
    q = (g / scale.clamp(min=1e-9)).round().clamp(-top, top)
    return (q * scale).reshape(w.shape)

model = load("little-gpt.pt")
print(f"original: {loss(model):.3f}")
print("bits   one ladder   one per row   one per 32 weights")
for bits in (8, 6, 4, 3, 2):
    line = []
    for size in ("all", "row", 32):
        small = copy.deepcopy(model)
        for w in small.parameters():
            if w.dim() == 2:
                g = w.numel() if size == "all" else (
                    w.shape[1] if size == "row" else size)
                w.data = squeeze(w.data, bits, g)
        line.append(loss(small))
    print(f"{bits:4}   {line[0]:10.3f}   {line[1]:11.3f}   {line[2]:18.3f}")
```

With 8 bits, the loss is the same to the third digit, even with a single ladder for each matrix. With 4 bits one ladder is no longer good enough, but with small groups the loss rises only a little. At 3 bits the groups make a very large difference. And with 2 bits only the values −1, 0 and 1 are left, and our model breaks down in all three cases.

The model that runs in your browser in the chapter [[generating-text]] is stored in just this way, with 8 bits and one scale for each row. That is why you had to load only 1.9 MB.

## Being clever about the errors

If you go down to 4 bits for a large model, simple rounding costs some quality. There are several methods that do better, and you will see their names on every page with models.

==GPTQ== rounds the weights of a layer one after another. After each one, it calculates which error this causes for some real example inputs, and it changes the weights that haven't been rounded yet a little, so that they make up for it. It is as if you share a bill among friends, and the last one pays what is still missing.

==AWQ== starts from the observation that not all the weights are equally important. A few inputs of each layer are very large most of the time, and errors in the weights behind them hurt the most. So these weights are made larger before the rounding, and the input is made smaller by the same factor. Then they lose less.

Both of them need a few hundred texts that look like the real use, which is called calibration. No training is necessary, and the work is done in minutes or hours.

If this isn't enough, you can train the model a little while it already feels the rounding. This is called quantisation-aware training. It gives the best results and is the most expensive.

## Not only the weights

There are three things that you can store with fewer bits.

The weights are the easiest, because they never change. For the calculation, they are often turned back into 16 bits just before they are used. This already brings most of the speed when one answer is written at a time, because the memory is the limit there.

The activations are harder, since they are different for every input and have more outliers. If they have 8 bits too, the card can also calculate in 8 bits, and this helps when many users are served together and the calculating units are the limit. For this, FP8 has become popular. It handles outliers better than whole numbers, because its steps are close together near zero and far apart for large values.

And the KV cache can be stored with 8 bits or fewer. Then twice as many conversations fit into the memory.

## Formats that you will meet

| Name | What it is | Where it is used |
|---|---|---|
| GGUF | a file format with many kinds of quantisation, such as `Q4_K_M` | llama.cpp and programs for laptops |
| GPTQ, AWQ | 4 bits for each weight, made with the methods from above | servers such as vLLM |
| FP8 | 8 bits for weights and activations | servers with newer cards |
| NF4 | 4 bits with steps that fit a normal distribution | QLoRA, see [[fine-tuning]] |

If you want to try a model on your own computer, the program llama.cpp is the easiest way. It loads a small file and gives you a chat in the terminal, also without a graphics card.

```sh
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF
```

In a name such as `Q4_K_M`, the 4 stands for the bits, the K for a clever grouping of the scales, and the M for "medium", which means that the most sensitive layers get a few more bits.

## Which one to choose

For a server, FP8 is a safe choice, and you will hardly be able to measure a difference. With 4 bits you should test it. The loss goes up only a little, but the damage isn't spread evenly. Long calculations, rare languages and program code suffer first, and a public test may not show it. So use your own collection from [[evals]].

There is also a question of what to compare with. With 5 GB you can have a model with 8 billion weights and 4 bits, or one with 2.5 billion weights and 16 bits. The larger one with the rough weights is nearly always better. Only below 3 bits does this change.

::: try
In a group of 32 weights with 4 bits, one weight is 1.0, and all the others are between −0.05 and 0.05. What happens to the small ones? What happens if the group has two scales, one for each half?
---
The scale is $1.0 / 7 = 0.143$. A weight of 0.05 divided by this is 0.35, which is rounded to 0. So all 31 small weights become zero, and only the large one survives.

With two scales, the half without the outlier has a scale of $0.05 / 7 = 0.007$, and its 16 weights are stored quite well. The 15 in the other half are still lost. This is the reason why smaller groups are better, and also why methods such as AWQ treat the large values in a special way.
:::

::: quiz
Q. What is stored for a group of weights after the quantisation?
+ A small whole number for each weight, and one common scale | Yes. Multiplied with each other, they give nearly the old values.
- Only the largest weight | It is used for the scale, but all the weights are stored.
- The difference between the old and the new weights | This would need as much space as before.
Q. Why does one very large weight cause trouble?
+ The steps of the ladder get so far apart that the small weights are lost | Yes. That is why each small group gets its own scale.
- It can't be stored with 4 bits | It can. It becomes the end of the ladder.
- It makes the model slower | The speed doesn't depend on the values.
Q. Why does a model with 4 bits write faster for a single user?
+ Four times fewer bytes have to be fetched for each token | Yes. The memory is the limit in this case.
- It has fewer weights | The number of weights is the same.
- The answers are shorter | The length of the answers has nothing to do with it.
Q. What do GPTQ and AWQ need besides the model?
+ A few hundred typical texts | Yes. With these they see which errors would hurt.
- The complete training data | A small sample is enough.
- Marks from people | Nobody has to judge anything.
:::
