---
needs: build-a-gpt, information
---
A language model doesn't write. It only gives a probability for each token that could come next. Somebody has to pick one of them, add it to the text, and ask the model again. This picking happens outside the network, in a few lines of ordinary code. Still, it has a large influence on the result. The same model can sound like a boring official or like a drunken poet, and only two or three numbers make the difference.

In this chapter you will learn how these numbers work. After that we look at a trick that makes writing many times faster, and without which no chat program could exist.

## Always the best one?

The obvious method is to take the token with the highest probability every time. This is called ==greedy decoding==. Let us try it with the little GPT from the last chapter. You don't have to train it again, because the finished weights are stored together with this book.

```py torch
from urllib.request import urlretrieve
base = ("https://raw.githubusercontent.com/chingkheinganba231005/"
        "AIMLLLM-engineer-/main/models/")
for name in ("little_gpt.py", "little-gpt.pt"):
    urlretrieve(base + name, name)

import sys; sys.path.insert(0, ".")
import torch
import torch.nn.functional as F
from little_gpt import load, encode, decode

model = load("little-gpt.pt")

@torch.no_grad()
def write(start, n, pick):
    ids = encode(start)[None]
    for _ in range(n):
        scores = model(ids[:, -model.longest:])[0, -1]
        ids = torch.cat([ids, pick(scores).view(1, 1)], dim=1)
    return decode(ids[0])

print(write("KING RICHARD:\n", 260, lambda s: s.argmax()))
```

The text is correct in a dull way, and soon it goes round in circles. This isn't only a weakness of our small model. Large models do the same when you always take the best token. The most likely sentence is a boring one, and once a phrase has been repeated, a further repetition becomes even more likely.

People don't talk like that. If you always say what everybody expects, you say nothing. So we let chance decide, but we load the dice.

## Temperature

Before the softmax we divide all the scores by a number $T$, which is called the ==temperature==.

$$p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$

With $T = 1$ we get the probabilities of the model. With a smaller $T$ the differences between the scores grow, and the best tokens become even more likely. When $T$ goes to zero, we are back at the greedy method. With a larger $T$ the differences shrink, and unusual tokens get a better chance. The name comes from physics, where hot things move around wildly and cold things are orderly.

::: fig knobs
How the three settings change the choice of the next word. The probabilities are made up. Grey words can't be chosen any more.
:::

## Cutting off the tail

There is a problem with drawing at random. A large model has perhaps 100,000 tokens. Nearly all of them make no sense at a given place, and each has a tiny probability. But there are so many of them that together they may have 5%. Then every twentieth token is nonsense, and one piece of nonsense can derail the whole answer, because the model tries to make sense of it.

So we cut off the tail. With ==top-k== we keep only the $k$ most likely tokens, for example 50. With ==top-p==, which is also called nucleus sampling, we go down the list and keep tokens until their probabilities add up to $p$, for example 0.9. The second way is more flexible. After "The capital of France is", one token is enough to reach 90%, and after "My favourite food is", a hundred tokens may be allowed.

```py torch
def sampler(T=1.0, k=None, p=1.0, seed=0):
    dice = torch.Generator().manual_seed(seed)
    def pick(scores):
        scores, order = (scores / T).sort(descending=True)
        prob = F.softmax(scores, dim=-1)
        keep = prob.cumsum(-1) - prob < p      # what came before is below p
        if k:
            keep[k:] = False
        prob = prob * keep
        return order[torch.multinomial(prob / prob.sum(), 1, generator=dice)]
    return pick

for T, p in [(0.3, 1.0), (0.8, 0.95), (1.5, 1.0)]:
    print(f"--- temperature {T}, top-p {p}")
    print(write("ROMEO:\n", 170, sampler(T=T, p=p)))
```

Compare the three texts. The first one is careful and repeats itself. The last one contains many words that don't exist.

Now you can play with the model yourself. It is the same little GPT, and it runs inside your browser, on your own phone or computer.

::: fig live
The little GPT from the last chapter. The bars show what it thinks about the next letter.
:::

## Which settings should I use?

If there is one correct answer, as for a calculation, a piece of code or data that must be copied exactly, use a low temperature between 0 and 0.3. For a conversation, something around 0.7 is common. For stories and ideas you can go up to 1. Change either the temperature or top-p, but not both at once, or you won't know which one did what. Some models for difficult questions are trained with fixed settings, and then the makers tell you not to touch them.

Even with a temperature of 0, a service on the internet may give you a slightly different answer the next time. Your question is processed together with those of other people, and the rounding errors depend on how the numbers are added up. If two tokens are almost equally likely, this can tip the scale.

## Several beginnings at once

There is another way to search for a good sentence. Suppose that the first word is "It" with a probability of 0.5 or "The" with 0.4. After "It", the best next word has only 0.3. After "The", the best next word has 0.9. The greedy method takes "It" and ends with $0.5 \cdot 0.3 = 0.15$. The other way would have given $0.4 \cdot 0.9 = 0.36$.

In ==beam search==, we follow several beginnings at the same time, for example four. In each step we extend all of them by all possible tokens, and keep the best four of the results. To find the best four among many thousands, a program uses the heap from [[trees-and-graphs]]. Beam search is good for translation and speech recognition, where the meaning is fixed and we are looking for the best way to say it. For a conversation it isn't used, because the most likely answer is again a dull one.

## The same work again and again

Look at the function `write` once more. For each new letter, the whole text goes through the whole network. After 100 letters, the network has calculated the queries, keys and values of the first letter a hundred times, and every time the result was the same. The mask is the reason. Since no token can see what comes after it, the early tokens don't notice that the text has grown.

So we can keep these results. For a new token we need only its own query, and the keys and values of all the tokens before it. We store the keys and values of every layer, and this store is called the ==KV cache==.

::: fig cache
Each square is the work for one token. Without the cache, everything is calculated again for each new token.
:::

The change in the code is small. In each layer we attach the new key and the new value to the old ones, and calculate the attention only for the last row.

```py torch
@torch.no_grad()
def step(ids, place, cache):
    x = model.tokens(ids) + model.places(torch.arange(place, place + len(ids)))
    for i, block in enumerate(model.blocks):
        at, C = block.attention, x.shape[-1]
        q, k, v = (t.view(len(ids), at.heads, -1).transpose(0, 1)
                   for t in at.qkv(block.norm1(x)).chunk(3, dim=-1))
        if cache[i] is not None:                  # attach to what we have
            k = torch.cat([cache[i][0], k], dim=1)
            v = torch.cat([cache[i][1], v], dim=1)
        cache[i] = (k, v)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=len(ids) > 1)
        x = x + at.out(y.transpose(0, 1).reshape(len(ids), C))
        x = x + block.mlp(block.norm2(x))
    return model.scores(model.norm(x[-1]))

def write_fast(start, n, pick):
    ids, cache = encode(start).tolist(), [None] * len(model.blocks)
    scores = step(torch.tensor(ids), 0, cache)    # read the whole beginning
    for _ in range(n):
        ids.append(pick(scores).item())
        scores = step(torch.tensor(ids[-1:]), len(ids) - 1, cache)
    return decode(ids)

import time
for name, f in [("without cache", write), ("with cache", write_fast)]:
    t = time.perf_counter()
    text = f("JULIET:\n", 110, lambda s: s.argmax())
    print(f"{name:14} {time.perf_counter() - t:.2f} seconds")
print(write("JULIET:\n", 110, lambda s: s.argmax()) == text)
```

Both ways give exactly the same text. For our tiny model and a short text the cache already helps, and for a large model with a text of many thousand tokens the difference is enormous.

The price is memory. For each token, every layer stores a key and a value. For a model with 8 billion weights this is about 128 kilobytes per token, so a conversation with 100,000 tokens needs 13 gigabytes, nearly as much as the model itself. That is why so much effort goes into making the cache smaller. You will see how in [[modern-llms]] and in [[batching-and-paging]].

## Reading and writing

You can see in the code that there are two phases. First the model reads the beginning. All of its tokens are known, so they can be processed at the same time, and the graphics card is busy. This phase is called ==prefill==. Then the model writes, one token after another, and each has to wait for the one before. This phase is called ==decode==.

This explains what you see in a chat program. After you have sent a long text, there is a short pause, and then the words appear one by one. The pause is the prefill. Many services also ask for more money for the tokens that are written than for the tokens that are read, and now you know why.

The writing ends when the model picks the special token for the end, or when it reaches a limit that you have set.

::: try
Our model can look back only 128 letters. The function `write_fast` breaks if the text gets longer. Try to write 200 letters with it. What is the error, and what could you do about it?
---
```py torch
try:
    write_fast("JULIET:\n", 200, lambda s: s.argmax())
except IndexError as error:
    print("IndexError:", error)
```

The table with the positions has only 128 rows. The slow version avoids this by cutting the text to the last 128 letters. With a cache this isn't so easy, because after the cut every letter stands at a new place, and all the stored keys and values are wrong. The simplest way is to throw the cache away from time to time, and to read the last 64 letters again. With RoPE the problem is smaller, since only the distances matter there.
:::

::: quiz
Q. What happens when you lower the temperature?
+ The likely tokens become even more likely | Yes. At zero, only the best one is left.
- The model gets faster | The amount of work stays the same.
- All tokens become equally likely | This happens when the temperature gets very high.
Q. You use top-p with 0.9. How many tokens are kept?
+ As many as are needed to reach 90% together, so it changes from place to place | Yes. It can be a single one or several hundred.
- 90% of the vocabulary | It is about the sum of the probabilities, and not about the number of tokens.
- Always 90 tokens | This would be top-k with $k = 90$.
Q. Why can the keys and values of old tokens be stored?
+ They don't change when new tokens are added, because no token can see what comes later | Yes. The causal mask makes the cache possible.
- They change so little that nobody notices | They don't change at all, and the result is exactly the same.
- They are part of the weights | They are calculated from the text and are different for each text.
Q. Why is there a pause before a chat program begins to answer?
+ The model first has to read everything you have sent | Yes. This is the prefill. After that the tokens come one by one.
- The model plans the whole answer first | It decides about one token at a time.
- The program waits so that it looks more human | There is a real reason, and it is the work of the first phase.
:::
