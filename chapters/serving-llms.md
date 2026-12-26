---
needs: generating-text, profiling-gpus, web-services
---
You have a language model with 8 billion weights and one graphics card, and tomorrow a hundred people want to use it. How fast will the answers be? How many people can use it at the same time? And what does an answer cost? In this chapter you will learn to calculate all of this on a sheet of paper. The numbers will also show you why the tricks in the next three chapters were invented.

## What the user feels

You remember from [[generating-text]] that there are two phases. In the prefill, the model reads the question, all tokens at once. In the decode phase, it writes the answer, one token after the other. The user notices the two in different ways, and so there are two numbers.

The ==time to first token==, or TTFT, is the pause before the answer begins. Below half a second it feels immediate. After three seconds people become impatient.

The ==time per output token== says how quickly the words appear after that. A person reads about 5 tokens per second. So if 20 tokens per second arrive, nobody will complain about the speed. For a program that waits for the end of the answer, it can't be fast enough.

::: fig parts
One request from the beginning to the end. Change the length of the question and of the answer.
:::

For the owner of the card there is a third number, the ==throughput==. It says how many tokens per second the card produces for all users together. This number decides what each answer costs.

As always, look at the percentiles from [[monitoring]] and not at the average. A typical goal would be that 95% of all requests get their first token within 500 milliseconds, and then at least 25 tokens per second.

## How fast can one answer be?

To write one token, every weight of the model has to be fetched from the memory of the card once. In the roofline picture of [[profiling-gpus]], this was the case with the matrix and a single vector, where the calculating units are bored and the memory is the limit. So the best possible speed is simply

$$\text{tokens per second} \le \frac{\text{bandwidth of the memory}}{\text{size of the weights}}$$

```py run
def fastest(billion, bytes_each, bandwidth):
    return bandwidth / (billion * 1e9 * bytes_each)

for name, bandwidth in [("a laptop, 0.1 TB/s", 0.1e12),
                        ("RTX 4090, 1.0 TB/s", 1.0e12),
                        ("H100, 3.35 TB/s", 3.35e12)]:
    row = [fastest(8, b, bandwidth) for b in (2, 0.5)]
    print(f"{name:20} 16 bits: {row[0]:5.0f}   4 bits: {row[1]:5.0f}",
          "tokens per second")
```

This little formula is surprisingly good. Real programs reach perhaps two thirds of it. You also see at once why people store the weights with fewer bits. With 4 bits, the model isn't only four times smaller but also up to four times faster.

## Many users at once

For a single user, the card fetches all the weights and uses each of them once. If 50 users are served in the same step, the weights are fetched only once as well, and each is used 50 times. The step takes hardly any longer. So the throughput grows almost 50 times, and nobody notices anything.

This goes well until one of two limits is reached. Either the calculating units are finally busy, or the memory is full, because each user needs space for the KV cache.

::: fig trade
A model on one H100. More users share the card, and at some point the speed for each of them begins to fall.
:::

How much space does the KV cache need? For Llama 3.1 with 8 billion weights it is 128 kilobytes for each token, as you calculated in [[generating-text]]. If the weights take 16 GB of an H100, about 60 GB are left.

```py run
free = 80e9 - 16e9 - 4e9                 # weights, and some reserve
per_token = 2 * 32 * 8 * 128 * 2         # keys and values, 32 layers,
                                         # 8 heads with 128 numbers, 2 bytes
print(f"{per_token / 1024:.0f} KB for each token,",
      f"space for {free / per_token:,.0f} tokens")
for length in (1000, 8000, 100_000):
    print(f"conversations with {length:7,} tokens:",
          f"{free / per_token / length:4.0f} at the same time")
```

So the length of the conversations decides how many people fit onto the card. With short questions there is space for hundreds. If everybody uploads a book, there is space for four or five. That is why the next chapter is mostly about managing this memory.

## What a million tokens cost

If you know the throughput, the price is a simple division.

$$\text{price of a million tokens} = \frac{\text{price of the card per hour}}{\text{tokens per hour}} \cdot 10^6$$

```py run
def price(per_hour, tokens_per_second, busy=0.5):
    return per_hour / (tokens_per_second * 3600 * busy) * 1e6

print(f"one user at a time, 150 tokens/s:    {price(2.5, 150):6.2f} $")
print(f"many users together, 8,000 tokens/s: {price(2.5, 8000):6.2f} $")
```

The setting `busy=0.5` says that the card has something to do for only half of the time, because at night hardly anybody asks. The difference between the two lines is a factor of 50, with the same card and the same model. Whoever keeps the card full can offer the same service for a fraction of the price.

You also see why reading is cheaper than writing. In the prefill, all the tokens of the question go through the model together, so the card is well used. In the decode phase, each token needs its own step.

## Testing before the users come

A server behaves differently with one user and with a hundred. So test it with a realistic load. Send requests at random moments and not one after another, with lengths that look like the real ones. Raise the number of requests per second step by step, and write down the times. At first nothing happens. Then, at a certain rate, the time to the first token suddenly shoots up, because a line is forming, as in [[databases-and-queues]]. Plan to stay clearly below this point. The servers that we meet in the next chapter bring tools for such tests.

The rate at which the server still keeps its promises is called ==goodput==. A server with an enormous throughput is worth nothing if each user has to wait for ten seconds.

::: try
You want to offer a model with 70 billion weights, stored with 8 bits, on H100 cards. How many cards do you need at least? How fast can a single answer be? And why do you need more cards than the weights alone would require?
---
The weights take 70 GB. This fits onto a card with 80 GB, but only a few gigabytes would be left for the KV cache, and that isn't enough for more than a handful of short conversations. So you take at least two cards, with 35 GB of weights on each and about 40 GB free for the conversations.

For the speed, both cards work at the same time, and together they fetch $2 \cdot 3.35$ TB per second. So at most $6.7 \cdot 10^{12} / (70 \cdot 10^9) = 96$ tokens per second are possible for one user, and in practice perhaps 60, because the two cards also have to talk to each other.
:::

::: quiz
Q. What does the time to first token mainly consist of?
+ Waiting in the line and reading the question | Yes. The longer the question, the longer the prefill.
- Writing the complete answer | This comes after the first token.
- Loading the model from the disk | The model is loaded only once, when the server starts.
Q. Why is a card used so badly when it serves only one user?
+ All the weights are fetched from the memory, and each is used only once | Yes. The calculating units have almost nothing to do.
- The model is too small for the card | The same happens with large models.
- One user can't ask enough questions | Even while an answer is being written, the card is mostly waiting for its memory.
Q. What limits the number of long conversations on one card?
+ The memory for the KV cache | Yes. Every token of every conversation needs its place.
- The number of CUDA cores | They are the limit for many short requests, but not for long texts.
- The speed of the network | The text itself is tiny.
Q. A card costs 3 dollars per hour and produces 5,000 tokens per second without a pause. What do a million tokens cost?
+ About 17 cents | Yes. In one hour there are 18 million tokens.
- About 3 dollars | This is the price of 18 million tokens.
- About 10 dollars | You have calculated with minutes and not with hours.
:::
