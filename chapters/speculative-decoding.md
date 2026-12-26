---
needs: serving-llms, distillation
---
A large model writes one token after another, and for each of them it has to fetch all of its weights from the memory. But most of the tokens are easy. After "How are", nearly every model would continue with "you". It seems a waste to use hundreds of billions of weights for this.

Imagine an experienced editor and a quick young assistant. The assistant writes the next five words. The editor reads them at a glance, accepts the ones that she would have written herself, and corrects the first one that she doesn't like. Then the assistant goes on from there. The final text is exactly the one that the editor would have written alone, but she had to look at the page far less often. This method is called ==speculative decoding==.

::: fig play
The small model writes ahead, and the large one checks. Press Next.
:::

## Why checking is faster than writing

It isn't obvious that this saves time, since the large model still has to look at every token. The reason is the one from [[serving-llms]]. When a token is written, the card fetches all the weights and uses each of them once. When five tokens are checked, the card fetches all the weights once as well, and uses each of them five times. Both take nearly the same time.

And why can the model check five tokens at once, although it can't write five at once? For checking, all five are already there. This is just like the training, where each position of the text predicts the one after it. A single forward pass gives the opinion of the large model at every position.

## With our little GPT

We play this with the little GPT as the large model. The assistant is much simpler. It is a table that says which letter came most often after the last four letters in the plays of Shakespeare. Looking something up in this table costs almost nothing.

```py torch
import sys
import torch
from collections import Counter, defaultdict
from urllib.request import urlopen, urlretrieve

base = ("https://raw.githubusercontent.com/chingkheinganba231005/"
        "AIMLLLM-engineer-/main/models/")
for name in ("little_gpt.py", "little-gpt.pt"):
    urlretrieve(base + name, name)
sys.path.insert(0, ".")
from little_gpt import load, encode, decode

url = ("https://raw.githubusercontent.com/karpathy/char-rnn/master/"
       "data/tinyshakespeare/input.txt")
plays = encode(urlopen(url).read().decode()).tolist()

table = defaultdict(Counter)
for n in range(1, 5):                              # the last 1 to 4 letters
    for i in range(n, len(plays)):
        table[tuple(plays[i - n:i])][plays[i]] += 1
best_next = {k: c.most_common(1)[0][0] for k, c in table.items()}

def assistant(ids):
    for n in (4, 3, 2, 1):
        if tuple(ids[-n:]) in best_next:
            return best_next[tuple(ids[-n:])]

model = load("little-gpt.pt")

@torch.no_grad()
def write(start, n, ahead):
    ids, looks = encode(start).tolist(), 0
    end = len(ids) + n
    while len(ids) < end:
        draft = ids[:]
        for _ in range(ahead):                     # the assistant writes
            draft.append(assistant(draft))
        choice = model(torch.tensor([draft]))[0].argmax(-1).tolist()
        looks += 1                                 # the large model looks
        k = len(ids)
        while k < len(draft) and draft[k] == choice[k - 1]:
            k += 1                                 # accepted
        ids = draft[:k] + [choice[k - 1]]          # and one of its own
    return decode(ids[:end]), looks

slow, looks = write("KING RICHARD:\n", 100, ahead=0)
print(f"alone:           {looks:3} looks for 100 letters")
for ahead in (2, 4, 8):
    fast, looks = write("KING RICHARD:\n", 100, ahead)
    print(f"{ahead} letters ahead: {looks:3} looks, same text: {fast == slow}")
```

Look at the last column. The text is the same, letter by letter. The assistant can be as silly as it likes. It never makes the result worse, only slower.

Every look of the large model gives at least one token, because at the first place where the two disagree, the large model already knows what it would have written. So even if the assistant is always wrong, we need no more looks than before.

## When the dice are used

So far the large model has always taken the best token. But usually we draw at random, as in [[generating-text]]. Then the question is a different one. How do we make sure that the results have the same probabilities as before?

The rule is simple and clever. Let $q$ be the probability that the assistant gave to its token, and $p$ the one of the large model. The token is accepted with the probability

$$\min\!\left(1, \frac{p}{q}\right)$$

If the large model likes the token at least as much as the assistant did, it is always accepted. Otherwise, only sometimes. If it is rejected, a new token is drawn from what is missing, which means from the parts where $p$ is larger than $q$. It can be proved that the result then follows $p$ exactly. We can also just try it.

```py run
import numpy as np
rng = np.random.default_rng(0)

p = np.array([0.50, 0.30, 0.15, 0.05])            # the large model
q = np.array([0.20, 0.60, 0.10, 0.10])            # the assistant
missing = np.maximum(p - q, 0)
missing /= missing.sum()

count, accepted = np.zeros(4), 0
for _ in range(100_000):
    x = rng.choice(4, p=q)                        # the assistant proposes
    if rng.random() < min(1, p[x] / q[x]):
        accepted += 1
    else:
        x = rng.choice(4, p=missing)
    count[x] += 1
print("result:  ", (count / count.sum()).round(3))
print("wanted:  ", p)
print(f"accepted: {accepted / 1000:.0f}%, expected {np.minimum(p, q).sum():.0%}")
```

Although the assistant has a completely different taste, the result has the probabilities of the large model.

## How much is it worth?

This depends on how often the assistant is right. If each of its tokens is accepted with the probability $a$, and it writes $k$ tokens ahead, one look gives on average

$$\frac{1 - a^{k+1}}{1 - a}$$

tokens. The assistant needs time as well, so writing further and further ahead doesn't pay off.

::: fig gain
How much faster the writing becomes, depending on how many tokens the assistant writes ahead.
:::

In practice people reach a factor of two or three. It works best for predictable texts, such as program code, translations, or an answer that repeats parts of the question. For poetry with a high temperature it doesn't help much.

There is one important condition. The trick uses calculating units that would otherwise be bored. If the card already serves a hundred people at the same time, the units are busy, and the tokens that are checked and thrown away cost real time. So speculative decoding helps when few people are using the card, or when each answer has to be as fast as possible.

## Where the assistant comes from

The first possibility is a small model of the same family, with the same tokeniser. A model with 0.6 billion weights can write ahead for one with 70 billion.

The second one needs no model at all. If the answer will probably repeat parts of the prompt, as in a summary or when a program is changed, the server looks for the last few tokens in the prompt and proposes what came after them there.

The third one is the most popular for large services today. The large model gets a few small additional layers, which are trained to guess the next tokens from its own inner vectors. The names that you will meet are Medusa, EAGLE and multi-token prediction. Since these layers know what the large model is thinking, they are right very often.

In vLLM you switch it on with one more setting.

```sh
vllm serve Qwen/Qwen3-4B-Thinking-2507 \
    --speculative-config '{"model": "Qwen/Qwen3-0.6B",
        "num_speculative_tokens": 5, "method": "draft_model"}'
```

Then measure, with your own requests, whether it really helps.

::: try
The assistant is right in 80% of the cases, and it writes 4 tokens ahead. Each of its tokens costs 10% of the time of one look. How much faster is the whole? What if it is right in only 40%?
---
```py run
def faster(a, k, cost):
    tokens = (1 - a ** (k + 1)) / (1 - a)
    return tokens / (1 + k * cost)

for a in (0.8, 0.4):
    print(f"right in {a:.0%}: {faster(a, 4, 0.1):.2f} times as fast",
          f" (with 1 token ahead: {faster(a, 1, 0.1):.2f})")
```

With 80% it is more than twice as fast. With 40% almost nothing is left of the advantage, and it is a bit better to write only one or two tokens ahead. Good servers change this number by themselves while they are running.
:::

::: quiz
Q. Does speculative decoding change the text?
+ No, the result is the same as from the large model alone | Yes. The assistant only makes proposals.
- Yes, it gets a little worse | Every token that the large model doesn't agree with is replaced.
- Yes, it becomes a mixture of the two models | With the rule for accepting, only the large model decides.
Q. Why is checking five tokens hardly slower than writing one?
+ The weights have to be fetched only once in both cases | Yes. The calculating units have enough spare time.
- Checking is a simpler calculation | It is the same calculation, only for five positions.
- The small model does the checking | The small one writes, and the large one checks.
Q. The assistant proposes five tokens, and the second one is wrong. How many new tokens are there after this look?
+ Two, the first one of the assistant and one of the large model | Yes. The rest is thrown away, since it was built on the wrong token.
- Four | The tokens after the wrong one can't be used any more.
- None | The first token was right, and the large model gives its own second one.
Q. When does speculative decoding not help?
+ When the card is already busy with many users | Yes. Then the tokens that are thrown away cost real time.
- When the answers are long | It helps with long answers too.
- When the text is easy to predict | This is where it helps the most.
:::
