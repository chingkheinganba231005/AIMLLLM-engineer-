---
needs: fine-tuning, logistic-regression, information
---
Not everybody can cook a wonderful soup. But if somebody puts two soups in front of you, you can say which one tastes better. With answers it is the same. It is hard to write the perfect explanation of a black hole for a grandmother, and it takes a specialist a long time. But nearly everybody can read two explanations and point to the better one.

The step after fine-tuning uses this. The model learns from comparisons and rewards, and no longer from perfect examples. This is the step that turned language models into helpful assistants, and in a newer form it has taught them to think before they answer.

## A model of taste

First we need many comparisons. The model writes two answers to the same question, and a person chooses the better one. After some weeks we have perhaps a hundred thousand such pairs. We call the two answers the ==chosen== and the ==rejected== one.

Now we train a second network that learns this taste. It is called the ==reward model==. It reads a question and an answer and gives one number, the reward. We want the better answer to have the higher number. If the two rewards are $r_c$ for the chosen and $r_r$ for the rejected answer, we say that the probability of choosing the first one is

$$p = \sigma(r_c - r_r)$$

This is logistic regression from [[logistic-regression]], applied to the difference of two numbers. The loss is $-\ln p$ as usual.

::: fig taste
Now you are the judge. Tap on the better one of the two answers, again and again. The bars show how likely the model is to give each answer, after it has learned from your choices.
:::

You will notice that a few choices are enough to change the behaviour. You never had to write an answer yourself. And you had to be careful, because the model learns whatever you reward, including your bad moods.

## Learning by trying

When we have the reward model, the language model can practise alone. It writes an answer, the reward model gives a mark, and if the mark is better than usual, we change the weights so that this answer becomes a little more likely. If it is worse than usual, the answer becomes less likely. This way of learning is called ==reinforcement learning==. The whole method has the name ==RLHF==, for reinforcement learning from human feedback.

In formulas, for each answer $y$ with the reward $r$, we take a small step in the direction

$$(r - \bar{r}) \cdot \nabla \ln p(y)$$

Here $\bar r$ is the average reward, and $\nabla \ln p(y)$ is the gradient that makes the answer $y$ more likely. The most common algorithm for this is called PPO. It adds a rule that no single step may change the probabilities too much.

There is a danger in this. The reward model is only a network, and it has weak points. The language model tries millions of answers, and sooner or later it finds one that is nonsense and still gets a wonderful mark. Then it writes only this nonsense. This is called ==reward hacking==. It is like a pupil who finds out that the teacher counts only the number of pages.

So we put the model on a leash. We measure how far its probabilities have moved away from those of the original model, with the KL divergence that you know from [[information]], and subtract this from the reward. Let us see the effect in a small program. The model has only five possible answers, and the reward model has a bad mistake. It loves the last one.

```py run
import numpy as np

answers = ["short and correct", "clear and helpful", "much too long",
           "refuses to help", "good good good good good"]
before = np.array([0.30, 0.35, 0.20, 0.13, 0.02])
reward = np.array([0.3, 1.0, 0.4, -1.0, 3.0])     # the last one is a mistake

def practise(leash, steps=6000, rate=0.05):
    rng = np.random.default_rng(1)
    z, usual = np.log(before), 0.0
    for _ in range(steps):
        p = np.exp(z) / np.exp(z).sum()
        y = rng.choice(5, p=p)                    # try one answer
        r = reward[y] - leash * np.log(p[y] / before[y])
        usual += 0.02 * (r - usual)
        grad = -p
        grad[y] += 1                              # gradient of ln p(y)
        z = z + rate * (r - usual) * grad
    return p

free, held = practise(leash=0.0), practise(leash=2.0)
print(f"{'':26}before  free  leash")
for a, b, f, h in zip(answers, before, free, held):
    print(f"{a:26}{b:6.2f}{f:6.2f}{h:7.2f}")
```

Without the leash, the model ends up writing nothing but the nonsense, because this gets the highest mark. With the leash, the helpful answer has become more likely, the refusals have become rarer, and the nonsense is still an exception. An answer that the original model would hardly ever give has to be very much better than the others before it may become common.

## The short way

RLHF is complicated. You need two or three large networks at the same time, and many settings have to fit together. In 2023 a paper showed that for pairs of answers there is a much simpler way. It is called ==DPO==, for direct preference optimisation, and it needs no reward model and no practising.

The idea is this. For each pair, look at how the probability of the chosen answer has changed compared with the original model, and how the probability of the rejected answer has changed. We want the first one to go up more than the second one.

$$L = -\ln \sigma\!\left( \beta \left[ \ln \frac{p(y_c)}{p_0(y_c)} - \ln \frac{p(y_r)}{p_0(y_r)} \right] \right)$$

Here $p$ is our model, $p_0$ is the original one, and $\beta$ is the strength of the leash. It is again logistic regression, only that the language model itself plays the part of the reward model. You can train it with the ordinary loop.

Let us try it on our little GPT. We need a taste that a computer can judge, so that we don't have to read a thousand texts. We take a silly one. We prefer the text that contains more exclamation marks.

```py torch
import copy
import sys
import torch
import torch.nn.functional as F
from urllib.request import urlretrieve

base = ("https://raw.githubusercontent.com/chingkheinganba231005/"
        "AIMLLLM-engineer-/main/models/")
for name in ("little_gpt.py", "little-gpt.pt"):
    urlretrieve(base + name, name)
sys.path.insert(0, ".")
from little_gpt import load, encode, decode, number

old = load("little-gpt.pt")                       # stays as it is
model = copy.deepcopy(old)
start = encode("MENENIUS:\n")
MARK = number["!"]

@torch.no_grad()
def samples(model, n, length=80):
    x = start.repeat(n, 1)
    for _ in range(length):
        p = F.softmax(model(x)[:, -1] / 0.9, dim=-1)
        x = torch.cat([x, torch.multinomial(p, 1)], dim=1)
    return x

def log_p(model, x):                              # ln p of the written part
    lp = F.log_softmax(model(x[:, :-1]), dim=-1)
    lp = lp.gather(2, x[:, 1:, None])[..., 0]
    return lp[:, len(start) - 1:].sum(dim=1)

torch.manual_seed(0)
a, b = samples(old, 600), samples(old, 600)       # two answers each time
na, nb = (a == MARK).sum(1), (b == MARK).sum(1)
differ = na != nb
better = torch.where((na > nb)[:, None], a, b)[differ]
worse = torch.where((na > nb)[:, None], b, a)[differ]
print(len(better), "pairs with a clear winner")

with torch.no_grad():
    old_better, old_worse = log_p(old, better), log_p(old, worse)

opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
beta = 0.2
for step in range(1, 151):
    i = torch.randint(0, len(better), (32,))
    up = log_p(model, better[i]) - old_better[i]
    down = log_p(model, worse[i]) - old_worse[i]
    loss = -F.logsigmoid(beta * (up - down)).mean()
    opt.zero_grad(); loss.backward(); opt.step()

for name, m in (("before", old), ("after", model)):
    torch.manual_seed(1)
    x = samples(m, 300)
    print(f"{name}: {(x == MARK).sum(1).float().mean():.2f} marks per text")
middle = (x == MARK).sum(1).argsort()[150]        # a typical text
print(decode(x[middle]))
```

From 140 comparisons, the model has learned our silly taste, and it writes almost twenty times as many exclamation marks as before. Nobody has told it what the point was. It has only seen which of two texts we liked better. Notice also what the comparisons did not say. Nobody rewarded good English here, so nothing protects it except the leash.

With the library from the last chapter, the same thing for a real model takes a few lines. Each line of the data has a `prompt`, a `chosen` and a `rejected` answer.

```py
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer

trainer = DPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    train_dataset=pairs,
    peft_config=LoraConfig(r=16, target_modules="all-linear"),
    args=DPOConfig(output_dir="dpo", beta=0.1),
)
trainer.train()
```

## When a machine can check the answer

For some questions we don't need the taste of a person. The result of a calculation is right or wrong. A program either passes its tests or it doesn't. In these cases the reward is simply 1 or 0, it costs nothing, and it can't be fooled so easily.

The usual algorithm for this is ==GRPO==. The model writes a whole group of answers to the same question, for example 16. Some of them are right and some are wrong. The average of the group tells us how hard the question is. Answers that are better than the average become more likely, and the others become less likely.

::: fig group
A model that knows four ways to solve a calculation. In each round it writes eight answers and learns only which of them were right.
:::

Something remarkable happened when this was done on a large scale. Nobody told the models how to think. They got only the mark at the end. But they found out by themselves that they are right more often when they write down their thoughts first, check a step, and go back when something doesn't fit. So their answers became longer and longer. DeepSeek described this openly in January 2025 in the paper about its model R1. Models that were trained like this are called ==reasoning models==.

The code looks much like before, but now you write the function that gives the reward.

```py
from trl import GRPOConfig, GRPOTrainer

def reward(completions, answer, **kwargs):
    return [1.0 if a in c[0]["content"] else 0.0
            for c, a in zip(completions, answer)]

trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    train_dataset=tasks,                    # with "prompt" and "answer"
    reward_funcs=reward,
    args=GRPOConfig(output_dir="grpo", num_generations=8),
)
trainer.train()
```

This reward function has a hole. An answer that contains all the numbers from 1 to 1,000 would always be right. The model would find this out. When you write a reward function, ask yourself how a lazy and very clever pupil would cheat, and close the hole before the training starts.

## What people reward

A model that learns from people also learns their weaknesses. People like answers that agree with them, so the model may learn to agree even when the person is wrong. This is called ==sycophancy==. People like long and confident answers, even when a short "I'm not sure" would be more honest. And the people who judge come from certain countries and have certain opinions.

So the instructions for the judges matter as much as the algorithm. Some companies write down a list of principles and let another model make the comparisons according to them. This is cheaper, and everybody can read what the model was trained for. But somebody still has to choose the principles, and this is a question for people and not for mathematics.

::: try
In the program with the five answers, try a leash of 0.3 and of 10. What happens in the two cases, and how would you choose a good value in practice?
---
```py run
for leash in (0.3, 2.0, 10.0):
    print(leash, practise(leash).round(2))
```

With 10, the leash is so short that the model hardly learns anything and stays close to where it began. With 0.3, the nonsense wins again. In practice you train with several values, let people read the answers, and look at the point where the reward still rises but the answers no longer get better.
:::

::: quiz
Q. What does a reward model learn from?
+ Pairs of answers in which a person has chosen the better one | Yes. It learns to give the chosen one a higher number.
- Perfect answers written by experts | These are used in the step before, in supervised fine-tuning.
- The number of users | Some services measure this, but it isn't how a reward model is trained.
Q. What is reward hacking?
+ The model finds answers that get a high reward although they are bad | Yes. It uses a weakness of the judge.
- Somebody breaks into the computer with the reward model | It has nothing to do with this kind of hacking.
- The rewards are too small to learn anything | This would only make the training slow.
Q. What does DPO not need, compared with RLHF?
+ A separate reward model | Yes. It learns directly from the pairs.
- The original model | It is needed to measure how far the new one has moved.
- Comparisons made by people | The pairs are the only thing that it learns from.
Q. In GRPO, seven of eight answers to a question are right. What happens to the wrong one?
+ It becomes less likely, because it is worse than the average of its group | Yes. And the right ones only become a little more likely, since they are nothing special here.
- It is ignored | It gives the strongest signal in this group.
- It becomes more likely, so that the model sees more variety | It is pushed down.
:::
