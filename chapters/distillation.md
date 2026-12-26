---
needs: preferences, information, diffusion
---
A large model gives good answers, but it is slow and expensive. A small one is fast and cheap, but its answers are worse. Can the small one learn from the large one? It can, and in many cases the result is better than if you had trained the small model on the original data. The method is called ==distillation==. The large model is the teacher, and the small one is the student.

You use distilled models every day without knowing it. The model that completes your words on the phone, and the cheap version of a well-known chat model, have most likely learned from a larger one.

## What the wrong answers tell

In ordinary training, each picture of a digit has one label. It says "this is a 7", and nothing else. The teacher can say more. For a certain picture it says that it is a 7 with 36%, a 1 with 33% and a 4 with 31%. This is far more useful. The student learns that this particular 7 is badly written, and that the figures 7, 1 and 4 can look alike.

::: fig soft
Four badly written digits and one clear one, with the probabilities of a real network that was trained on the digits. A higher temperature makes the small differences visible.
:::

These probabilities are called ==soft labels==. If a picture is very clear, the teacher is nearly 100% sure, and the other probabilities are too tiny to have any influence. So we use a trick that you know from [[generating-text]]. We divide the scores by a temperature $T$ before the softmax, for the teacher and the student. With a temperature of 3 or 5, the small probabilities grow and can be learned.

The loss compares the two distributions with the KL divergence from [[information]].

$$L = T^2 \cdot \mathrm{KL}\big(\, p_{\text{teacher}}^{(T)} \,\big\|\, p_{\text{student}}^{(T)} \big)$$

The factor $T^2$ makes up for the fact that a higher temperature makes the gradients smaller. If you also have the true labels, you can add the ordinary cross-entropy and mix the two losses.

## A test with digits

We train a teacher on 1,200 pictures. Then we take a much smaller student in three situations. First it gets only 60 pictures with their labels. Then it gets the same 60 pictures, but with the probabilities of the teacher. In the end the teacher also gives its opinion on the other pictures, for which we pretend that nobody has written any labels.

```py torch
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
X, y = torch.tensor(X / 16, dtype=torch.float32), torch.tensor(y)
a, b, c, d = train_test_split(X, y, test_size=0.33, random_state=0)

def net(hidden):
    return nn.Sequential(nn.Linear(64, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, 10))

def train(model, x, loss_of, steps=1000):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
    for _ in range(steps):
        i = torch.randint(0, len(x), (64,))
        loss = loss_of(model(x[i]), i)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return (model(b).argmax(1) == d).float().mean().item()

torch.manual_seed(0)
teacher = net(512)
right = train(teacher, a, lambda s, i: F.cross_entropy(s, c[i]))
print(f"teacher: {right:.3f}")
with torch.no_grad():
    opinion = teacher(a)

def follow(s, i, T=4.0):                       # listen to the teacher
    p, q = F.softmax(opinion[i] / T, 1), F.log_softmax(s / T, 1)
    return T * T * F.kl_div(q, p, reduction="batchmean")

for name, count, loss_of in [
    ("60 pictures, true labels", 60, lambda s, i: F.cross_entropy(s, c[i])),
    ("60 pictures, teacher's opinion", 60, follow),
    ("1,203 pictures, teacher's opinion", len(a), follow)]:
    result = []
    for seed in range(5):
        torch.manual_seed(seed)
        result.append(train(net(16), a[:count], loss_of))
    print(f"{name:34} {sum(result) / 5:.3f}")
```

With only 60 labelled pictures, the student is wrong in one of five cases. The same 60 pictures with the opinion of the teacher make it clearly better, although no new picture was added. And when the teacher also comments on the pictures without labels, the student gets most of the way to the teacher, although it has about 200 times fewer weights.

## Distilling a language model

For language models there are three ways, and they need different things from the teacher.

The simplest way uses only text. The teacher answers many questions, and the student is trained on these answers with ordinary fine-tuning. You need nothing but the texts, so the teacher can be any model, even one that you reach over the internet. This is how small reasoning models were made in 2025. DeepSeek let its large model R1 solve hundreds of thousands of problems with all its thoughts written down, and then smaller models learned from these solutions.

The second way uses the probabilities. For each token the student sees what the teacher thinks about all the possible tokens. This gives much more information for each word. But you need access to the inside of the teacher, and both models must have the same tokeniser.

The third way turns the roles around. The student writes, and the teacher corrects it. For each token that the student has written, the teacher says how likely it would have been. This is called on-policy distillation. It has an advantage that every pupil knows. If you only watch how an expert solves problems, you never learn what to do after your own first mistake. If the teacher corrects your own attempts, you learn exactly that.

Before you do any of this, read the licence of the teacher. Some companies forbid that the answers of their model are used to build a rival, while many open models allow it.

## Taking larger steps

Distillation can also save steps. In [[diffusion]] we saw that a picture is made by cleaning it many times, and that this takes long. Now take a finished diffusion model as the teacher. Let it make two small steps. The student learns to get to the same place in a single step. When it can do this, the student becomes the new teacher, and we do the same again. After each round, only half as many steps are needed.

::: fig halve
The path from noise to a picture. The teacher takes many small steps, and after each round the student needs only half as many.
:::

In this way a model with 1,024 steps can come down to 4 in eight rounds. This is called progressive distillation. The pictures become a little worse, but they appear in a moment and not after half a minute.

## When is it worth it?

Distillation pays off when you have a narrow task and many requests. Suppose that a large model sorts the emails of a company very well, but it costs one cent per email, and there are a million emails each month. You let it sort 20,000 of them, check a part by hand, and train a small model on the result. For this one task the small model may be just as good, and it costs a hundredth of the price.

It doesn't pay off if the questions are very different from each other. A small model has less room for knowledge. It can imitate the tone of the teacher perfectly and still make up facts, and this is worse than a clumsy answer, because it sounds so convincing. So test the student on the facts and not only on the style.

::: try
In the experiment, change the temperature in `follow` to 1 and to 20. Does it matter for the student with 60 pictures?
---
```py torch
for T in (1.0, 4.0, 20.0):
    result = []
    for seed in range(5):
        torch.manual_seed(seed)
        result.append(train(net(16), a[:60],
                            lambda s, i: follow(s, i, T)))
    print(f"T = {T:4}  {sum(result) / 5:.3f}")
```

With a temperature of 1, the opinion of the teacher is nearly the same as the plain label, because the teacher is so sure on the pictures that it has learned from. With a higher one, the student can also learn from the small differences between the wrong answers. In this experiment, 20 was even better than 4. There is no rule for the best value, so try a few.
:::

::: quiz
Q. Why can the probabilities of a teacher be better than the true labels?
+ They also show which wrong answers are nearly right | Yes. "A 7 that looks a bit like a 1" tells the student more than "a 7".
- The teacher is always right | It makes mistakes, and the student learns some of them too.
- They are easier to store | They take ten numbers for each picture, and a label takes only one.
Q. What does a higher temperature do in distillation?
+ It makes the small probabilities larger, so that the student can learn from them | Yes. Without it, the teacher often gives nearly 100% to one class.
- It makes the teacher more accurate | The order of the classes stays the same, so the accuracy doesn't change.
- It makes the training faster | The number of steps is the same.
Q. You can reach the teacher only over the internet and get only its texts. What can you do?
+ Collect its answers and train the student on them, if the licence allows it | Yes. For this way you need nothing but the text.
- Nothing, because you need the probabilities | They help, but they aren't necessary.
- Copy the weights of the teacher | You don't have them.
Q. A diffusion model needs 64 steps. After how many rounds of progressive distillation does it need 4?
+ 4 | Yes. 64, 32, 16, 8, 4.
- 16 | Each round halves the number, so it goes much faster.
- 60 | Each round doesn't save only one step.
:::
