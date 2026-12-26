---
needs: build-a-gpt, scaling-laws, matrices
---
A model that has only read the internet is a strange thing to talk to. Ask it "What is the capital of France?", and it may answer "What is the capital of Germany? What is the capital of Spain?" It isn't stupid. It has learned to continue texts, and on the internet a question like this often stands in a list of similar questions.

Such a model is called a ==base model==. To turn it into an assistant, or to teach it the special way of working in your company, you train it a little further with examples of what you want. This is called ==fine-tuning==. In this chapter you will learn how it works, how to do it with little money, and when you should leave it alone.

## Do you need it at all?

There are three ways to make a model do what you want, and you should try them in this order.

| Way | Good for | Effort |
|---|---|---|
| Write better instructions, see [[prompting]] | most things | minutes |
| Give it your documents, see [[rag]] | facts that are new, private or often change | days |
| Fine-tune it | a fixed style or format, a narrow task that must be fast and cheap | weeks |

Fine-tuning is good at teaching a behaviour. It is bad at teaching facts. If you train a model on the price list of your shop, it will remember some prices, mix up others, and next month they are all wrong. Put the price list into the question instead.

## Learning from examples

You collect examples of conversations that went well. Each of them has a question from a user and a good answer. Then you train the model on them, with the same loop as in [[build-a-gpt]]. This is called ==supervised fine-tuning==, or SFT. A few thousand good examples are often enough, because the model already knows the language and the world. It only has to learn how to behave.

To the model, a conversation is one long row of tokens. Special tokens mark who is speaking. The exact form is different for each family of models and is called its ==chat template==. If you train with one form and use another one later, the results are poor, and there is no error message.

::: fig turns
How a conversation looks to the model, and which of its tokens are used for the loss.
:::

We don't want the model to learn how to ask the questions of the user. So the loss is calculated only for the tokens of the answers. For all the others we do the forward pass, but we ignore the prediction. This is called loss masking.

## The trouble with large models

You could train all the weights again, with a small learning rate. This is called full fine-tuning, and for a small model it is fine. But you know from [[scaling-laws]] that training takes about 16 bytes for each weight. For a model with 8 billion weights this makes 128 GB, and you would need several expensive cards. For each new task you would also get a complete copy of the model with 16 GB. And if you train too long, the model forgets what it knew before, which is called ==catastrophic forgetting==.

## LoRA

In 2021, researchers at Microsoft had an idea that solved all of this at once. They kept the original weights frozen and trained only a small correction to them.

Take a layer with a weight matrix $W$ of size 4096 × 4096. That makes about 17 million weights. The correction would be another matrix of the same size, and nothing would be gained. But the correction doesn't need to be complicated. You remember from [[eigenvectors-and-svd]] that a matrix of low rank can be written as a product of two thin matrices. So we say that the correction must have this form.

$$W' = W + B A$$

If the rank is $r = 16$, then $A$ has the size 16 × 4096 and $B$ has the size 4096 × 16. Together they have 131,072 weights, which is less than one percent of the original. The method is called ==LoRA==, for low-rank adaptation.

::: fig lora
The large matrix stays as it is, and only the two thin ones are trained. Change the rank and the size of the layer.
:::

At the start $B$ is full of zeros, so the correction is zero, and the model behaves exactly like before. Then the training slowly moves it away from there.

The result of the training is a small file, often less than 100 MB, which is called an ==adapter==. You can have one adapter for legal texts and one for customer letters, and use them with the same large model. When you are finished, you can also add $BA$ to $W$ once and for all, and the model is as fast as before.

## Let us do it

We take our little GPT, which can write Shakespeare, and teach it a small service. The user gives it a word, and it should answer with the same word in capital letters, for example "king: KING". The program builds LoRA from nothing.

```py torch
import math
import re
import sys
import torch
from torch import nn
import torch.nn.functional as F
from urllib.request import urlopen, urlretrieve

base = ("https://raw.githubusercontent.com/chingkheinganba231005/"
        "AIMLLLM-engineer-/main/models/")
for name in ("little_gpt.py", "little-gpt.pt"):
    urlretrieve(base + name, name)
sys.path.insert(0, ".")
from little_gpt import load, encode, decode

class LoRA(nn.Module):
    def __init__(self, layer, r):
        super().__init__()
        self.layer = layer
        out, into = layer.weight.shape
        self.A = nn.Parameter(torch.randn(r, into) / math.sqrt(into))
        self.B = nn.Parameter(torch.zeros(out, r))

    def forward(self, x):
        return self.layer(x) + x @ self.A.T @ self.B.T

torch.manual_seed(0)
model = load("little-gpt.pt")
for w in model.parameters():
    w.requires_grad = False                    # freeze everything
for block in model.blocks:                     # and add the corrections
    block.attention.qkv = LoRA(block.attention.qkv, 8)
    block.attention.out = LoRA(block.attention.out, 8)
    block.mlp[0] = LoRA(block.mlp[0], 8)
    block.mlp[2] = LoRA(block.mlp[2], 8)

new = [w for w in model.parameters() if w.requires_grad]
total = sum(w.numel() for w in model.parameters())
print(f"{sum(w.numel() for w in new):,} of {total:,} weights are trained")
```

For the exercises we take words from the plays. A thousand of them are kept back for the test, so that we see whether the model has learned the rule and not the words.

```py torch
url = ("https://raw.githubusercontent.com/karpathy/char-rnn/master/"
       "data/tinyshakespeare/input.txt")
words = sorted(set(re.findall(r"\b[a-z]{3,9}\b", urlopen(url).read().decode())))
order = torch.randperm(len(words)).tolist()
exam = [words[i] for i in order[:1000]]
school = [words[i] for i in order[1000:]]

def batch(n=64, length=22):
    x = torch.zeros(n, length, dtype=torch.long)       # 0 is a new line
    learn = torch.zeros(n, length, dtype=torch.bool)
    for row, i in enumerate(torch.randint(0, len(school), (n,))):
        w = school[i]
        ids = encode(f"{w}: {w.upper()}\n")
        x[row, :len(ids)] = ids
        learn[row, len(w) + 2 : len(ids)] = True       # only the answer
    return x, learn

@torch.no_grad()
def right():
    n = 0
    for w in exam:
        ids = encode(f"{w}: ")[None]
        for _ in range(len(w) + 1):
            ids = torch.cat([ids, model(ids)[:, -1:].argmax(-1)], dim=1)
        n += decode(ids[0]) == f"{w}: {w.upper()}\n"
    return n / len(exam)

print(f"before: {right():.1%} right")
opt = torch.optim.AdamW(new, lr=3e-3)
for step in range(1, 601):
    opt.param_groups[0]["lr"] = 3e-3 * (1 - step / 601)   # slower and slower
    x, learn = batch()
    scores = model(x[:, :-1])
    loss = F.cross_entropy(scores[learn[:, 1:]], x[:, 1:][learn[:, 1:]])
    opt.zero_grad(); loss.backward(); opt.step()
    if step in (100, 300, 600):
        print(f"step {step}: loss {loss.item():.3f}, {right():.1%} right")
```

Look at the line that calculates the loss. The table `learn` picks out the tokens of the answer, and only these are compared. This is the loss masking that we talked about.

Before the training, the model has never seen this game and gets nothing right. At the end it writes nearly all of the thousand test words correctly, although none of them was in the exercises. So it has learned the rule and not the words, and for this only five percent of the weights were needed.

## Even less memory

With LoRA we don't need gradients and Adam averages for the large matrices, but we still have to load them. For a model with 8 billion weights this makes 16 GB. ==QLoRA== stores the frozen weights with only 4 bits each. They are a little less exact then, but they aren't trained anyway, and the correction can make up for some of the errors. The 8 billion weights now need about 4 GB, and the training runs on a card that you can find in a good gaming computer. How numbers can be squeezed into 4 bits is explained in [[quantisation]].

## With the usual libraries

In practice you don't write LoRA yourself. The libraries of Hugging Face do it for you. `transformers` loads the model, `peft` adds the corrections, and `trl` has the training loop. The file `data.jsonl` contains one conversation in each line.

```json
{"messages": [{"role": "user", "content": "Where is the king?"}, {"role": "assistant", "content": "The king is in the garden."}]}
```

```py
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

data = load_dataset("json", data_files="data.jsonl", split="train")

trainer = SFTTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",       # any model from the hub
    train_dataset=data,
    peft_config=LoraConfig(r=16, lora_alpha=32,
                           target_modules="all-linear"),
    args=SFTConfig(output_dir="adapter", num_train_epochs=2,
                   per_device_train_batch_size=4, learning_rate=2e-4),
)
trainer.train()
trainer.save_model()
```

The setting `lora_alpha` divided by `r` is a factor in front of the correction. As it stands here, the library uses the whole conversation for the loss. With `assistant_only_loss=True` it uses only the answers, if the chat template of the model supports this.

## The examples decide

The program is the easy part. The quality of the result depends almost entirely on the examples, so spend your time there.

Read them yourself, at least a few hundred. If ten of them contain a mistake, the model will learn to make this mistake. The examples should be as varied as the questions that will come later. If all the answers are long, the model will never give a short one. And it should also see cases in which the right answer is "I don't know" or a question back to the user.

Keep a part of the examples for testing. Write down before the training how well the original model does, with your best instructions. Afterwards, compare the new one with it, on your task and also on a few general questions, to see whether it has forgotten something. You will often find that the difference is smaller than you had hoped, and then the simpler way is the better one.

::: try
Change the task. The model should answer with the word and a letter s at the end, for example "king: kings". Do you expect it to be easier or harder than capital letters? Does it need as many steps?
---
You might expect it to be easier, because the letters stay the same and only one is added. We tried it, and the difference was small. After 100 steps, 64% of the words were right, and with the capital letters it had been 55%. After 300 steps, both were close to 99%. The hard part is probably the same in both tasks. The model has to learn to look back at the word and to find the letter whose turn it is.

To try it yourself, replace `w.upper()` by `w + "s"` in the function `batch` and in the test. The answers are now one letter longer, so in the function `right` you also have to change `len(w) + 1` to `len(w) + 2`. Otherwise the model is stopped too early, and the test says 0%. And build the model again from the original weights, or it will start with the habit of the first task.
:::

::: quiz
Q. Your chatbot should know the current prices of your products. What do you do?
+ Put the prices into the question each time | Yes. Prices change, and a model that has learned them by heart mixes them up.
- Fine-tune the model on the price list | It would remember some of them, and next month they would all be wrong.
- Train a new model from the beginning | This would cost far more and have the same problem.
Q. What does LoRA train?
+ Two thin matrices whose product is added to the frozen weights | Yes. They have about one percent of the weights.
- Only the last layer | It usually adds corrections to all the layers.
- The whole matrix, but with a very small learning rate | This is full fine-tuning.
Q. Why is the matrix $B$ full of zeros at the beginning?
+ So that the model starts exactly where the original one stopped | Yes. The correction is zero at first and grows during the training.
- Zeros need less memory | They take as much space as all other numbers.
- Because the layer is frozen | The frozen layer is $W$, and $B$ is trained.
Q. Why do we ignore the tokens of the user in the loss?
+ The model should learn to answer and not to ask | Yes. It still reads the question, but it isn't marked for predicting it.
- The user may have made spelling mistakes | This could happen, but it isn't the main reason.
- They aren't given to the model | They are given to the model. Otherwise it couldn't answer.
:::
