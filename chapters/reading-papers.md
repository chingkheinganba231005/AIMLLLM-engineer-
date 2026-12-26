---
needs: debugging-training, hypothesis-tests
---
New ideas in this field appear first in research papers. It can take a year until a good explanation is written for everybody else, and in that year a lot has already changed. So sooner or later every engineer has to read papers. Many job descriptions even say that you should be able to "implement ideas from recent papers".

At first a paper looks as if it was written in a foreign language. This is normal, and it isn't a sign that you aren't clever enough. Papers are written for a few hundred experts who already know the background, and the authors have only eight or nine pages. With a good method you can still get a lot out of them, and each one makes the next one easier.

## How a paper is built

Nearly all papers have the same parts in the same order. You shouldn't read them in this order.

::: fig page
The parts of a typical paper. Tap on a part to see what it is good for.
:::

Read a paper in three rounds. After each round you decide whether the next one is worth it, and most of the time the answer is no.

The first round takes ten minutes. Read the title, the summary at the top, which is called the ==abstract==, then the pictures with their captions, and the last paragraph. Afterwards you should be able to say in one or two sentences what is new and how much better it is.

The second round takes about an hour. Read everything except the proofs and the details. When you don't understand something, put a mark there and go on. At the end, close the paper and explain the idea to somebody else, or to an empty page. What you can't explain, you haven't understood yet.

The third round can take days. Now you want to know everything, because you want to build it. You go through each formula, you read the appendix, and you look at the code of the authors, if there is any.

## Reading a formula

Let us take a real example from the paper about the transformer, "Attention Is All You Need". It says that the position of a word is described by these numbers:

$$PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right) \qquad PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)$$

Don't stare at it as a whole. Go through these questions one by one.

1. What does each letter mean? $pos$ is the place of the word, $i$ counts through the entries of the vector, and $d$ is the length of the vector. If a letter isn't explained near the formula, look a page further up.
2. What is the shape of the result? For each place there is one vector with $d$ numbers, so for 50 places we get a table with 50 rows and $d$ columns.
3. What comes out for small numbers? For $pos = 0$ all the sines are 0 and all the cosines are 1.
4. What happens at the edges? For small $i$ the divisor is close to 1, and the sine changes quickly from word to word. For large $i$ it is close to 10,000, and the sine changes very slowly.

Then write it as code, first in the slowest and clearest way.

```py run
import numpy as np

def positions(places, d):
    table = np.zeros((places, d))
    for pos in range(places):
        for i in range(d // 2):
            angle = pos / 10000 ** (2 * i / d)
            table[pos, 2 * i] = np.sin(angle)
            table[pos, 2 * i + 1] = np.cos(angle)
    return table

print(positions(4, 6).round(3))
```

Now you can see what the formula does. The first two columns change quickly, and the last ones hardly change at all. It is like the hands of a clock, where one hand shows the seconds, one the minutes and one the hours. Together they describe every moment in a unique way. The formula didn't tell you this, but the numbers did.

## Doubting politely

Authors want to show their idea in a good light. This isn't dishonest, but you should read the results with a few questions in mind.

- With what is it compared? A new method always wins against an old one that nobody has tuned. Did they spend as much care on the old method as on their own?
- How large is the difference compared with the noise? If the new method has 76.4 and the old one 76.1, and there is only one run of each, this says very little. Look for the mean and the spread over several random seeds.
- Which part of it helps? Many papers change four things at once. A good paper has an ==ablation study==, where the parts are removed one after another, to show how much each one matters.
- Does it cost more? A method that is 1% better and needs four times the time is not always progress.

## Testing a claim yourself

The best way to understand a paper is to repeat a small part of it. This is called ==reproducing== the result. You rarely need the full experiment. Choose the smallest claim that carries the idea, and test it on something that runs in a few minutes.

As an example, take label smoothing, which you know from [[healthy-training]]. It is said that it makes a network less sure of itself, without making it worse. Let us test this on the small digits, with five different seeds.

```py torch
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
X, y = torch.tensor(X / 16, dtype=torch.float32), torch.tensor(y)

def run(smooth, seed):
    a, b, c, d = train_test_split(X, y, random_state=seed)
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(800):
        i = torch.randint(0, len(a), (64,))
        loss = F.cross_entropy(model(a[i]), c[i], label_smoothing=smooth)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        p = model(b).softmax(dim=1)
    return (p.argmax(1) == d).float().mean(), p.max(dim=1).values.mean()

for smooth in (0.0, 0.1):
    right, sure = torch.tensor([run(smooth, s) for s in range(5)]).T
    print(f"smoothing {smooth}:  right {right.mean():.3f} ± {right.std():.3f}",
          f"  sure of itself {sure.mean():.3f} ± {sure.std():.3f}")
```

The first pair of numbers says how often the answer is right, with the spread over the five seeds. The second pair is the probability that the network gives to its own answer. You can judge the claim for yourself now. The difference in the second pair is many times larger than its spread, so it is certainly real. With the first pair we have to be careful. The network with smoothing was a little better here, but the difference is about as large as the spread. So from five runs we can only say that it didn't get worse, which is what the claim promised.

When you try to reproduce a larger result, go in small steps. First make sure that the size of your model agrees with the number of parameters in the paper. Then compare the loss at the start and after a few hundred steps, if the authors show it. If your final number is different, look into the appendix and the code of the authors. The missing detail is often something that they mention only in half a sentence, such as the warm-up, the way the data was cleaned, or an average over the last weights.

If you don't get the same result at all, this is also worth something. Write down what you tried. Employers like to see such a project, since it shows that you can work with care and tell the truth about a result.

## Where to start

New papers are published on [arXiv](https://arxiv.org), where everybody can read them for free. Every day there are hundreds of new ones, and nobody reads them all. Wait until several people whose judgement you trust are talking about the same paper.

It is better to start with the ones that have stood the test of time. You have now learned enough to read all of these, and each of them belongs to a chapter of this book.

| Paper | What it brought |
|---|---|
| [Adam](https://arxiv.org/abs/1412.6980), 2014 | the optimiser from [[optimisers]] |
| [ResNet](https://arxiv.org/abs/1512.03385), 2015 | shortcuts, see [[healthy-training]] |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017 | the [[transformer]] |
| [BERT](https://arxiv.org/abs/1810.04805), 2018 | encoders that learn from hidden words |
| [GPT-3](https://arxiv.org/abs/2005.14165), 2020 | what happens when you make it very large |
| [DDPM](https://arxiv.org/abs/2006.11239), 2020 | [[diffusion]] |
| [LoRA](https://arxiv.org/abs/2106.09685), 2021 | cheap [[fine-tuning]] |
| [Chinchilla](https://arxiv.org/abs/2203.15556), 2022 | how much data a model needs, see [[scaling-laws]] |

Begin with ResNet. It is clearly written, the idea is simple, and you know it already.

::: try
Take the paper on residual networks from the table and give yourself exactly ten minutes for the first round. Then close it and write down three sentences, one about the problem, one about the idea and one about the result.
---
Your sentences might look like this. When networks get deeper, they become worse even on the training data, so the reason can't be overfitting. The authors let the layers learn only the difference from their input, and add the input again through a shortcut. In this way they trained networks with up to 152 layers on ImageNet and won the competition of 2015.

If you wrote something close to this, you have understood the paper well enough to decide whether you want to read more.
:::

::: quiz
Q. What do you read in the first ten minutes?
+ The title, the abstract, the pictures and the end | Yes. After that you decide whether the paper is worth an hour.
- Everything from the beginning, until the time is over | You would get stuck in the introduction and never see the result.
- The proofs, because they contain the real content | They come last, and most readers never need them.
Q. A new method reaches 81.3% and the old one 81.0%, with one run each. What do you conclude?
+ Not much, because the difference may be noise | Yes. You need several runs to know how much the results vary by chance.
- The new method is better | It could be, but one run each doesn't show it.
- The old method is better, because it is simpler | The numbers don't say this either.
Q. What is an ablation study for?
+ It shows how much each part of a method contributes | Yes. The parts are removed one by one.
- It shows how fast the method is | This would be a benchmark.
- It repeats the experiment with other random numbers | This is useful too, but it answers a different question.
Q. You want to understand a formula. What helps most?
+ Write down the shapes, put in small numbers and turn it into code | Yes. The numbers often show an idea that the formula hides.
- Read it again until it becomes clear | Reading alone rarely helps when the symbols are strange.
- Learn it by heart | You would know the symbols, but not what they do.
:::
