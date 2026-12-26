---
needs: transformer, cnn, distributions
---
We can teach a network to look at a photo and say "cat". But how can a network go the other way, from the word "cat" to a photo that nobody has ever taken? This is a much harder question, because there isn't one right answer. There are endlessly many photos of cats, and the network has to pick one of them, with every hair in a sensible place.

The programs that make pictures from your words work with a surprising trick. They learn to clean dirty pictures. In this chapter you will see why this is enough.

## Squeezing a picture

First we need an older idea, which will be useful later. An ==autoencoder== is made of two networks. The first one, the encoder, squeezes a picture into a short list of numbers. The second one, the decoder, tries to build the picture again from this list. The loss measures how different the copy is from the original. Because the list in the middle is short, the network can't just copy the pixels. It has to find a good short description of the picture. We met the same thought in [[pca]], only with straight lines.

The short description is called the ==latent== of the picture, from a Latin word for "hidden".

Could we make new pictures by putting random numbers into the decoder? With an ordinary autoencoder this gives rubbish, because the decoder only knows the lists that belong to real pictures, and a random list is far away from all of them. A ==variational autoencoder==, or VAE, repairs this. It adds a second part to the loss, which pushes the lists of all pictures together, so that they fill the space like a normal distribution without any holes. Then a random point has a good chance of meaning something. The pictures that you get in this way are new, but they tend to be blurry.

## Destroying is easy

Let a drop of ink fall into a glass of water. At first you see a clear shape. After a minute it has spread into fine threads, and after an hour the water is evenly grey. This process is called diffusion, and it gave the method its name.

We do the same with a picture. In every step we make it a tiny bit paler and add a little random noise. After a thousand such steps nothing is left of the picture, and only noise remains.

::: fig noise
A small picture that slowly disappears in noise.
:::

We don't have to go through all the steps one by one. A sum of many small normal noises is again a normal noise, so we can jump directly to step $t$.

$$\mathbf{x}_t = a_t\, \mathbf{x}_0 + b_t\, \boldsymbol{\epsilon}$$

Here $\mathbf{x}_0$ is the clean picture and $\boldsymbol{\epsilon}$ is a picture full of random numbers from a normal distribution. The number $a_t$ goes from 1 to 0, and $b_t$ goes from 0 to 1. They are chosen so that $a_t^2 + b_t^2 = 1$, and then the size of the numbers stays about the same all the time.

## Learning to clean

Now comes the learning. We take a clean picture from our collection, pick a random step $t$, and mix in the noise. Then we show the network the dirty picture together with the number $t$, and we ask it what the noise was. We know the answer, because we have made the noise ourselves. The loss is the mean squared error between the noise that it guessed and the real one.

That is the whole training. There is no complicated balance between networks and no second player. The network gets endlessly many exercises, because every picture can be mixed with new noise every time.

If the network can tell us what the noise is, we can subtract it and get the clean picture. For a picture with only a little noise this works very well. But if we start from pure noise and ask for the clean picture in one single step, the network has no idea which picture we mean. It gives the average of everything that is possible, and that is a grey fog. So we take only a small part of the way, and ask again. After the first steps, a vague shape has formed, and now the question is a little easier. Step by step the picture gets clearer, and the network commits itself to one of the many possibilities.

::: fig denoise
From noise to a shape. Each point starts at a random place, and in every step it moves a small part of the way towards the place where clean points usually are. The shape is so simple that we can calculate the best answer here without a network.
:::

## A model that you can train

A real picture model needs many graphics cards. But the method works in the same way for points in a plane, where each "picture" has just two numbers. Our clean data are points on a spiral.

```py torch
import torch
from torch import nn

def spiral(n):
    r = torch.rand(n) ** 0.5
    angle = r * 9
    points = torch.stack([r * angle.cos(), r * angle.sin()], dim=1) * 1.7
    return points + 0.02 * torch.randn(n, 2)

steps = 200
t = torch.linspace(0, 1, steps + 1)
a = torch.cos(t * torch.pi / 2)              # from 1 down to 0
b = torch.sin(t * torch.pi / 2)              # from 0 up to 1

class Cleaner(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 + 16, 256), nn.GELU(),
                                 nn.Linear(256, 256), nn.GELU(),
                                 nn.Linear(256, 256), nn.GELU(),
                                 nn.Linear(256, 2))

    def forward(self, x, k):                 # k: the number of the step
        f = 2.0 ** torch.arange(8) * t[k][:, None]
        return self.net(torch.cat([x, f.sin(), f.cos()], dim=1))

torch.manual_seed(0)
model = Cleaner()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
rate = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 6000)
for i in range(1, 6001):
    x0 = spiral(512)
    k = torch.randint(1, steps + 1, (512,))
    noise = torch.randn(512, 2)
    dirty = a[k][:, None] * x0 + b[k][:, None] * noise
    loss = ((model(dirty, k) - noise) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step(); rate.step()
    if i in (1, 1000, 6000):
        print(f"step {i:4}  loss {loss.item():.3f}")
```

The loss never gets close to zero, and it can't, because nobody can guess random noise perfectly. For a diffusion model the loss doesn't tell you much about the quality. You have to look at the results.

Now we go backward. We start with pure noise. In each step the network guesses the noise, we calculate what the clean point would be, and then we mix the two again, but with a little less noise than before.

```py torch
@torch.no_grad()
def sample(n, every=1):
    x = torch.randn(n, 2)
    ks = list(range(steps - 1, 0, -every)) + [0]
    for now, then in zip(ks[:-1], ks[1:]):
        noise = model(x, torch.full((n,), now))
        clean = (x - b[now] * noise) / a[now]
        x = a[then] * clean + b[then] * noise
    return x

real = spiral(4000)
def distance(x):
    return torch.cdist(x, real).min(dim=1).values.mean().item()

torch.manual_seed(1)
print(f"pure noise      {distance(torch.randn(2000, 2)):.3f}")
print(f"after cleaning  {distance(sample(2000)):.3f}")
print(f"real points     {distance(spiral(2000)):.3f}")
```

The number is the mean distance to the nearest real point. The new points lie very close to the spiral, though not quite as close as fresh real ones. And none of them is a copy of a point that we had before.

## Telling it what to draw

So far the model draws whatever it likes. To steer it, we give it the description as an additional input during the training. The text goes through a language model that turns each word into a vector, and the picture network looks at these vectors with the cross-attention from [[attention]].

In practice the model follows the text only loosely, so people use a trick that is called ==guidance==. At each step the network is asked twice, once with the text and once without. The difference between the two answers shows what the text changes. Then we go further in this direction than the network suggested.

$$\boldsymbol{\epsilon} = \boldsymbol{\epsilon}_{\text{without}} + s \cdot (\boldsymbol{\epsilon}_{\text{with}} - \boldsymbol{\epsilon}_{\text{without}})$$

::: fig guide
The two answers of the network, and the direction that is really used.
:::

With $s = 1$ you get the ordinary answer. Values between 3 and 8 are common. If $s$ is too large, the pictures become garish and look all the same.

## Saving work

A picture with 512 by 512 pixels in three colours has 786,432 numbers. To clean all of them many times is expensive. The autoencoder from the beginning helps us here. We squeeze every picture first, for example to 64 by 64 places with 4 numbers each. That makes 16,384 numbers, which is 48 times less. The diffusion happens only in this small space, and at the end the decoder turns the clean latent into a picture. This is called ==latent diffusion==, and Stable Diffusion made it popular in 2022.

The network that does the cleaning was a convolutional network in the first years, with a special shape called U-Net. Newer systems use a transformer that reads the latent in small squares, as in the last chapter.

The second way to save work is to use fewer steps. The first models needed a thousand. Better methods get good results with 20 to 50, and with a special training that we will meet in [[distillation]], even four steps or a single one can be enough. Many newer models are trained with a variation called ==flow matching==. There, noise and picture are connected by a straight line, and the network learns in which direction to move along it. Straight paths need fewer steps than curved ones.

::: try
Use fewer steps when you make new points. The function `sample` has the parameter `every`. With `every=20` it takes only ten steps. How many steps do you need for a good result?
---
```py torch
for every in (1, 5, 20, 50, 100):
    torch.manual_seed(1)
    n = len(range(steps - 1, 0, -every))
    print(f"{n:3} steps  distance {distance(sample(2000, every)):.3f}")
```

With about 40 steps the result is nearly as good as with 199. With only a few steps the points miss the spiral, because each step is a rough guess and there are no later steps that could correct it.
:::

::: quiz
Q. What does the network in a diffusion model learn to do?
+ To say which noise was added to a picture | Yes. If you know the noise, you know the clean picture as well.
- To add noise to a picture | This needs no network. We do it with random numbers.
- To decide whether a picture is real | This is the job of the second network in a different method, the GAN, where a forger and a detective train each other.
Q. Why isn't one single step enough to get from pure noise to a picture?
+ Many pictures fit the same noise, and the network would answer with their average | Yes. By taking small steps, the picture can slowly decide what it wants to become.
- The network can only change a few pixels in each step | It changes all the pixels in every step.
- The computer would run out of memory | One step needs less work than many.
Q. What happens if the guidance is much too strong?
+ The pictures look exaggerated and resemble each other | Yes. The text is followed too strictly, and the variety is lost.
- The text is ignored | This happens when the guidance is weak.
- The picture stays full of noise | The noise is removed in any case.
Q. What is the advantage of working with latents?
+ There are far fewer numbers to clean in each step | Yes. The decoder builds the full picture at the end.
- The pictures become sharper than the original photos | The autoencoder loses a little detail, and it doesn't add any.
- You don't need any training data | You need the data for both the autoencoder and the diffusion.
:::
