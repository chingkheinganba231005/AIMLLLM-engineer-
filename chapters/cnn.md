---
needs: healthy-training, matrices
---
A photo from a phone has about twelve million pixels, and each pixel has three numbers, for red, green and blue. Suppose we make it much smaller, to 224 by 224 pixels, which is a common size for neural networks. That still makes 150,528 numbers. If we connected all of them to a hidden layer with only 1,000 neurons, we would need 150 million weights for this one layer.

There is a second problem, and it is worse. Such a network has to learn everything again for each place in the picture. If all the cats in the training photos sit on the left, the weights on the right side have never seen a cat. We know that a cat is a cat wherever it sits. A ==convolutional network== has this knowledge built in, and this is why it needs far fewer weights and far less data.

## A small window that slides

The main idea is a small grid of weights, usually 3 by 3, which is called a ==kernel== or a ==filter==. We lay it on the top left corner of the picture. Each of the nine weights is multiplied by the pixel under it, and the nine products are added up. This gives one number. Then we move the window one pixel to the right and do the same again, until we have gone over the whole picture. The results form a new picture, which is called a ==feature map==. This operation is a ==convolution==.

::: fig conv
On the left is the picture, and on the right is the result. A filled square counts as 1 and an empty one as 0. Tap anywhere on the picture to move the window, and choose a different kernel.
:::

If you look at the results, you see what a kernel does. It gives a large number where the picture looks like the kernel itself, because it is a dot product, and you know from [[vectors]] that a dot product measures how well two things match. A kernel with positive numbers on the left and negative numbers on the right reacts to places where the pixels are large on the left and small on the right, and that is a vertical edge.

In the old days, people designed such kernels by hand. In a convolutional network the nine numbers are weights, and they are learned like all others.

```py run
import numpy as np

picture = np.zeros((6, 6))
picture[:, :3] = 1                    # ones on the left side
kernel = np.array([[1, 0, -1],
                   [1, 0, -1],
                   [1, 0, -1]])

out = np.zeros((4, 4))
for i in range(4):
    for j in range(4):
        out[i, j] = (picture[i:i+3, j:j+3] * kernel).sum()
print(out)
```

The two middle columns are 3, because there the window lies across the edge. Everywhere else the window sees only ones or only zeros, so the positive and the negative weights cancel out and the result is 0.

The same nine weights are used at every place in the picture. This is called ==weight sharing==. It saves an enormous number of weights, and it means that an edge which was learned on the left is recognised on the right as well.

## Edges, steps and sizes

When a 3 by 3 window slides over a 6 by 6 picture, it fits into only 4 by 4 positions. So each layer would make the picture a little smaller. To avoid this, we can put a border of zeros around the picture. This is called ==padding==.

We can also move the window by two pixels at a time, and then the result has only half the width and half the height. The size of the step is called the ==stride==. If the picture is $n$ pixels wide, the kernel $k$, the padding $p$ and the stride $s$, the width of the result is

$$\left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1$$

The strange brackets mean that we round down. For $n = 224$, $k = 3$, $p = 1$ and $s = 2$ you get 112.

## Many filters at once

One filter finds one thing. So a layer has many filters, for example 64, and each of them makes its own feature map. We say that the output has 64 ==channels==. The photo at the beginning has three channels, one for each colour.

A filter in the second layer looks at all the channels of the first layer at the same time. If there are 64 of them, the filter is a block of 3 × 3 × 64 numbers. In this way it can put simple things together. If one channel says "a vertical edge here" and another says "a horizontal edge here", a filter can combine them and find a corner.

How many weights does a layer have? With $c$ channels coming in and $d$ channels going out, and a 3 by 3 kernel, there are $9 \cdot c \cdot d$ weights and $d$ bias terms. For 64 and 128 this is 73,856. The size of the photo doesn't matter at all, and compared with the 150 million from the beginning, it is almost nothing.

## Looking at larger and larger parts

A single 3 by 3 window sees very little. But a window in the second layer looks at 3 by 3 results of the first layer, and each of those has seen 3 by 3 pixels. So together it has seen 5 by 5 pixels. With each layer the region grows, and it is called the ==receptive field==.

::: fig field
The part of the picture that one number in the last layer depends on.
:::

If we also make the picture smaller from time to time, the region grows much faster. For this we use a stride of 2, or a ==pooling== layer. Max pooling takes blocks of 2 by 2 numbers and keeps only the largest one. It answers the question whether the feature was found anywhere in this small area, and it forgets the exact position.

So a typical network for photos looks like this. At the beginning there is a large picture with few channels, which describe edges and colours. Then the picture gets smaller and the number of channels grows. In the middle the channels describe textures and simple shapes. At the end the picture is perhaps 7 by 7, with 512 channels that react to things like eyes, wheels or letters. Finally we take the mean over all places, and one ordinary layer gives the scores for the classes. Nobody tells the network to work in this order. It comes out by itself, because each layer can only build on what the layer before has found.

## Does it really help?

We can test the claim from the beginning. We train two networks on the handwritten digits. One is an ordinary network, and the other one is convolutional and has fewer weights. Then we test both of them on digits that have been moved by one pixel.

```py torch
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
X = torch.tensor(X / 16, dtype=torch.float32).reshape(-1, 1, 8, 8)
y = torch.tensor(y)
a, b, c, d = train_test_split(X, y, test_size=0.3, random_state=0)

ordinary = nn.Sequential(nn.Flatten(), nn.Linear(64, 128), nn.ReLU(),
                         nn.Linear(128, 10))
convolutional = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(32, 16, 1), nn.ReLU(),
    nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(64, 10))

def accuracy(model, x, t):
    with torch.no_grad():
        return (model(x).argmax(1) == t).float().mean().item()

for name, model in [("ordinary", ordinary), ("convolutional", convolutional)]:
    torch.manual_seed(0)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(1500):
        i = torch.randint(0, len(a), (64,))
        loss = nn.functional.cross_entropy(model(a[i]), c[i])
        opt.zero_grad(); loss.backward(); opt.step()
    moved = torch.roll(b, shifts=1, dims=3)
    print(f"{name:14}", sum(p.numel() for p in model.parameters()),
          f"weights  normal {accuracy(model, b, d):.3f}",
          f" moved {accuracy(model, moved, d):.3f}")
```

On the normal digits both of them are good. When the digits move by a single pixel, the ordinary network gets much worse, while the convolutional one suffers far less. It isn't perfect either, since the last layer still knows roughly where things are.

## You don't have to start from zero

To train a good network for photos from the beginning, you need hundreds of thousands of examples. Most people have a few hundred. The way out is ==transfer learning==. You take a network that somebody has already trained on a huge collection, such as the 1.2 million photos of ImageNet. Its first layers know edges, textures and shapes, and these are useful for almost every picture. You throw away only the last layer, put a new one in its place for your own classes, and train it with your few photos.

```py
import torchvision

model = torchvision.models.resnet50(weights="DEFAULT")
for p in model.parameters():
    p.requires_grad = False                  # keep the old weights
model.fc = nn.Linear(model.fc.in_features, 5)  # five kinds of leaves
```

First you train only the new layer. If you have enough data, you can then unfreeze the rest and continue with a very small learning rate. This works surprisingly well with a few hundred photos, and it is how most real projects with pictures are done.

You have to prepare your photos in the same way as it was done for the original network, with the same size and the same mean and spread of the colours. If you forget this, nothing crashes, but the results are poor.

## Where they are used

Convolutions work wherever the neighbourhood matters. In photos, neighbouring pixels belong together. In sound, neighbouring moments do, and there the window slides along the time.

Besides saying what is in a picture, such networks can draw boxes around all the objects in it, which is called object detection. They can also give a class to every single pixel, which is called segmentation and is used to mark a tumour in an X-ray or the road in front of a car.

Since about 2021, transformers have been used for pictures as well, and with enough data they are often better. We will meet them in [[transformer]]. But convolutions are still the first choice when the data is small, or when the model has to run on a phone or a camera.

::: try
A layer `nn.Conv2d(3, 32, 5, padding=2, stride=2)` gets a photo with 3 channels and 64 by 64 pixels. What is the shape of the output, and how many parameters does the layer have? Work it out on paper, then check it.
---
The width is $\lfloor (64 + 4 - 5) / 2 \rfloor + 1 = 31 + 1 = 32$. The kernel has $5 \cdot 5 \cdot 3 = 75$ weights and one bias, and there are 32 of them, which makes $76 \cdot 32 = 2432$.

```py torch
layer = nn.Conv2d(3, 32, 5, padding=2, stride=2)
print(layer(torch.zeros(1, 3, 64, 64)).shape)
print(sum(p.numel() for p in layer.parameters()))
```
:::

::: quiz
Q. Why does a convolutional layer need so few weights?
+ The same small kernel is used at every place in the picture | Yes. The number of weights doesn't depend on the size of the picture.
- It looks only at the most important pixels | It looks at all of them, one window after the other.
- It works with small pictures only | It works with any size, always with the same weights.
Q. When does a filter give a large number?
+ When the part of the picture under the window looks like the filter | Yes. It is a dot product, so it measures how well the two match.
- When the pixels under the window are all bright | For a filter with positive and negative weights, a bright area without any edge gives about zero.
- When the window is in the middle of the picture | The place doesn't matter.
Q. What does max pooling with 2 by 2 blocks do to a feature map of 32 by 32?
+ It becomes 16 by 16, and of every four neighbours the largest is kept | Yes. It has no weights that would have to be learned.
- It becomes 30 by 30 | This is what a 3 by 3 kernel without padding does.
- It stays the same, but small numbers become zero | This sounds more like a ReLU.
Q. You have 400 photos of five plant diseases. What do you do?
+ Take a network that was trained on a large collection of photos, and replace the last layer | Yes. The early layers can already see edges and textures, and they are useful for leaves too.
- Train a large network from zero | With 400 photos it would only learn them by heart.
- Use a network without convolutions, because there is so little data | It would need more data and not less.
:::
