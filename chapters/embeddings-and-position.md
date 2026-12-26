---
needs: tokenisation, vectors
---
After the tokeniser has done its work, the sentence is a row of numbers such as 353, 530, 325. These numbers are only names. Token 530 isn't larger or better than token 529, and the two have nothing in common except that they are neighbours in a list. A network can't calculate anything useful with them. So the first thing that a language model does is to exchange each number for a vector.

In this chapter we look at these vectors and at the surprising amount of meaning that is in them. Then we solve the problem that was left over from [[attention]], namely how the model finds out where in the sentence a word stands.

## A table of vectors

The first layer of a language model is a large table. It has one row for each token of the vocabulary, and each row is a vector with, for example, 768 numbers. When token 530 comes in, the layer simply takes row 530. Such a vector is called an ==embedding==, because the word is embedded, or placed, in a space with 768 directions.

At the beginning all the numbers are random. During the training the gradients flow back into the table, and the rows that were used are changed a little. After some time, words that are used in a similar way end up at similar places. Nobody has to arrange this. If "sofa" and "couch" appear in the same kinds of sentences, the network has to give the same predictions after both, and the easiest way to do so is to give them nearly the same vector.

## The company a word keeps

The linguist John Firth wrote in 1957, "You shall know a word by the company it keeps." We can test this without any neural network. We go through the plays of Shakespeare and count for each word which other words stand near it. This gives a huge table of counts. Then we use the singular value decomposition from [[eigenvectors-and-svd]] to squeeze each row into 100 numbers.

```py torch
import re
import numpy as np
from collections import Counter
from urllib.request import urlopen

url = ("https://raw.githubusercontent.com/karpathy/char-rnn/master/"
       "data/tinyshakespeare/input.txt")
words = re.findall(r"[a-z']+", urlopen(url).read().decode().lower())
vocab = [w for w, _ in Counter(words).most_common(3000)]
place = {w: i for i, w in enumerate(vocab)}
ids = [place.get(w, -1) for w in words]

near = np.zeros((3000, 3000))
for k in range(1, 5):                         # up to four words apart
    for a, b in zip(ids, ids[k:]):
        if a >= 0 and b >= 0:
            near[a, b] += 1 / k
            near[b, a] += 1 / k

# how much more often do two words meet than we expect by chance?
expected = np.outer(near.sum(1), near.sum(0)) / near.sum()
score = np.log(np.maximum(near / (expected + 1e-9), 1))
U, S, _ = np.linalg.svd(score)
E = U[:, :100] * np.sqrt(S[:100])
E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9

for w in ["father", "three", "sea", "go", "love"]:
    order = np.argsort(-E @ E[place[w]])
    print(f"{w:7}", [vocab[i] for i in order[1:6]])
```

The program has no dictionary, and nobody has told it that a father has a son. It has only counted which words stand close together, in a single million letters of text. Still it finds that a father has to do with a son and a child, and the sea with salt and roaring water. It also puts "love" close to "hate". This may look like a mistake, but the two words are used in the same places, and this is all that the program can see.

::: fig space
A map of 57 words, made with the vectors of this program. To draw it, the 100 directions had to be squeezed into two, so not all distances are right. Tap on a word to see its closest neighbours among the others.
:::

There is a famous example from 2013. If you take the vector for "king", subtract "man" and add "woman", you land close to "queen". It shows that some directions in this space have a meaning, such as male and female, or singular and plural. It doesn't work as well for all words as people often say, but the basic observation is right.

## Vectors for whole sentences

The table gives each token only one vector. The word "bank" has the same row, whether it is a bank for money or the bank of a river. The meaning in the sentence is added later, by the attention layers. After a few blocks, the two banks have very different vectors.

If we take the vectors at the end of such a network and average them over all the words, we get one vector for the whole sentence. Special models are trained to make these vectors as useful as possible. They are shown pairs of sentences that belong together, such as a question and its answer, and they learn to put the partners close together and all other sentences far away. This is called ==contrastive learning==.

With such a model you can search by meaning. You turn all your documents into vectors once. Then you turn the question into a vector as well, and look for the documents with the largest cosine. A search for "my phone won't turn on" will then find a text about "devices that do not start", although the two have no word in common. This is the basis of [[rag]].

## Where does the word stand?

Attention compares queries with keys, and the place of a word doesn't appear in this calculation. For the model, a sentence would be only a bag of words. We need to add the position somehow.

The first idea is simple. We make a second table, with one vector for each position. The vector for position 1 is added to the first token, the vector for position 2 to the second one, and so on. These vectors are learned as well. We did this in our small transformer, and GPT-2 did it too. Its weak point is that the table has a last row. If it has 1,024 rows, the model can't read token 1,025.

The original transformer used the sine and cosine formula that you translated into code in [[reading-papers]]. It never ends, but it still describes the absolute position. For language, the distance between two words matters much more. Whether an adjective stands directly before its noun is important, and whether this happens at place 17 or at place 517 is not.

## Turning the arrows

Nearly all modern models use another method, which is called ==rotary position embedding==, or RoPE. The idea is beautiful. We don't add anything. We turn the query and the key of each word by an angle, and the angle grows with the position. The word at place 1 is turned by 20 degrees, for example, the word at place 2 by 40 degrees, and so on.

Now remember what the dot product depends on. It depends on the lengths of the two arrows and on the angle between them. If both arrows are turned by the same amount, the angle between them stays the same, and so does the dot product. So if two words move together to another place in the text, nothing changes. Only their distance matters.

::: fig rope
A query and a key that are turned according to their positions. Move both words by the same amount, and look at the dot product.
:::

A real query doesn't have two entries but perhaps 64. We cut it into 32 pairs, and each pair is turned like a small arrow of its own. The first pair turns fast and the last one very slowly, like the hands of a clock. The fast pairs can tell neighbours apart, and the slow ones can tell whether a word is far away.

```py run
import numpy as np

def turn(x, place, base=10000):
    d = len(x)
    speed = base ** (-np.arange(0, d, 2) / d)
    angle = place * speed
    a, b = x[0::2], x[1::2]
    out = np.empty(d)
    out[0::2] = a * np.cos(angle) - b * np.sin(angle)
    out[1::2] = a * np.sin(angle) + b * np.cos(angle)
    return out

rng = np.random.default_rng(0)
q, k = rng.normal(size=64), rng.normal(size=64)
for pq, pk in [(5, 2), (105, 102), (9005, 9002), (5, 4), (105, 104)]:
    print(f"query at {pq:4}, key at {pk:4}: {turn(q, pq) @ turn(k, pk):.4f}")
```

The first three lines have the same distance of 3, and they give the same result, no matter where in the text the words stand. The last two have a distance of 1 and give another one.

The turning is done in every attention layer, for the queries and keys only. The values stay as they are, because they are the content and not the question. No weights are needed for it.

## Reading further than in the training

If a model was trained with texts of 8,000 tokens, what happens when you give it 20,000? The formula has no end, so it can be calculated. But the slow pairs now reach angles that the model has never seen, and the quality drops quickly.

The usual remedy is to slow the clock down. If all the hands turn at a third of their speed, position 24,000 looks like position 8,000 did before. After this change the model needs a little more training on long texts, and then it can use the larger range. In this way, models that were first trained on short texts have learned to read whole books. But being able to read a long text doesn't mean that the model uses all of it equally well. Many models are better at finding things near the beginning and the end than in the middle, and you should test this for your own task.

::: try
Change `base` from 10000 to 100 in the function `turn`, and calculate the dot product for the positions 0 and 1, 0 and 10, 0 and 100, 0 and 1000. What happens to the slowest pair of numbers? Why would a small base be bad for long texts?
---
```py run
for base in (10000, 100):
    slow = base ** (-62 / 64)
    print(f"base {base:5}: the slowest pair needs",
          f"{2 * np.pi / slow:,.0f} places for a full turn")
```

With a base of 100, even the slowest hand has gone all the way round after a few hundred places. Then two very different distances look the same to all the pairs together, or at least hard to tell apart. Models for long texts use an even larger base, for example 500,000.
:::

::: quiz
Q. Why do "sofa" and "couch" get similar vectors?
+ They appear in similar sentences, so the model has to make similar predictions for both | Yes. Nobody tells it that they mean the same.
- They have a similar number in the vocabulary | The numbers are only names and have no meaning.
- Somebody has entered the similar words by hand | The vectors are learned from the text alone.
Q. What does the embedding layer do with token 530?
+ It takes row 530 of a table with learned vectors | Yes. It is only a lookup.
- It multiplies the number 530 by a weight | Then token 530 would be nearly the same as token 529, which makes no sense.
- It spells out the letters of the token | The layer doesn't know any letters.
Q. Two words are at the places 5 and 2, and later the same words are at the places 105 and 102. What happens to their dot product with RoPE?
+ It stays the same | Yes. Both arrows are turned by the same additional angle.
- It becomes 100 times larger | Turning an arrow doesn't change its length.
- It becomes smaller because the words are further back | Only the distance between the two words counts.
Q. The word "bank" has only one row in the table. How can a model tell the two meanings apart?
+ The attention layers add information from the other words of the sentence | Yes. After a few blocks the vectors are different.
- It can't | It can do this very well, but not in the first layer.
- There are two rows, one for each meaning | The tokeniser doesn't know anything about meanings, so there is only one.
:::
