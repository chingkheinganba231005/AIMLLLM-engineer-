---
needs: tokenisation, stacks-queues-hashing
---
A large language model reads about 15 trillion tokens before it is finished. How much is that? A person who reads for two hours every day, from childhood to old age, gets through roughly one billion tokens. So the model reads as much as fifteen thousand people in their whole lives.

The people who build such models will tell you that the choice of this text matters more than anything they do with the network. Two teams can use the same transformer, and the one with the better text will have the better model. Yet this part of the work is the least visible, and few people talk about it. In this chapter we look at where the text comes from, and at how a mountain of rubbish is turned into something worth reading.

## Where it comes from

The largest source is the open internet. An organisation called Common Crawl has been collecting web pages since 2008 and gives them away for free. Every month or two a program follows links from page to page and stores a few billion of them.

To this people add collections that are smaller and better, such as Wikipedia, scientific papers, books, and program code from GitHub. Code turned out to be useful even for models that aren't meant for programming, probably because it is full of long, exact chains of reasoning.

## What a web page really looks like

If you open a page in the browser, you see an article. If you look at the file, you find the article somewhere between menus, advertisements, cookie notices, lists of related pages, and a lot of program code. The first step is to pull out the real text. This is harder than it sounds, because every page is built differently, and good programs for it have been improved for many years.

After that, the text goes through a row of sieves.

::: fig sieve
Eight pages on their way through the sieves. Press Next and see what is thrown away.
:::

At the end, very little remains. The makers of one large collection, called RefinedWeb, reported that they threw away nearly 90% of the pages.

## Simple rules

The first sieve is a set of rules that are cheap to check. A page with fewer than a few dozen words isn't worth keeping. A normal text has words of about five letters on average, it has sentences that end with a full stop, and it doesn't use the same words again and again.

```py run
import re

pages = {
    "volcano": "A volcano forms where hot rock rises from deep below. "
               "The pressure grows until the ground breaks open.",
    "menu": "Home Login Cart Help Contact Sitemap Privacy Terms Jobs",
    "shoes": "Buy cheap shoes! Cheap shoes! Best cheap shoes! Buy cheap "
             "shoes now! Cheap shoes! Cheap shoes!",
    "table": "12.4 88 17.1 90 3.3 71 12.0 65 8.8 14 6.1 90 4.4 12",
}

def problem(text):
    words = re.findall(r"[a-zA-Z']+", text.lower())
    if len(words) < 8:
        return "too few words"
    if len(set(words)) / len(words) < 0.4:
        return "says the same thing again and again"
    if not re.search(r"[.!?]", text):
        return "no sentences"
    return None

for name, text in pages.items():
    print(f"{name:8}", problem(text) or "keep")
```

These rules look naive, and they are. But on billions of pages they remove most of the rubbish at almost no cost, and the expensive methods only have to look at the rest.

## The same text a thousand times

The internet repeats itself. A news story is copied by a hundred newspapers, a licence text appears in a million projects, and many pages exist in ten slightly different versions. If the model reads the same text a thousand times, it learns it by heart, and it wastes time that it could spend on something new. Experiments have shown that removing duplicates makes models better.

Exact copies are easy to find with a hash, as you know from [[stacks-queues-hashing]]. But most copies aren't exact. One word is changed, or a date is added, and the hash is completely different. How do we find texts that are nearly the same?

First we need a measure. We cut each text into all its groups of three neighbouring words. Then we compare the two sets. We count how many groups they have in common, and divide by the number of all the different groups. This is called the ==Jaccard similarity==. It is 1 for equal texts and 0 for texts without any common group.

::: fig near
Change one of the two texts and watch the similarity. The second number is only an estimate, but it needs no comparison of the full texts.
:::

With a billion documents, there are about 500 million billion pairs. We can't compare them all. A lovely trick called ==MinHash== helps. Take a hash function, calculate the hash of every group of words in the text, and keep only the smallest value. Now do the same for the other text. The probability that both have the same smallest value is exactly their Jaccard similarity.

Why is this so? Throw all the groups of both texts into one pot. The hash function gives each of them a random number, and one of them gets the smallest number of all. If this winner is a group that both texts contain, then the two smallest values agree. If not, they differ. And the chance that the winner is a common group is just the share of common groups in the pot.

One hash function gives only a yes or a no. So we use 128 different ones, and the share of agreements is a good estimate.

```py run
import hashlib

def groups(text, n=3):
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i+n]) for i in range(len(w) - n + 1)}

def fingerprint(text, count=128):
    return [min(int(hashlib.md5(f"{k} {g}".encode()).hexdigest()[:12], 16)
                for g in groups(text)) for k in range(count)]

a = ("The minister opened the new bridge over the Imphal river on Monday "
     "and thanked the workers for their patience during the long rains.")
b = a.replace("Monday", "Tuesday")
c = pages["volcano"]

for name, other in [("one word changed", b), ("another text", c)]:
    A, B = groups(a), groups(other)
    fa, fb = fingerprint(a), fingerprint(other)
    print(f"{name:17} exact {len(A & B) / len(A | B):.2f}",
          f"  estimate {sum(x == y for x, y in zip(fa, fb)) / 128:.2f}")
```

So each document, however long, is reduced to a fingerprint of 128 numbers. To avoid comparing all pairs, the fingerprint is cut into bands of a few numbers. Each band is used as the key of a hash table, and only the documents that land in the same bucket at least once are compared.

## Good text and bad text

After the rules and the duplicates, a lot of dull text is still left. The next sieve is a small model that gives each page a mark. To train it, you need examples of good text. Some teams take Wikipedia and pages that Wikipedia links to. Others ask a large language model to judge a few hundred thousand pages, with a question such as "how useful is this page for teaching?", and train a small and fast model to imitate these judgements.

This step makes a big difference, and it also decides who will be heard. If the examples of good text are all written in one style, then dialects, everyday language and the texts of small communities get bad marks and disappear. So the people who choose the sieve choose what the model will know about the world.

## Private things and test questions

Pages contain addresses, telephone numbers and other private data. These should be removed or replaced by a placeholder. No sieve finds all of them, and this is one of the reasons why models are tested for whether they give away private information.

There is one more kind of text that has to go. The quality of models is measured with collections of questions, and these collections are on the internet too, together with the answers. If the model has read them, it gets wonderful marks and hasn't learned anything. This is called ==contamination==. It is the leakage from [[features-and-leakage]], on a very large scale. So people search the training text for long groups of words that also appear in the test questions, and throw these pages away. When you read about a fantastic result, always ask whether this was done.

## The mixture

How much of each source should the model read? A typical mixture has much web text, some code, some mathematics, some scientific papers, and texts in many languages. Good but small sources are read several times. To find a good mixture, teams train many small models with different ones, and compare them.

For languages with little text, such as Manipuri, this question is hard. If the model reads everything once, a small language is a drop in the ocean. If it reads the few texts a hundred times, it learns them by heart. To get around this, teams add translated texts and texts in neighbouring languages, and they collect new material together with the people who speak the language.

Some of the text today is written by other language models. This can be useful, for example to get many clean exercises in mathematics. But if models read mostly what models have written, the rare and surprising things get lost, and the text becomes poorer from one generation to the next.

There is also the question of what one is allowed to use. Books and articles belong to somebody. Many websites say in a file called `robots.txt` that they don't want to be collected. Authors and newspapers have gone to court, the laws differ from country to country, and they are still changing. If you collect data for a real product, talk to a lawyer before you start and not afterwards.

## How it is stored

At the end, all documents are turned into tokens once, joined into very long rows, and written into files. A special token marks the end of each document. During the training, each graphics card only has to read the next piece of such a file. The numbers of the tokens fit into two or four bytes, so 15 trillion tokens take about 60 terabytes with four bytes each.

```py
import numpy as np

tokens = np.memmap("part-0001.bin", dtype=np.uint32, mode="r")
start = np.random.randint(0, len(tokens) - 4097)
piece = tokens[start : start + 4097]     # 4096 exercises
```

The function `memmap` treats a file as if it were an array in memory, but it reads only the parts that you really use. In this way a program can work with files that are much larger than its memory.

::: try
Use the function `fingerprint` to compare the text about the bridge with a version in which the two halves of the sentence are swapped. Is it still recognised as nearly the same? What do you learn about groups of three words?
---
```py run
first, second = a.split(" and ", 1)
swapped = second.rstrip(".") + " and " + first
A, B = groups(a), groups(swapped)
print(f"similarity {len(A & B) / len(A | B):.2f}")
```

Most of the groups are still there, because the order inside each half is the same. Only the groups at the place where the halves meet have changed. If we used single words, the order wouldn't matter at all, and with groups of ten words, every small change would destroy most of them.
:::

::: quiz
Q. Why are near-duplicates removed from the training text?
+ The model would learn them by heart and waste time that it could spend on new text | Yes. Models trained on text without duplicates are better.
- The tokeniser can't process the same text twice | It can, but it doesn't help anybody.
- They contain more spelling mistakes | They are neither better nor worse, only repeated.
Q. Two texts have a Jaccard similarity of 0.8. What is the chance that one MinHash function gives the same smallest value for both?
+ 80% | Yes. This is the idea behind the whole trick.
- 100% | Then the texts would have to contain exactly the same groups.
- It depends on the length of the texts | Only the share of common groups counts.
Q. What is contamination?
+ The questions of a test are also in the training text | Yes. The marks in the test are then too good and mean nothing.
- The training text contains bad words | This is a problem of quality, but it has another name.
- Some files are damaged | This would be a technical problem.
Q. A classifier gives high marks to texts that look like Wikipedia. What is the danger?
+ Dialects, everyday language and small communities are filtered out | Yes. Every filter also decides who will be heard.
- The model will learn too many facts | This is what we want.
- Wikipedia will be removed | Wikipedia gets the best marks of all.
:::
