---
needs: embeddings-and-position, prompting, metrics
---
Ask a language model about the holiday rules of your school, and it can't know the answer. The rules have never been on the internet, or they have changed since the model was trained. If you are unlucky, it won't admit this but will invent some rules that sound reasonable.

There is a simple remedy. Before you ask the model, search your documents for the passages that could contain the answer, and put them into the prompt. The model then only has to read and summarise, and it is very good at that. This is called ==retrieval-augmented generation==, or RAG. It is like the difference between an exam from memory and an exam with open books.

::: fig pipe
The two halves of the system. The upper half is done once for all documents, and the lower half is done for every question.
:::

Most of the difficulty is in the search. If the right passage isn't found, the best model in the world can't help. So we spend most of this chapter on searching.

## Cutting documents into pieces

A handbook with 200 pages is too long to put into every prompt, and it would be expensive. So we cut the documents into pieces, which are called ==chunks==, and we search for the best pieces.

::: fig chunks
A short text that is cut into chunks. The answer to the question "When can I borrow a laptop?" is underlined. Try to find settings where it isn't cut in two.
:::

If the pieces are too small, they lose their context. A sentence such as "It costs 200 rupees" is useless if nobody knows what "it" is. If they are too large, each of them talks about many things, and the search gets vague. Between 200 and 500 tokens is a common choice. Cut at the end of paragraphs if you can, and let neighbouring chunks overlap a little, so that a sentence at the border appears complete in at least one of them. It also helps to write the title of the document and of the chapter at the top of every chunk.

## Searching for words

The oldest method looks for the words of the question in the documents. A word that appears in few documents says more than one that appears everywhere, so rare words count more. A second mention of the same word helps less than the first one, and long documents shouldn't win just because they contain many words. These three ideas together give a formula that is called ==BM25==. It is from the 1990s, and it is still hard to beat.

```py run
import math
import re
from collections import Counter

pages = {
    "loans": "Students may borrow up to ten books for four weeks.",
    "laptops": "Laptops can be borrowed for one day from Monday to Friday "
               "between nine and five. Bring your student card.",
    "late": "For each day that a book is late, you pay two rupees.",
    "damage": "If an item is damaged or lost, you have to replace it.",
    "rooms": "Group rooms can be reserved online two weeks in advance.",
    "quiet": "The second floor is a quiet area. Please do not talk there.",
    "hours": "The library is open from eight in the morning until ten in "
             "the evening. On Sunday it is closed.",
}
split = lambda t: re.findall(r"[a-z]+", t.lower())
words = {name: Counter(split(t)) for name, t in pages.items()}
length = {name: sum(c.values()) for name, c in words.items()}
usual = sum(length.values()) / len(pages)

def bm25(question, k=1.5, b=0.75):
    score = {}
    for name, count in words.items():
        s = 0.0
        for w in split(question):
            n = sum(w in c for c in words.values())
            rare = math.log(1 + (len(pages) - n + 0.5) / (n + 0.5))
            f = count[w]
            s += rare * f * (k + 1) / (f + k * (1 - b + b * length[name] / usual))
        score[name] = s
    return sorted(score, key=score.get, reverse=True)

questions = {
    "When can I get one of the laptops?": "laptops",
    "Is the library open on Sunday?": "hours",
    "How many books may I borrow?": "loans",
    "I returned my novel after the deadline. What does it cost?": "late",
    "My little brother broke the screen. What now?": "damage",
}
for q, right in questions.items():
    found = bm25(q)
    print(f"{found.index(right) + 1}. place   {q}")
```

The right page should be in first place. For the first questions this works, because the question and the page use the same words. The last two are answered badly. Nobody said "damaged" in the question, only "broke", and "after the deadline" means the same as "late", but the program can't know this.

## Searching for meaning

For such questions we use the sentence vectors from [[embeddings-and-position]]. A special network turns each chunk into a vector, and the question as well. Then we look for the chunks whose vectors have the largest cosine with the question.

```py
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
names = list(pages)
P = model.encode(list(pages.values()), normalize_embeddings=True)

def search(question, k=3):
    q = model.encode(question, normalize_embeddings=True)
    best = (P @ q).argsort()[::-1][:k]
    return [names[i] for i in best]
```

This finds "damaged" when you ask about "broke". But it has a weakness of its own. If somebody asks for the error code E4711 or for a product with a strange name, the vectors are of little help, because the network has never seen this word. The search for words finds it at once.

So good systems do both, and this is called ==hybrid search==. The two lists have to be joined into one. Their scores can't be compared, but their places can. Each document gets $1 / (60 + \text{place})$ points from each list, and the points are added up. This simple rule is called reciprocal rank fusion, and it works surprisingly well.

```py run
def join(*lists):
    points = Counter()
    for names in lists:
        for place, name in enumerate(names, start=1):
            points[name] += 1 / (60 + place)
    return [name for name, _ in points.most_common()]

by_words = ["E4711 manual", "price list", "error codes", "contact"]
by_meaning = ["error codes", "repair guide", "E4711 manual", "contact"]
print(join(by_words, by_meaning))
```

## Reading more carefully

The first search has to be fast, because there may be millions of chunks. It compares vectors that were calculated without knowing the question. In a second step, you can take the best 50 results and let a slower network look at each of them together with the question. It reads both texts at once and gives a mark for how well they fit. This is called a ==reranker==. It then puts the really useful passages at the top, and only the best five go into the prompt. In many systems, adding a reranker brings more than any other change.

## Finding neighbours among millions

With a few thousand chunks you can simply compare the question with all of them, and NumPy does this in a moment. With a hundred million chunks this takes too long. Then you use methods that find nearly the best results and look at only a small part of the data. They are called ==approximate nearest neighbour== search.

The first idea is to sort the vectors into groups, with k-means from [[clustering]]. For a question we look only into the groups whose centres are closest.

```py run
import numpy as np
rng = np.random.default_rng(0)

centres = rng.normal(size=(300, 32))
data = centres[rng.integers(0, 300, 20000)] + 0.7 * rng.normal(size=(20000, 32))
asked = centres[rng.integers(0, 300, 200)] + 0.7 * rng.normal(size=(200, 32))

def squared(a, b):
    return (a**2).sum(1)[:, None] + (b**2).sum(1) - 2 * a @ b.T

groups = data[rng.choice(20000, 100, replace=False)]    # k-means
for _ in range(8):
    near = squared(data, groups).argmin(1)
    groups = np.array([data[near == g].mean(0) if (near == g).any()
                       else groups[g] for g in range(100)])
near = squared(data, groups).argmin(1)

true = squared(asked, data).argmin(1)
order = squared(asked, groups).argsort(1)
for look in (1, 3, 10, 30):
    hits, seen = 0, 0
    for i, q in enumerate(asked):
        part = np.flatnonzero(np.isin(near, order[i, :look]))
        seen += len(part)
        hits += part[squared(q[None], data[part]).argmin()] == true[i]
    print(f"{look:2} groups: looked at {seen / 200 / 20000:5.1%} of the data,",
          f"found the best one in {hits / 200:.0%}")
```

With a small part of the work we find the right neighbour nearly every time. The second idea is even more popular. It is called ==HNSW==. Every vector gets links to a few of its neighbours, so that a large net is formed. To search, you start somewhere and always go to the neighbour that is closest to the goal, until no neighbour is closer.

::: fig walk
A search that walks through a net of points. Tap anywhere to choose the goal.
:::

A real HNSW has several levels, like a map with motorways, country roads and streets. On the upper levels there are only a few points with long links, so that the search gets into the right region quickly. All this is built into ready-made tools. For many projects the database Postgres with its extension `pgvector` is enough, and there are special vector databases such as Qdrant, Milvus or Weaviate.

## The prompt

The passages that were found go into the prompt, each with a number, and the model is asked to name the numbers that it has used. Then the user can check the answer. And there must be a way out.

```text
Answer the question with the help of the passages below. After each
statement, write the number of the passage in brackets. If the passages
don't contain the answer, say that you couldn't find it.

[1] Library rules, Laptops: Laptops can be borrowed for one day ...
[2] Library rules, Opening hours: The library is open from eight ...

Question: When can I get a laptop?
```

## Finding out what is wrong

When an answer is bad, first look at the passages. Was the right one among them? If not, the search is the problem, and a better prompt can't repair it. If it was there and the answer is still wrong, the problem is in the prompt or in the model.

So measure the two halves separately. Collect about a hundred real questions, and write down for each of them which passage contains the answer. The most useful number is ==recall at k==, the share of questions for which the right passage is among the first $k$ results. You can calculate it in seconds after each change, and you don't need a language model for it.

Last, a word about secrets. If your documents belong to different people, the search must know who is asking and leave out everything that this person isn't allowed to see. This has to be done in the search and not in the prompt. A model that has read a secret can be talked into telling it.

::: try
Calculate the recall at 1 and at 3 for our word search. Then repair one of the two bad questions by a simple trick. Before the search, replace some words by the words that are used in the documents.
---
```py run
def recall(k, change=lambda q: q):
    ok = [right in bm25(change(q))[:k] for q, right in questions.items()]
    return sum(ok) / len(ok)

print("recall at 1:", recall(1), " at 3:", recall(3))
same = {"broke": "damaged", "deadline": "late", "novel": "book"}
fix = lambda q: " ".join(same.get(w, w) for w in split(q))
print("with synonyms:", recall(1, fix), " at 3:", recall(3, fix))
```

Lists like this one were common before there were sentence vectors, and search machines still use them. But somebody has to write them, and they are never complete. Some systems let a language model write the question again in several ways and search for all of them.
:::

::: quiz
Q. The answer of your system is wrong. What do you look at first?
+ Whether the right passage was among the ones that were found | Yes. If it wasn't, no prompt can help.
- Whether the temperature is too high | This can matter, but it is rarely the main cause.
- Whether the model is large enough | A larger model can't read what it doesn't get.
Q. Somebody searches for the part number XK-2290. Which search is better?
+ The search for words | Yes. A sentence vector doesn't know what to do with such a rare word.
- The search by meaning | It would find texts about parts in general.
- Both fail | The word search finds it at once if it appears in a document.
Q. Why do we let neighbouring chunks overlap?
+ A sentence at the border should be complete in at least one of them | Yes. Otherwise the answer could be cut in two.
- To have more chunks | More chunks only cost more. The overlap has a purpose.
- To make each chunk shorter | They get a little longer in total.
Q. What does an approximate search give up?
+ A small chance of missing the best result, in exchange for much less work | Yes. With good settings it misses it very rarely.
- The order of the results | The results are still sorted by their distance.
- The possibility to add new documents | Most of these methods allow this.
:::
