---
needs: transformer, collections
---
A neural network can only work with numbers. So before a language model can read a text, somebody has to cut the text into pieces and give each piece a number. In the last part we said "words" to keep things simple. In reality the pieces are often smaller than words, and they are called ==tokens==.

This step seems like a boring detail, but it explains many strange things about language models. It explains why they have trouble counting the letters in a word, why some languages cost more money than others, and why a space at the end of your question can change the answer.

## Letters or words?

The easiest way would be to give a number to each letter. Then we need only about a hundred numbers. But a text becomes a very long row, and you know from [[attention]] that the work grows with the square of the length. The model would also have to learn first that the letters c, a and t together mean an animal.

The other extreme is to give a number to each word. Then the row is short. But a language has hundreds of thousands of words, and there are names, numbers, typing mistakes and new words every day. Whatever you do, there will be a word that isn't in the list, and the model couldn't read it at all.

So we take something in between. Frequent words get a number of their own, and rare words are put together from smaller pieces. In this way "the" is one token, while a rare word like "tokenisation" might become "token", "is" and "ation". Every text can be written, because in the worst case we go down to single letters.

## How the pieces are found

Nobody writes the list of pieces by hand. A small algorithm finds them in a large text, and it is called ==byte pair encoding==, or BPE. It goes like this. Start with single letters. Count which two neighbours appear together most often. Join this pair into a new piece, and add it to the list. Then count again, and repeat this a few thousand times.

::: fig bpe
Byte pair encoding on one sentence. In each step the most frequent pair of neighbours is joined. The dot stands for a space.
:::

Here is the whole algorithm. The function `join` replaces a pair everywhere, and the loop does the counting.

```py run
from collections import Counter

def join(pieces, pair):
    out, i = [], 0
    while i < len(pieces):
        if tuple(pieces[i:i+2]) == pair:
            out.append(pieces[i] + pieces[i+1])
            i += 2
        else:
            out.append(pieces[i])
            i += 1
    return out

text = "she sells sea shells by the sea shore"
pieces = list(text)
rules = []
for _ in range(7):
    pairs = Counter(zip(pieces, pieces[1:]))
    best, count = pairs.most_common(1)[0]
    pieces = join(pieces, best)
    rules.append(best)
    print(f"{best!s:16} seen {count} times, now {len(pieces)} pieces")
print(pieces)
```

The list of rules is the ==tokeniser==. To cut a new text, we start with its letters and apply the rules in the same order in which they were found.

```py run
def cut(text):
    pieces = list(text)
    for pair in rules:
        pieces = join(pieces, pair)
    return pieces

print(cut("the sea"))
print(cut("shy horses"))
```

The second text contains words that weren't in the first sentence. It can still be cut, only into smaller pieces.

## Try it with your own text

Real tokenisers learn their rules from a very large amount of text and have between 32,000 and 200,000 different tokens. The one in the next figure is a small one with 3,000 rules, which were learned from the text of this book and some plays of Shakespeare.

::: fig cut
Type something and see how it is cut. Try a long word, a number, a spelling mistake, and a word from another language.
:::

You will notice that the space belongs to the beginning of the next word. So "sea" at the start of a text and " sea" in the middle are two different tokens. For the model they are at first as different as "dog" and "cat", and it has to learn that they mean the same. This is also the reason why a question that ends with a space can give strange answers. The model expects a token that begins with a space, and now the space is already used up.

## Letters that take three bytes

A computer stores every sign as one or more bytes, in a system that is called ==UTF-8==. The letters of English take one byte each. Letters with accents take two. The signs of Hindi, Chinese or Manipuri take three.

```py run
for word in ["hello", "café", "नमस्ते", "你好", "ꯃꯅꯤꯄꯨꯔ"]:
    data = word.encode("utf-8")
    print(f"{len(word)} signs, {len(data):2} bytes   {word}")
```

Modern tokenisers don't begin with letters but with bytes. There are only 256 different bytes, and every text in every language can be written with them. So nothing can ever be unknown.

But this has an unfair side. The rules are learned from the texts that are collected, and most of these are in English. For English, many useful pairs are found, and a word becomes one or two tokens. For a language with little text on the internet, hardly any rules are learned, and a single word can fall apart into fifteen tokens. If you pay for a service by the token, the same question costs several times as much. And the model can remember less of the conversation, since the number of tokens that it can read is limited.

The small tokeniser above has seen no Hindi and no Manipuri at all. Type a word in one of these scripts, and you will see that it falls into single bytes.

## With a real library

For real work you use a library that is written in a fast language. A common one is `tokenizers` from Hugging Face. Since version 1.0 it can only use finished tokenisers, so for the training we take an older version, which you get with `pip install "tokenizers<1"`. We train a tokeniser with 8,000 tokens on the plays of Shakespeare, and this takes only a moment.

```py torch
from pathlib import Path
from urllib.request import urlopen
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

url = ("https://raw.githubusercontent.com/karpathy/char-rnn/master/"
       "data/tinyshakespeare/input.txt")
text = urlopen(url).read().decode()

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(
    vocab_size=8000, special_tokens=["<|end|>"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
tok.train_from_iterator([text], trainer)

ids = tok.encode("The king is dead, long live the king!").ids
print(ids)
print([tok.decode([i]) for i in ids])
print(f"{len(text):,} letters become {len(tok.encode(text).ids):,} tokens")
for word in [" kingdom", " computer", " ꯃꯅꯤꯄꯨꯔ"]:
    print(word, len(tok.encode(word).ids), "tokens")
```

The word "kingdom", with its space in front, appears often in the plays and has a number of its own. Shakespeare never wrote about computers, so this word is put together from pieces. And of the Manipuri word nothing is left but its bytes.

There is also a token that doesn't stand for any text, here called `<|end|>`. Such ==special tokens== mark the end of a document, or the point where the user stops speaking and the assistant begins. They must never be confused with ordinary text that somebody types in, or a user could pretend to be the system. We will come back to this in [[llm-safety]].

## Strange behaviour, explained

Ask a language model how many times the letter r appears in "strawberry", and it may give a wrong answer. The model never sees the letters. It sees perhaps two or three tokens, and each of them is only a number. To count the letters, it must have learned by heart how each token is spelled.

Numbers are another problem. The number 3817 may be cut into "38" and "17", or into "381" and "7", and this makes it hard to line up the digits for an addition. Many newer tokenisers cut every number into groups of one or three digits, always in the same way, and this helps with calculations.

For planning, there is a rule of thumb that you should know. For ordinary English text, one token is about four letters, or three quarters of a word. So a page with 500 words is about 670 tokens. For program code and for other languages the numbers are different, so it is better to count than to guess.

The size of the vocabulary is a trade. More tokens make the texts shorter, and this saves work in every layer. But the table of vectors at the beginning and the matrix of scores at the end get larger, and very rare tokens are seen so seldom that the model hardly learns what they mean.

::: try
The function `cut` is slow, because it goes through the whole text once for each rule. But is it also correct for a text with capital letters, such as "She sells"? Try it, and explain what you see.
---
```py run
print(cut("she sells"))
print(cut("She sells"))
```

The capital S is a different sign from the small s, and it never appeared in the training text. So no rule fits, and "She" stays in pieces. A model has to learn that "she", "She", " she" and "SHE" are related, because the tokeniser doesn't tell it.
:::

::: quiz
Q. What does byte pair encoding do in each step?
+ It joins the two neighbours that appear together most often | Yes. After a few thousand steps, frequent words are single pieces.
- It cuts the longest word into two halves | It never cuts anything. It starts with single letters and only joins.
- It removes the rarest letter | Nothing is removed. Every text must stay readable.
Q. Why do language models have trouble with counting letters?
+ They see the numbers of tokens, and not the letters inside them | Yes. The spelling is hidden from them.
- They can't count at all | They can count many other things quite well.
- The letters are deleted before the training | All the letters are still there, but packed into tokens.
Q. Why can the same sentence cost more in Manipuri than in English?
+ The tokeniser has learned few rules for it, so the sentence falls into many small tokens | Yes. And each sign takes three bytes to begin with.
- The sentence is longer when it is spoken | The price depends on the tokens and not on the sound.
- Models charge a fee for translating it | There is no such fee. You pay for the number of tokens.
Q. A document has 3,000 English words. About how many tokens is this?
+ 4,000 | Yes. One token is about three quarters of a word.
- 3,000 | Many words are more than one token, and punctuation counts too.
- 750 | You divided by four. Four is the number of letters in a token, and not the number of words.
:::
