---
needs: collections
---
Most of the information that people care about is text, and most text lives in files. In this chapter you will learn how to take text apart and clean it up, how to read and write files, and what to do when something goes wrong halfway. The last part matters more than beginners expect, because in real work files are missing, numbers are misspelled, and a program that falls over at the first surprise is not much use to anybody.

## Text is a row of characters

A string behaves in many ways like a list of characters. You can ask for its length, take one character by its position, cut a slice out of it, and go through it with a `for` loop.

```py run
word = "Manipur"
print(len(word), word[0], word[-1])
print(word[:3], word[3:])
print("nip" in word)
```

There is one difference from a list. A string can't be changed once it exists. If you want different text, you make a new string, and all the string methods work like that. They leave the old text alone and hand you a new one.

```py run
name = "  Leima Devi "
print(name.strip())            # without outer spaces
print(name.upper())
print(name.replace("Devi", "Chanu"))
print(name)                    # still the same as before
```

If you want to keep the result, you have to give it a name, as in `name = name.strip()`. Forgetting this is a mistake that everybody makes a few times.

Two methods are used so often that you will soon know them by heart. The method `split` cuts a text into a list, and `join` does the opposite and glues a list together with something in between.

```py run
line = "rice,dal,oil"
items = line.split(",")
print(items)
print(" and ".join(items))
```

## Cleaning text

Text that people have typed is untidy. There are extra spaces, some words begin with a capital letter and some don't, and there are commas and question marks everywhere. If you want to count words or compare two pieces of text, you first have to bring them into the same form. Usually you do this with several small steps, one after the other.

::: fig clean
Each row shows the text after one more step. Type your own untidy sentence and see what is left of it.
:::

In Python these steps can be written one after another with dots, because each method returns a new string and you can call the next method on that.

```py run
text = "  Is this YOUR umbrella?  "
words = text.strip().lower().replace("?", "").split()
print(words)
```

You have to think about whether each step is right for your problem. If you are looking for the names of people, turning everything into small letters throws away a useful hint. There is no cleaning recipe that is good for everything.

## Characters that you can't see

Some characters don't have a picture. The end of a line is a character too, and in Python you write it as `\n`. The backslash tells Python that the next letter has a special meaning.

```py run
poem = "one\ntwo\nthree"
print(poem)
print(len("a\nb"))
print(poem.split("\n"))
```

`\n` is one character, even though you type two, and this is why the length of `"a\nb"` is 3. When you read a file you will find a `\n` at the end of every line, and it causes trouble if you forget about it, because `"yes\n"` and `"yes"` are not equal. The method `strip` removes it together with the spaces.

## Letters from every language

In [[what-a-computer-does]] we said that letters are stored as numbers, with one byte for each letter. A byte can only count up to 255, and that is not nearly enough for all the languages in the world. So today there is one very long table called ==Unicode== that gives a number to every character of every script, including Chinese, Devanagari and Meitei Mayek, and to small pictures as well. The usual way to store those numbers in bytes is called ==UTF-8==. It uses one byte for the plain English letters and two, three or four bytes for the others.

```py run
for letter in ["a", "é", "म", "你", "ꯃ"]:
    data = letter.encode("utf-8")
    print(letter, ord(letter), len(data), "bytes")
```

The function `ord` gives you the number of a character in the table, and `encode` turns text into bytes. You will meet this again in [[tokenisation]], because it is one reason why language models often need more tokens for a sentence in Hindi or Manipuri than for the same sentence in English.

When you open a file and see rubbish like `Ã©` where an é should be, somebody has read the bytes with the wrong table. Say `encoding="utf-8"` whenever you open a text file and you will avoid nearly all of these problems.

## Writing and reading files

To use a file, you open it, do something with it, and close it again.

```py run
with open("shopping.txt", "w", encoding="utf-8") as f:
    f.write("rice,2\n")
    f.write("oil,1\n")
    f.write("salt,many\n")

with open("shopping.txt", encoding="utf-8") as f:
    for line in f:
        print(line.strip().split(","))
```

The second argument says what you want to do. The letter `"w"` means write, and it starts a new file, which also means that an old file with the same name is wiped out. Use `"a"` if you want to add to the end of a file. If you say nothing, the file is opened for reading.

The word `with` makes sure that the file is closed when the lines under it are done, even if there was an error in the middle. An open file can hold text in memory that has not been written to the disk yet, so closing matters. Going through `f` with a `for` loop reads one line at a time. This way you can work with a file that is much larger than your memory, since only one line has to fit.

Two kinds of text file turn up all the time in data work. A ==CSV file== is a table in which the columns are separated by commas, like the shopping list above. A ==JSON file== can hold lists and dictionaries inside each other, and it looks almost the same as Python. There are modules for both, so you don't have to take the text apart yourself.

```py run
import json

song = {"title": "Sanaleibak", "minutes": 4.5, "tags": ["folk", "live"]}
text = json.dumps(song)
print(text)
back = json.loads(text)
print(back["tags"][0])
```

The line `import json` brings in a ==module==, which is a file of functions that somebody else has written. `dumps` turns a Python value into JSON text, and `loads` turns the text back into a value. The s at the end of both names stands for string.

## When something goes wrong

An error stops the program, unless you say beforehand what should be done about it. The words for this are `try` and `except`.

```py run
def to_number(text):
    try:
        return int(text)
    except ValueError:
        print(f"I can't read {text!r} as a number")
        return None

print(to_number("12"))
print(to_number("many"))
```

Python tries the lines under `try`. If one of them causes a `ValueError`, it jumps to the lines under `except` and then goes on with the rest of the program. If there is no error, the `except` part is skipped. The `!r` in the f-string shows the text with its quotation marks, which helps you to notice a stray space.

Always name the kind of error that you expect. You can write `except:` without a name, and then it catches everything, including mistakes in your own code that you would like to hear about. A program that hides its errors is worse than one that stops, because it goes on and gives you wrong results without telling you.

You can also cause an error yourself with `raise`. This is the right thing to do when a function is given something that makes no sense.

```py run err
def average(numbers):
    if len(numbers) == 0:
        raise ValueError("the average of nothing is not defined")
    return sum(numbers) / len(numbers)

print(average([4, 8]))
print(average([]))
```

You might think it is kinder to return 0 for an empty list. But then the 0 would travel on into other calculations, and someone would find a strange number at the end of the week and have no idea where it came from. An error at the right place, with a message that explains it, saves everybody that search.

There is a short relative of `raise` called `assert`. You write `assert something`, and the program stops if that something is not true. Programmers use it to write down what they believe at a certain point, for example `assert len(prices) == len(names)`.

::: try
The file below has one line for each student, and some of the lines are damaged. Read it, collect the marks that can be used in a dictionary, and count how many lines you had to skip.

```py run
with open("marks.csv", "w") as f:
    f.write("Sana,71\nLeima,\nTomba,sixty\n\nIbemhal, 88\n")

marks = {}
skipped = 0
# your code here
print(marks, skipped)
```
---
The empty line has no comma in it, so `split` gives a list with one part, and putting it into two names causes a `ValueError`. The other damaged lines cause a `ValueError` in `int`, so one `except` is enough for all of them.

```py run
marks = {}
skipped = 0
with open("marks.csv") as f:
    for line in f:
        try:
            name, mark = line.strip().split(",")
            marks[name] = int(mark)
        except ValueError:
            skipped += 1
print(marks, skipped)
```

The line with `" 88"` works, because `int` doesn't mind spaces around the number.
:::

::: quiz
Q. After `s = "hello"` and `s.upper()`, what is `s`?
+ `"hello"` | Yes. The method returned a new string, and since nobody gave it a name, it was lost. You would need `s = s.upper()`.
- `"HELLO"` | String methods never change the string they are called on. They hand you a new one.
- `None`, because a method was called on it | Calling a method does not take the value away. The name `s` is still on the old string.
Q. You read a line from a file and `line == "stop"` is `False`, although the line shows the word stop. What is the likely reason?
+ There is a `\n` at the end of the line | Yes. Lines from a file keep their end-of-line character, so compare `line.strip()`.
- Files can only be compared with other files | What you get from the file is an ordinary string, and you can compare it with any other.
- The word was stored as numbers in the file | It was, but Python has already turned the numbers back into text for you.
Q. Why is `except ValueError:` better than `except:`?
+ Other mistakes in the code will still be reported | Yes. If you misspelled a name, you want to see the NameError and not have it hidden.
- The program needs less time to run | There is no difference in speed that you would notice.
- A bare `except:` does not catch a `ValueError` | It does catch it, together with everything else, and that is the problem.
Q. What happens to an old file when you open it with `"w"`?
+ Its contents are wiped out | Yes. Use `"a"` when you want to keep the old text and add to the end.
- Your new text is added at the end | That is what `"a"` does, which is short for append.
- You get an error because the file already exists | You don't get any warning. If you do want an error in that case, there is the letter `"x"`.
:::
