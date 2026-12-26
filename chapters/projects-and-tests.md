---
needs: more-python
---
Until now you have written small programs in the boxes on these pages. That is a good way to learn, but nobody builds a real program like this. Real programs live in files on your own computer, they are spread over many files, they use code that other people wrote, and they are checked by tests every time somebody changes them. In this chapter you will set up a project in the way that professional programmers do it.

You will need a computer for this one. A phone is fine for reading, and you can come back to the practical parts later.

## Getting Python and an editor

You can download Python from python.org. On Windows, tick the box that says "Add Python to PATH" while you install it, because without it the computer will not find Python when you ask for it by name. Then get an editor, which is a program for writing code. Most people use Visual Studio Code, which is free. After you install its Python extension, it colours your code, suggests names while you type, and underlines many mistakes before you run anything.

Make a folder, open it in the editor, and create a file called `hello.py` with one line in it.

```py name:hello.py
print("Hello from a file")
```

Now open the terminal inside the editor and type this. The terminal is a window where you give commands as text, and the next chapter is all about it.

```sh
python hello.py
```

On some computers the command is `python3`. If you see your greeting, everything works.

## Splitting a program into files

A program of a few hundred lines is easier to handle when it is cut into several files. Every Python file is a module, and one file can use the functions of another with `import`. Suppose the file `prices.py` looks like this.

```py name:prices.py
def with_discount(price, percent):
    """Return the price after taking percent off."""
    return price - price * percent / 100

if __name__ == "__main__":
    print(with_discount(200, 10))
```

Another file in the same folder can use the function in either of two ways.

```py name:shop.py
import prices
print(prices.with_discount(80, 25))

from prices import with_discount
print(with_discount(80, 25))
```

The odd line at the bottom of `prices.py` needs an explanation. When Python imports a file, it runs all of its lines once. We want the functions to be learned, but we don't want the test line at the bottom to print something every time another file imports it. Python sets the variable `__name__` to `"__main__"` only in the file that you started yourself. So the lines under this `if` run when you type `python prices.py`, and they are skipped when the file is imported.

A folder that holds several modules is called a ==package==. You can put a file named `__init__.py` into it, which may be empty, and then import from it with a dot, as in `from shop.prices import with_discount`.

## Using code that other people wrote

There are hundreds of thousands of Python packages that you can use for free, and they are collected on a website called PyPI. The program `pip` fetches them for you.

```sh
pip install numpy
```

Now imagine that you have two projects on your computer. The old one needs version 1 of some package, and the new one needs version 2. If there is only one place where packages are kept, one of your projects will always be broken. The answer is to give each project a place of its own, and this is called a ==virtual environment==.

::: fig envs
Without separate environments, both projects have to share one version. With them, each project keeps its own.
:::

You make the environment once for each project, and then you switch it on whenever you work there.

```sh
python -m venv .venv              # make it, once
source .venv/bin/activate         # switch it on (Mac and Linux)
.venv\Scripts\activate            # switch it on (Windows)
pip install numpy pandas
```

When the environment is switched on, its name appears at the start of the line in your terminal. Everything you install now goes into the folder `.venv` and nowhere else. If you ever make a mess of it, delete the folder and make a new one.

Your project should also say which packages it needs, so that a colleague, or you on another computer, can get the same ones. The simplest way is a file called `requirements.txt` with one package on each line, together with its version.

```text name:requirements.txt
numpy==2.4.6
pandas==3.0.2
```

With `pip install -r requirements.txt` anybody can install all of them. Newer projects write the same information into a file called `pyproject.toml`, and many people now use a faster tool called `uv`, which makes the environment, installs the packages and writes down the exact versions for you. The commands are `uv init`, `uv add numpy` and `uv run hello.py`.

Writing down the exact versions may seem fussy. In machine learning it is worth it, because a new version of a package can change your results a little, and then you can no longer tell whether your idea made the model better or whether the update did.

## What a tidy project looks like

There is no law about it, but most projects end up with a shape like this one, and other people will find their way around quickly if you follow it.

```text
my-project/
    README.md            what this is and how to run it
    pyproject.toml       the packages it needs
    src/shop/            the code itself
        __init__.py
        prices.py
    tests/               code that checks the code
        test_prices.py
    notebooks/           experiments and drawings
    data/                never put this into Git
```

## Tests

How do you know that your code is right? You run it and look at the result. Then you change something next week, and now you should run it again and look at everything again. After a month nobody does this any more, and that is when mistakes slip in.

A ==test== is a small piece of code that does the looking for you. It calls your function with values for which you know the answer, and it complains if the answer is different. The usual tool is called `pytest`. It searches for files whose names start with `test_` and runs all the functions in them whose names start with `test_`.

```py name:tests/test_prices.py
import pytest
from shop.prices import split_bill, with_discount

def test_ten_percent_off():
    assert with_discount(200, 10) == 180

def test_no_discount():
    assert with_discount(99, 0) == 99

def test_nobody_to_pay():
    with pytest.raises(ValueError):
        split_bill(100, 0)
```

The third test says that splitting a bill between zero people should give a `ValueError`. Here is what happened when I ran it.

```out
$ pytest -q
..F
    def test_nobody_to_pay():
        with pytest.raises(ValueError):
>           split_bill(100, 0)

    def split_bill(total, people):
>       return total / people
E       ZeroDivisionError: division by zero

FAILED tests/test_prices.py::test_nobody_to_pay
1 failed, 2 passed in 0.01s
```

Two dots mean that two tests passed, and the F means that one failed. The function does stop with an error, but it is the wrong kind and its message doesn't say what the caller did wrong. So we add two lines to `split_bill` that check the number of people and raise a `ValueError`, run the tests again, and see three dots.

You can't test everything, so think about where mistakes like to hide. They hide at the edges. Try the empty list, the number zero, a negative number, the first and the last item, and text with strange letters in it. And whenever you find a mistake in your program, write a test for it before you mend it. That test will make sure that the same mistake can never come back without somebody noticing.

You can try the idea on this page, without pytest. The function below should say whether a year is a leap year. A year is a leap year if 4 divides it, but not if 100 divides it, unless 400 divides it too. The first version forgets a part of the rule, and the tests will tell you.

```py run
def is_leap(year):
    return year % 4 == 0

tests = [(2024, True), (2023, False), (1900, False), (2000, True)]
for year, expected in tests:
    got = is_leap(year)
    print("ok  " if got == expected else "FAIL", year, got)
```

Change `is_leap` until all four lines say ok.

## Testing machine learning code

People sometimes say that machine learning code can't be tested, because nobody knows the right answer in advance. That is true for the predictions of a model, but a lot around the model can be checked. You can test that a function returns a table of the right shape. You can test that the cleaning step really removes the empty rows. You can test that the model gives the same output twice when you fix the random numbers. And there is one very good test for the training code itself: take ten examples and train on them until the model knows them by heart. If the error doesn't go down to nearly zero on ten examples, something is broken, and you have found out in one minute what would otherwise have cost you a night.

## Tools that read your code for you

There are programs that look at your code without running it. A ==linter== points out things that are probably mistakes, like a variable that is never used. The most common one for Python is `ruff`, and it can also put your code into a standard layout, so that nobody has to argue about spaces. A ==type checker== reads the type hints from the last chapter and tells you where they don't fit together. Here is `mypy` looking at a program that calls `total("12")`, although `total` asks for a list of floats.

```out
$ mypy bad.py
bad.py:5: error: Argument 1 to "total" has incompatible
type "str"; expected "list[float]"
Found 1 error in 1 file
```

This mistake was found before the program ran even once. Most teams set things up so that the tests, the linter and the type checker run by themselves whenever somebody sends in a change, and you will see how that is done in [[ci-cd-terraform]].

## Finding a mistake

When a program gives a wrong answer, beginners tend to change things at random until it works. A better way is to find the place where things go wrong first. Look at a point in the middle of the program and check whether the values are still right there. If they are, the mistake is in the second half, and if they are not, it is in the first half. Then look at the middle of that half. With ten such looks you can search a thousand lines.

You can look by printing values. You can also write `breakpoint()` in your code. When Python reaches it, the program pauses, and you can type the names of variables to see their values, `n` to go to the next line, and `c` to let the program continue. Editors have the same thing with buttons, and it is worth spending half an hour to learn it.

For programs that run for a long time or on another machine, use the `logging` module instead of `print`. Each message gets a time and a level, such as `INFO` or `ERROR`, and you can choose later which levels you want to see.

::: quiz
Q. Why should each project have its own virtual environment?
+ Two projects may need different versions of the same package | Yes. With separate environments, updating a package for one project can't break the other.
- Python runs faster inside an environment | The speed is the same. Only the place where the packages are kept is different.
- Packages can't be installed without one | They can, and then all your projects share them, which goes wrong sooner or later.
Q. What does `if __name__ == "__main__":` do?
+ It runs the lines under it only when this file is started directly | Yes. When another file imports it, those lines are skipped.
- It makes the file faster to import | It has nothing to do with speed. It decides which lines are run.
- It tells Python which function to run first | Python always starts at the top of the file. There is no function that it looks for.
Q. You found and fixed a mistake. What should you do as well?
+ Add a test that would have caught it | Yes. If somebody brings the mistake back in the future, the test will fail and tell them.
- Delete the old tests, since they did not catch it | They still check other things. Add to them and keep them.
- Write a comment that asks others to be careful | A comment is easily overlooked. A test speaks up by itself.
Q. Which of these is a good quick check for training code?
+ Train on ten examples until the error is almost zero | Yes. If a model can't even learn ten examples by heart, something in the code is broken.
- Train on all the data for a week and look at the result | You would learn about the mistake a week late. Start with something that takes a minute.
- Check that the model gives different answers each time | You want the opposite. With fixed random numbers it should give the same answers.
:::
