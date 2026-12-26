---
needs: what-a-computer-does
---
In this chapter you will write your first lines of Python. Every grey box below is a real program that you can run and change. Please run each one, and before you press the button, try to guess what it will print. Guessing first sounds like a small thing, but it is how you find out whether you have understood something or have only read it.

## Showing something on the screen

The first thing most people learn is how to make the computer show something.

```py run
print("Hello")
print(7)
```

`print` is a ==function==, which means it is a piece of work that has a name. You ask for the work to be done by writing the name and then a pair of brackets, and inside the brackets you put whatever the function needs. Here `print` needs to know what to show. Python did the first line, then the second line, and then it stopped because there was nothing left to do.

The word Hello is inside quotation marks and the 7 is not. The marks tell Python that this is a piece of text and that it should be left alone. If you remove them, Python thinks that Hello is the name of something, goes looking for it, and complains when it can't find it. Try it in the box above so that you have seen the complaint once.

## Python as a calculator

Python can do arithmetic. The signs are mostly the ones you already know, except that people use a star for times and a slash for divide, because those are the signs that were on the keyboard.

```py run
print(3 + 4)
print(10 - 2.5)
print(6 * 7)
print(9 / 2)
```

There are three more signs that come up often in programming. Two stars mean "to the power of", so `2 ** 5` is 2 multiplied by itself five times. A double slash divides and throws away whatever is after the decimal point. The percent sign gives you what is left over after dividing, which is called the ==remainder==.

```py run
print(2 ** 5)
print(17 // 5)
print(17 % 5)
```

Imagine that you have 17 sweets and five children. Each child gets three sweets, and that is the `17 // 5`. Two sweets are left on the table, and those are the `17 % 5`. The remainder looks like a strange thing to want, but programmers use it all the time. For example, a number is even when its remainder after dividing by 2 is zero.

When a line has several signs in it, Python follows the same order that you learned at school. Powers come first, then times and divide, then plus and minus. You can use brackets to change the order, and it is a good habit to add them whenever you are not sure, because they also help the next person who reads your code.

```py run
print(2 + 3 * 4)
print((2 + 3) * 4)
```

## Giving names to things

A program would not be much use if it forgot every answer as soon as it was worked out. To keep something, you give it a name.

```py run
price = 40
count = 3
bill = price * count
print(bill)
```

A name that refers to a value is called a ==variable==. The equals sign here does not mean what it means in a maths class. In maths, `price = 40` says that the two sides are the same. In Python it is an instruction, and it says: work out what is on the right, and then put the name on the left onto the result. This is called ==assignment==.

It helps to picture a value as a parcel and a name as a sticky label. The line `price = 40` makes a parcel with 40 inside and sticks the label `price` on it. A label can be taken off one parcel and put on another one later, and this is the reason we call it a variable. The program below does that. Step through it and look at what each name refers to after every line.

```py trace
apples = 5
apples = apples + 2
pears = apples
apples = 0
print(apples, pears)
```

The second line, `apples = apples + 2`, looks impossible if you read it as maths, since no number is equal to itself plus two. Read it as an instruction and it is quite ordinary. Python first works out the right side, where `apples` is still 5, and gets 7. Then it moves the label `apples` onto the 7.

Look at the end as well. We set `apples` back to 0, and `pears` stayed at 7. The line `pears = apples` did not tie the two names together for ever. It put a second label on the parcel that `apples` was on at that moment, and when `apples` moved to another parcel, `pears` stayed where it was.

You can choose almost any name you like. A name can use letters, digits and the underscore sign `_`, but it cannot start with a digit and it cannot contain a space. Python treats capital and small letters as different, so `Price` and `price` are two names. Most Python programmers write names in small letters with underscores between the words, like `price_per_cup`. A clear name is worth the extra typing, because in three weeks you will not remember what `x2` was.

## Different kinds of values

Every value in Python has a ==type==, which says what kind of thing it is and what you can do with it. You can ask for it with the function `type`.

```py run
print(type(12))
print(type(12.5))
print(type("twelve"))
print(type(True))
```

These are the four types you will use most in the beginning. An `int` (short for integer) is a whole number. A `float` is a number with a decimal point. A `str` (short for string) is a piece of text, and it got its name because it is a string of characters, like beads on a thread. A `bool` can only be `True` or `False`, and we will need it in the next chapter to make decisions.

The type matters because the same sign can do different work for different types.

```py run
print(3 + 4)
print("3" + "4")
print("ha" * 3)
```

When you add two numbers, you get their sum. When you add two pieces of text, Python joins them, so `"3" + "4"` gives the text `34`. And if you mix the two, Python stops, because it can't tell whether you want to add or to join.

```py run err
age = 18
print("I am " + age)
```

You can turn one type into another by using the name of the type as a function. `str(18)` gives the text `"18"`, `int("18")` gives the number 18, and `float("2.5")` gives 2.5. When a program reads numbers from a file or a web page, they nearly always arrive as text, so you will use `int` and `float` on them often.

## Putting values inside text

Joining pieces of text with plus signs gets tiring. There is a nicer way. Put the letter `f` in front of the quotation marks, and then anything you write inside curly brackets is worked out and put into the text.

```py run
name = "Tombi"
score = 47
total = 60
print(f"{name} got {score} out of {total}")
print(f"That is {score / total} of the marks")
print(f"That is {100 * score / total:.1f} percent")
```

This is called an f-string. In the last line, the part after the colon says how the number should look, and `.1f` means one digit after the decimal point. You will see `.2f` and `.4f` everywhere in machine learning code, because people print a lot of numbers and nobody wants to read sixteen digits of each.

## Why 0.1 + 0.2 is not quite 0.3

Here is something that surprises almost everybody.

```py run
print(0.1 + 0.2)
```

Python hasn't made a mistake in the adding. The trouble starts earlier, when we write down 0.1. Think about writing one third as a decimal. You write 0.3333 and at some point you have to stop, so what you have written is very close to one third, but it is a little too small. A computer has the same problem with one tenth, because it writes numbers with ones and zeros, and in that system one tenth goes on for ever. The computer stores the closest number it can, and the tiny errors show up when you add.

The error is about one part in a thousand million million, so for most work it does no harm. What you should not do is ask whether two floats are equal, because two sums that ought to give the same answer may differ in the last digit. Ask whether they are very close to each other, and Python has a function for that called `math.isclose`. In [[number-formats]] we will open up a float and look at every bit of it, because machine learning engineers save a lot of time and memory by using even less exact numbers on purpose.

## Notes for people

If a line has a `#` in it, Python ignores everything after that sign. You use this to leave a note for the person who reads your code, and most of the time that person will be you.

```py run
minutes = 135
hours = minutes // 60       # whole hours
left = minutes % 60         # minutes that are left over
print(f"{hours} h {left} min")
```

A note like this is called a ==comment==. Good comments explain why something is done, or say something that the code can't say for itself.

## When Python complains

You will see many error messages, and everybody else who writes programs does too. New programmers often feel that an error message is a telling-off, and they look away from it. It is much better to treat it as a letter from Python that says where it got stuck. Run this one.

```py run err
price = 40
print(prise * 2)
```

Read it from the bottom. The last line tells you what went wrong. `NameError` is the kind of error, and the words after it say that Python knows nothing called `prise`. It even suggests the name you may have meant. The lines above the last one tell you where it happened, with the line number and a copy of the line.

These are the ones you will meet in your first weeks:

- `NameError` means that Python doesn't know the name. Usually it is a spelling mistake, or you used the name before giving it a value.
- `TypeError` means that you tried to do something with a value of the wrong type, like adding text to a number.
- `ValueError` means that the type was right but the value makes no sense there, like `int("hello")`.
- `SyntaxError` means that Python can't even read the line. Look for a bracket or a quotation mark that was opened and never closed, and look at the line above as well, because that is often where it was left open.

::: try
A phone plan costs 98 dollars every month, and there is a joining fee of 150 dollars that you pay once. Write a program that prints how much you pay in total for the first year, and how much that comes to per month, with two digits after the decimal point.

```py run
monthly = 98
joining_fee = 150
# write your lines here
```
---
```py run
year = 12 * monthly + joining_fee
print(f"The first year costs {year} dollars")
print(f"That is {year / 12:.2f} dollars a month")
```
:::

::: quiz
Q. What does this print? `x = 10`, then `x = x - 3`, then `print(x)`
+ 7 | Yes. Python works out the right side first, while x is still 10, and then moves the name x onto the result.
- 10 | The second line gives x a new value. It replaces the old one.
- An error, because x can't be equal to x minus 3 | It would be impossible in maths. In Python the equals sign is an instruction to give the name a new value, so it is fine.
Q. What is `"5" + "5"`?
+ The text 55 | Yes. Both values are text, and adding text joins it.
- The number 10 | The quotation marks make each 5 a piece of text, so nothing is added up. Without the marks you would get 10.
- A `TypeError` | You get a TypeError when you mix text and a number. Here both sides are text.
Q. What is `23 % 5`?
+ 3 | Yes. Five goes into 23 four times, which makes 20, and 3 is left over.
- 4 | Four is how many times 5 fits into 23, and that would be `23 // 5`.
- 4.6 | That is the result of `23 / 5`. The percent sign gives only what is left over.
Q. A program stops with `NameError: name 'totl' is not defined`. What is the first thing to check?
+ Whether the name is spelled in the same way everywhere | Yes. Most NameErrors are spelling mistakes, and this one looks like `total` with a letter missing.
- Whether the value of `totl` is too large | Python never got as far as a value. It does not know the name at all.
- Whether the program has enough memory | Running out of memory gives a different error, called MemoryError.
Q. After `a = 3`, `b = a` and `a = 8`, what is `b`?
+ 3 | Yes. `b = a` put a second label on the 3. Moving the label `a` to 8 later does not move `b`.
- 8 | That would be true if the two names were tied together. They only pointed at the same value for a moment.
- Nothing, because `a` was taken away from it | The label `b` is still on the 3. Moving `a` does not take anything away from `b`.
:::
