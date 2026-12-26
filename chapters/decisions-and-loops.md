---
needs: first-python
---
The programs in the last chapter always did the same thing. They started at the top, ran every line once, and stopped at the bottom. Two things are still missing. We would like a program to do different things in different situations, and we would like it to repeat a piece of work without us writing the lines again and again. Once you have both of these, you can write any program at all. Everything that comes later only makes it easier to write or faster to run.

## Questions with a yes or no answer

A computer makes a decision by asking a question that can only be answered with yes or no. In Python, yes is `True` and no is `False`, and those are the bool values from the last chapter. You get them by comparing things.

```py run
age = 17
print(age > 12)
print(age >= 18)
print(age == 17)
print(age != 17)
```

Most of these signs look like the ones from school. The sign `>=` means "greater than or equal to". The sign `!=` means "not equal to". The one to be careful with is `==`, which asks whether two things are equal. It needs two equals signs because a single one already has another job, which is giving a name to a value. Everyone mixes them up now and then.

You can also join questions together with the words `and`, `or` and `not`. With `and`, the answer is `True` only when both sides are true. With `or`, one true side is enough. The word `not` turns the answer around.

```py run
height = 150
with_parent = True
print(height > 140 and with_parent)
print(height > 160 or with_parent)
print(not with_parent)
```

## Doing something only sometimes

To act on the answer to a question, you use `if`.

```py run
temperature = 31
if temperature > 28:
    print("Turn on the fan")
    print("Drink some water")
print("Have a nice day")
```

Look at the shape of this program. The line with `if` ends in a colon, and the two lines after it start with four spaces. Those spaces are how Python knows which lines belong to the `if`. The two lines run only when the answer is `True`. The last line has no spaces in front of it, so it doesn't belong to the `if`, and it always runs. Change the temperature to 20 and run it again to see this.

Many languages use brackets to mark which lines belong together, and in those languages the spaces are only there to look tidy. In Python the spaces are part of the meaning, so if you get them wrong, the program will do something else or it won't run.

Often there is something to do in the other case as well, and for that there is `else`. When there are more than two cases, you can put `elif` between them, which is short for "else if".

```py run
marks = 72
if marks >= 80:
    grade = "A"
elif marks >= 60:
    grade = "B"
elif marks >= 40:
    grade = "C"
else:
    grade = "F"
print(grade)
```

Python goes down the list and stops at the first question whose answer is `True`. It runs the lines under that question and skips all the rest. This means that the order matters. A student with 90 marks also has more than 60 marks and more than 40 marks, but the first question already caught them, so Python never asks the others.

::: fig grades
Move the slider and follow the path that Python takes. It leaves the list at the first question that is true.
:::

What would happen if we asked about 40 first? Then everybody with 40 marks or more would get a C, and nobody would ever get an A or a B. Python would not complain, because there is nothing wrong with the program as far as Python can see. Mistakes like this one, where the program runs well and gives a wrong answer, are harder to find than the ones that produce an error message.

## Repeating while something is true

Suppose you put 1000 dollars in a bank that pays 5 percent every year, and you would like to know how many years it takes until the money has doubled. You could write one line for each year, but you don't know how many lines you need. A ==loop== solves this. It is a piece of a program that runs again and again.

```py trace
money = 1000
years = 0
while money < 1300:
    money = money * 1.05
    years = years + 1
print(years)
```

The word `while` works like an `if` that goes back to the question when it is done. Python asks whether the money is less than 1300. If the answer is yes, it runs the lines that belong to the loop and then goes back up and asks again. Once the answer is no, it leaves the loop and carries on below. I used 1300 in the box above so that there are not too many steps to press through. In the box below you can put in 2000 and find the real answer.

```py run
money = 1000
years = 0
while money < 2000:
    money = money * 1.05
    years = years + 1
print(f"After {years} years there is {money:.2f}")
```

Something inside the loop has to change, or else the answer to the question will stay the same for ever. If you forget the line that makes the money grow, the program goes round and round without an end. This is called an infinite loop, and every programmer writes one sooner or later. When it happens on this page, press the Stop button. When it happens on your own computer, hold down the Ctrl key and press C.

## Going through things one by one

Very often you want to do the same thing for every item in a row of items, or you want to do something a certain number of times. For this there is the `for` loop, and in practice you will use it far more than `while`.

```py run
for day in ["Monday", "Tuesday", "Wednesday"]:
    print(f"On {day} I will study")
```

The square brackets hold a ==list==, which is several values kept together in order. We will look at lists properly in [[collections]]. The loop takes the first value out of the list, gives it the name `day`, and runs the line below. Then it does the same with the second value, and then with the third. When the list is finished, so is the loop.

If you want to count, there is a function called `range` that gives you the numbers one at a time.

```py run
for i in range(5):
    print(i)
```

This prints five numbers, but they are 0, 1, 2, 3 and 4. The counting starts at 0, and it stops just before the number you wrote. This feels odd at first. There is a good reason behind it that you will see when we get to positions in a list, and after a few weeks you won't notice it any more. You can also give `range` a place to start and a step. `range(2, 10, 2)` gives 2, 4, 6 and 8, and again the last number, 10, is left out.

## Collecting an answer as you go

There is one pattern that you will see in almost every program in this book. Before the loop you make a variable for the answer. Inside the loop you update it a little for each item. After the loop, the answer is ready.

```py trace
total = 0
for n in [4, 7, 1]:
    total = total + n
print(total)
```

Step through this one slowly and watch how `total` grows. People do the same thing when they add up a shopping bill in their head. They keep one number in mind, and each new price changes it. Later on, when we train a neural network, the total error of the network on a pile of examples will be collected in the same way.

Because `total = total + n` is written so often, there is a shorter form, `total += n`. The two mean the same. There is also `-=`, `*=` and `/=`.

The pattern works for other questions too. To find the largest number in a list, keep the largest one that you have seen so far, and replace it whenever you meet a larger one. To count how many numbers are even, start at zero and add one every time you find an even number.

```py run
numbers = [12, 5, 8, 31, 9, 20]
largest = numbers[0]
even = 0
for n in numbers:
    if n > largest:
        largest = n
    if n % 2 == 0:
        even += 1
print(f"The largest is {largest}, and {even} of them are even")
```

Here the `if` lines are inside the loop, so they are pushed in by four spaces, and the lines that belong to an `if` are pushed in by eight. You can put loops inside loops as well. The inner loop then runs from start to finish every time the outer loop takes one step.

```py run
for row in range(1, 4):
    line = ""
    for column in range(1, 6):
        line += f"{row * column:4}"
    print(line)
```

The outer loop runs three times, the inner loop runs five times for each of those, and so the line in the middle runs fifteen times. Keep this multiplication in mind. When a program is slow, a loop inside a loop is one of the first things to look for, and we will come back to it in [[speed-of-programs]].

## Leaving early, or skipping one

Sometimes you find what you were looking for before the loop is over, and there is no point in going on. The word `break` leaves the loop at once. The word `continue` skips the rest of this round and goes on with the next item.

```py run
for n in range(20, 40):
    if n % 2 == 0:
        continue
    if n % 7 == 0:
        print(f"The first odd number that 7 divides is {n}")
        break
```

Use both of them with some care, because a loop with many ways out is hard to follow. When you can write the same thing with a plain `if`, the plain version is usually better for the reader.

::: try
There is an old game for children. You count upwards from 1, but for every number that can be divided by 3 you say "ping", for every number that can be divided by 5 you say "pong", and for a number that can be divided by both you say "ping pong". Write a program that plays the game up to 20. This is a common first question in job interviews, and what catches people out is the order of the questions.

```py run
for n in range(1, 21):
    print(n)
```
---
Ask about "both" first. If you ask about 3 first, then 15 is caught by that question and never gets as far as the one about both.

```py run
for n in range(1, 21):
    if n % 3 == 0 and n % 5 == 0:
        print("ping pong")
    elif n % 3 == 0:
        print("ping")
    elif n % 5 == 0:
        print("pong")
    else:
        print(n)
```
:::

::: quiz
Q. How many times does the loop `for i in range(3, 7)` run?
+ Four times | Yes. It gives 3, 4, 5 and 6. The last number is always left out.
- Five times | That would be so if 7 were included, but `range` stops just before the second number.
- Seven times | The 7 is where the counting stops. The counting starts at 3.
Q. `x` is 50. The program asks `if x > 10`, then `elif x > 40`, then `else`. Which part runs?
+ Only the part under `x > 10` | Yes. Python stops at the first question that is true, and 50 is greater than 10.
- Only the part under `x > 40` | That question is true as well, but Python never gets to it, because the first question was already true.
- The parts under both questions | An `elif` is only looked at when everything above it was false. To run both parts you would need two separate `if` lines.
Q. A `while` loop never ends. What is the most likely reason?
+ Nothing inside the loop changes the answer to its question | Yes. If the question gives the same answer every time, the loop has no reason to stop.
- The loop has too many lines inside it | The number of lines makes each round slower. It does not stop the loop from ending.
- The question was already false at the start | Then the loop would not run at all. It would be skipped.
Q. What is `total` after this? `total = 1`, then `for n in [2, 3, 4]:` with `total = total * n` inside it
+ 24 | Yes. It goes 1, 2, 6, 24. When you multiply, you start from 1, because multiplying by 0 would keep the answer at 0.
- 9 | That is the sum of the three numbers. The line inside the loop multiplies.
- 4 | That would be the answer if every round started again from 1. The variable keeps its value from one round to the next.
Q. What is the difference between `=` and `==`?
+ `=` gives a name to a value, and `==` asks whether two values are equal | Yes. One is an instruction and the other is a question with a True or False answer.
- They mean the same, but `==` is needed inside loops | They are different everywhere. In an `if` or a `while` you nearly always want the question, `==`.
- `==` compares numbers and `=` compares pieces of text | `==` compares any two values, numbers or text. A single `=` never compares anything.
:::
