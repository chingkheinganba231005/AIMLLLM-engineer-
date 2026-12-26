---
needs: decisions-and-loops
---
When somebody in your family asks you to make tea, they say "please make tea". They don't tell you to fill the pot, light the stove, wait for the water and add the leaves, because you learned those steps once and now the whole job has a short name. If two people want tea at different times of the day, the same few words are enough each time.

Functions do this for programs. You write down the steps once and give them a name, and after that you only need to use the name. You have already been using functions that other people wrote, such as `print`, `type` and `range`. In this chapter you will write your own.

## Writing one

```py run
def greet(name):
    print(f"Good morning, {name}")
    print("Did you sleep well?")

greet("Leima")
greet("Tomba")
```

The word `def` is short for "define". After it comes the name of the function, and then a pair of brackets with the names of the things that the function needs to be told. Such a name is called a ==parameter==. The lines that are pushed in by four spaces are the work itself.

When Python reads the `def` part, it doesn't do the work yet. It only learns what `greet` means. The work happens when you write `greet("Leima")`, and we say that you ==call== the function. The value that you hand over in the brackets, here `"Leima"`, is called an ==argument==. While the function runs, the parameter `name` is a label on that value. The second call runs the same lines again with a different value.

## Handing back an answer

Showing something on the screen is not always what you want. Most functions work something out and hand the answer back to whoever asked for it. The word for this is `return`.

```py run
def fare(km):
    cost = 29
    if km > 2:
        cost = cost + (km - 2) * 10.5
    return cost

going = fare(6)
coming = fare(9)
print(f"Both trips together cost {going + coming:.2f}")
```

This function works out the price of a taxi ride. The first two kilometres cost 29 dollars, and every kilometre after that costs 10.50. The call `fare(6)` is replaced by the number that comes back, so `going` becomes 71.0, and you can carry on calculating with it.

::: fig machine
A function is like a small machine. A value goes in on the left, the work is done where you can't see it, and an answer comes out on the right.
:::

People who are new to programming often mix up `print` and `return`, so let us be careful here. `print` puts text on the screen for a person to read, and the program itself gets nothing from it. `return` hands a value back to the program, and nothing appears on the screen. If `fare` printed the cost and did not return it, you could see both prices, but you could not add them. A function that has no `return` line hands back a special value called `None`, which is Python's way of saying "nothing".

As soon as Python reaches a `return`, the function is over, even when there are more lines below. You can use this to deal with special cases early and get them out of the way.

## What happens inside stays inside

When a function runs, it gets a sheet of scrap paper of its own for its names. When it is done, the paper is thrown away. Step through this program and watch the names appear and disappear.

```py trace
def add_tax(price):
    total = price * 1.1
    return total

total = 500
paid = add_tax(200)
print(total, paid)
```

There are two different variables called `total` here. One belongs to the main program, and the other one lives on the scrap paper of `add_tax`. Setting the inner one to 220 did not touch the outer one, which is still 500 at the end. A name that lives inside a function is called a ==local variable==.

At first this may look like a trap, but it is a great help. It means that you can write a function without knowing which names the rest of the program uses, and you can use somebody else's function without checking the names in it. A function can look at names from outside when it has none of its own with that spelling, but it is better not to depend on this. If a function needs something, pass it in as an argument, so that everybody can see what the function depends on.

## Functions that use other functions

A function may call another function. Python then puts the first one on hold, does the second one, and comes back to the place where it left off.

```py trace
def square(x):
    return x * x

def distance(a, b):
    across = square(a)
    up = square(b)
    return (across + up) ** 0.5

print(distance(3, 4))
```

While `square` is running, `distance` is waiting with its half-finished work. If `square` called a third function, then two would be waiting. Python keeps track of who is waiting for whom with a list that is called the ==call stack==. It works like a pile of plates. Each new call puts a plate on top, and only the top one is being worked on. When you see a long error message with many "File ... line ..." parts, you are looking at this pile at the moment the program broke. The last part is the place where it broke, and the parts above it show how the program got there.

## Making functions pleasant to use

A parameter can have a value that is used when the caller doesn't give one.

```py run
def power(base, exponent=2):
    return base ** exponent

print(power(5))
print(power(5, 3))
print(power(exponent=4, base=2))
```

The last line shows another thing you can do. If you write the names of the parameters in the call, the order no longer matters, and the reader can see what each number is for. A call like `train(model, 0.001, 32, 10)` tells the reader very little, while `train(model, learning_rate=0.001, batch_size=32, epochs=10)` can be read without looking anything up. In machine learning code you will see the second style nearly everywhere.

A function can also hand back several values at once, separated by commas, and the caller can give each of them a name.

```py run
def smallest_and_largest(numbers):
    """Return the smallest and the largest number in a list."""
    small = big = numbers[0]
    for n in numbers:
        if n < small:
            small = n
        if n > big:
            big = n
    return small, big

low, high = smallest_and_largest([31, 28, 35, 26, 33])
print(low, high)
```

The text in triple quotation marks under the `def` line is a ==docstring==. It says what the function is for. Tools can read it, and `help(smallest_and_largest)` will show it to you.

## A function is a value too

You can put a label on a number or on a piece of text, and you can also put one on a function. If you leave out the brackets, you are talking about the function itself and you are not calling it.

```py run
def double(x):
    return 2 * x

def twice(work, value):
    return work(work(value))

print(twice(double, 5))
print(twice(lambda x: x + 100, 5))
```

The function `twice` receives another function under the name `work` and uses it two times. In the last line I did not bother to give a name to the function I handed over. A `lambda` is a very short function without a name. The part before the colon is the parameter, and the part after it is what gets returned.

You may not see the use of this yet. It becomes very natural later on. When you train a model, you hand the training program a function that measures how wrong the model is, and the training program calls it thousands of times without knowing anything about what is inside.

## How to cut a program into functions

There is no fixed rule, but some advice has worked well for many people. Give each function one job, and give it a name that says what the job is. If you have trouble finding a name without the word "and" in it, the function is probably doing two jobs. When you catch yourself copying lines from one place to another, turn them into a function, because one day you will find a mistake in those lines, and you will only want to mend it once. And try to keep functions short enough that you can see the whole of one on your screen.

::: try
A number is called prime if it is greater than 1 and nothing divides it except 1 and itself. Write a function `is_prime(n)` that returns `True` or `False`, and then use it to print all the primes below 30.

```py run
def is_prime(n):
    # your code here
    return False

for n in range(30):
    if is_prime(n):
        print(n)
```
---
As soon as we find something that divides `n`, we know the answer and can return at once. If the loop ends without finding anything, `n` is prime.

```py run
def is_prime(n):
    if n < 2:
        return False
    for d in range(2, n):
        if n % d == 0:
            return False
    return True

print([n for n in range(30) if is_prime(n)])
```

The last line uses a short way of building a list that you will meet in [[more-python]].
:::

::: quiz
Q. A function prints its answer but has no `return`. You write `x = that_function()`. What is `x`?
+ `None` | Yes. The answer was shown on the screen, but nothing was handed back to the program.
- The answer that was printed | Printing only puts text on the screen. To get the value into `x`, the function has to return it.
- An empty piece of text | A function without a `return` gives back `None`, which is a special value of its own and not a piece of text.
Q. When does the code inside a `def` run?
+ Each time the function is called | Yes. The `def` lines only teach Python what the name means.
- Once, when Python reads the `def` lines | At that point Python only remembers the steps. It carries them out when you call the function.
- At the end of the program | It runs when you call it, and that can be anywhere, many times or never.
Q. The main program has `n = 5`. A function sets its own `n = 9` and returns. What is `n` in the main program now?
+ 5 | Yes. The function has its own scrap paper for names, and it was thrown away when the function ended.
- 9 | The `n` inside the function is a different variable that happens to have the same name.
- `None`, because the function has ended | The local `n` is gone, but the one in the main program was never touched.
Q. What is the difference between `f` and `f()`?
+ `f` is the function itself, and `f()` calls it and gives you what it returns | Yes. Without the brackets you can hand the function to somebody else to use.
- There is no difference if the function has no parameters | You still need the brackets to call it. Without them nothing is run.
- `f` runs the function without printing, and `f()` runs it and prints | Whether anything is printed depends on the code inside. Without brackets the function does not run at all.
:::
