---
needs: text-files-errors
---
Think of everything your phone knows about one song. It has a title, a singer, a length and a number that says how often you have played it. There are also things that you can do with a song, such as play it, pause it or add it to a playlist. The facts and the actions belong together, and it would be awkward to keep them in separate places.

A ==class== lets you describe such a thing once, with its facts and its actions, and after that you can make as many of them as you like. Python itself is full of classes. Every string and every list you have used was made from a class, and the methods like `append` and `split` are the actions that the class describes. In machine learning, a model is almost always written as a class, because it has facts to remember (the numbers it has learned) and things to do (making a prediction).

## A form and the filled-in copies

Imagine an office with a printed form for bank accounts. The form has a line for the owner's name and a line for the balance. The form itself is not an account. When somebody opens an account, the clerk takes a fresh copy and fills it in, and from then on that copy is changed whenever money comes in or goes out. The class is the form, and each filled-in copy is called an ==object==.

```py run
class Account:
    def __init__(self, owner, balance=0):
        self.owner = owner
        self.balance = balance

    def deposit(self, amount):
        self.balance = self.balance + amount

    def report(self):
        print(f"{self.owner} has {self.balance}")

a = Account("Leima", 100)
b = Account("Sana")
a.deposit(50)
a.report()
b.report()
```

There is a lot that is new here, so let us go through it slowly.

The functions inside the class are its methods. The one with the odd name `__init__` is run by Python every time a new object is made, and its job is to fill in the form. When you write `Account("Leima", 100)`, Python makes an empty object and calls `__init__` with it, together with the name and the 100.

The first parameter of every method is called `self`, and it stands for the object that the method was called on. When you write `a.deposit(50)`, Python runs `deposit` with `self` being `a` and `amount` being 50. When you write `b.report()`, `self` is `b`. This is how one piece of code can work for a thousand accounts.

The names with `self.` in front, such as `self.balance`, are kept inside the object. They are called ==attributes==. A normal local variable disappears when the function ends, but an attribute stays as long as the object is there, so the object remembers its balance from one call to the next.

Step through a shorter version and watch the two objects change.

```py trace
class Account:
    def __init__(self, owner):
        self.owner = owner
        self.balance = 0

    def deposit(self, amount):
        self.balance += amount

a = Account("Leima")
b = Account("Sana")
a.deposit(50)
b.deposit(20)
a.deposit(5)
```

::: fig objects
One class and the objects made from it. Every object has the same lines on its form, but the values are its own. Tap an object to put 10 into it.
:::

## Why this is better than loose variables

You could do all of this with dictionaries and ordinary functions, and for a small program that is fine. The advantage of a class shows when the program grows. All the code that is allowed to change a balance is in one place. If the bank decides that nobody may take out more than they have, you add the rule in one method, and it holds for the whole program.

```py run
class Account:
    def __init__(self, owner, balance=0):
        self.owner = owner
        self.balance = balance

    def withdraw(self, amount):
        if amount > self.balance:
            raise ValueError(f"{self.owner} has only {self.balance}")
        self.balance -= amount

a = Account("Leima", 100)
a.withdraw(30)
print(a.balance)
```

Another advantage is that the people who use your class don't need to know how it works inside. They can read the names of the methods and get on with their work, in the same way that you use `append` without knowing how a list is stored.

## Teaching your objects to behave like Python's own

If you print an object, you get something ugly like `<__main__.Account object at 0x7f...>`. Python doesn't know what you would like to see, so you have to tell it. There is a set of methods with two underscores on each side of the name, and Python calls them at special moments.

```py run
class Playlist:
    def __init__(self, songs):
        self.songs = songs

    def __repr__(self):
        return f"Playlist of {len(self.songs)} songs"

    def __len__(self):
        return len(self.songs)

    def __getitem__(self, i):
        return self.songs[i]

p = Playlist(["Sanaleibak", "Yaosang", "Thabal"])
print(p)
print(len(p))
print(p[1])
```

`print(p)` uses `__repr__`, `len(p)` uses `__len__`, and `p[1]` uses `__getitem__`. Later on, when you write a dataset for PyTorch, you will write a class with exactly those last two methods, and PyTorch will use them to find out how many examples there are and to fetch them one by one.

Another one that you will meet is `__call__`. If a class has it, you can use its objects as if they were functions. This is how PyTorch lets you write `model(x)`, even though `model` is an object.

```py run
class Adder:
    def __init__(self, n):
        self.n = n

    def __call__(self, x):
        return x + self.n

add_five = Adder(5)
print(add_five(10))
```

## A class that builds on another one

Sometimes one thing is a special kind of another thing. A savings account is an account that also earns interest. You don't want to write all the account code a second time, so you let the new class take over everything from the old one, and then you add what is different. This is called ==inheritance==.

```py run
class Savings(Account):
    def __init__(self, owner, balance=0, rate=0.03):
        super().__init__(owner, balance)
        self.rate = rate

    def add_interest(self):
        self.balance += self.balance * self.rate

s = Savings("Tomba", 200)
s.withdraw(100)
s.add_interest()
print(s.balance)
```

The name in brackets after `class Savings` says which class it builds on. `Savings` never mentions `withdraw`, but it has it, because it got it from `Account`. The line with `super()` calls the `__init__` of the older class, so that the owner and the balance are filled in as before. If you forget that line, the object has no balance, and the first method that needs one will fail. Many people have spent time looking for a strange error in their neural network that came from a missing `super().__init__()`.

If the new class has a method with the same name as one in the old class, the new one is used. This makes something useful possible. You can write several classes that all have a method with the same name, and then the rest of the program doesn't need to know which one it is dealing with.

```py run
class AlwaysMean:
    def fit(self, y):
        self.guess = sum(y) / len(y)
    def predict(self):
        return self.guess

class AlwaysLast:
    def fit(self, y):
        self.guess = y[-1]
    def predict(self):
        return self.guess

for model in [AlwaysMean(), AlwaysLast()]:
    model.fit([10, 12, 17])
    print(type(model).__name__, model.predict())
```

These are two very simple models that try to guess the next number. The loop treats both of them in the same way, because both have `fit` and `predict`. The library scikit-learn, which you will use in part 3, has more than a hundred models, and nearly all of them have these two methods. Once you know how to use one, you know how to use the rest.

Inheritance is easy to overdo. If you find yourself building a class on a class on a class, it becomes hard to see where anything comes from. Often it is better for an object to have another object as one of its attributes. A car has an engine, and it isn't a kind of engine.

## A shorter way for plain records

Many classes only hold a few values together, and writing the `__init__` for them is dull work. Python can write it for you.

```py run
from dataclasses import dataclass

@dataclass
class Settings:
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 10

s = Settings(batch_size=64)
print(s)
print(s.epochs)
```

The word after each colon says which type the value should have, and the value after the equals sign is used when you don't give one. You also get a sensible `__repr__` for free. The settings of a training run are often kept in a class like this, because a misspelled name gives an error straight away, while a misspelled key in a dictionary may go unnoticed.

::: try
Write a class `Counter2` that counts things. It should have a method `add(thing)`, and a method `most_common()` that returns the thing that was added most often. Then use it to find the most common letter in a sentence.

```py run
class Counter2:
    def __init__(self):
        self.counts = {}
    # your methods here
```
---
```py run
class Counter2:
    def __init__(self):
        self.counts = {}

    def add(self, thing):
        self.counts[thing] = self.counts.get(thing, 0) + 1

    def most_common(self):
        best = None
        for thing, n in self.counts.items():
            if best is None or n > self.counts[best]:
                best = thing
        return best

c = Counter2()
for letter in "the rain in spain":
    if letter != " ":
        c.add(letter)
print(c.most_common(), c.counts[c.most_common()])
```

Python already has a class like this, called `collections.Counter`, and in your own work you should use that one.
:::

::: quiz
Q. What is `self` in a method?
+ The object that the method was called on | Yes. In `a.deposit(50)`, `self` is `a`, so the method changes the balance of `a` and of nobody else.
- The class that the method was written in | The class is the form. `self` is one of the filled-in copies.
- A copy of the object, so that the original is safe | It is the object itself. That is why a change to `self.balance` is still there after the method has ended.
Q. When does Python run `__init__`?
+ Every time a new object is made | Yes. It fills in the attributes of the fresh object.
- Once, when Python reads the class | Reading the class only teaches Python what the form looks like. No object exists yet.
- Every time a method is called on the object | If it did, the balance would be set back to its first value again and again.
Q. A class `B(A)` has no `save` method, but `A` has one. What does `B().save()` do?
+ It runs the `save` method from `A` | Yes. A class gets all the methods of the class it builds on, unless it has its own version.
- It gives an error, because `B` has no `save` | Python looks in `B` first, doesn't find it, and then looks in `A`.
- It makes an object of `A` and saves that one | No second object is made. The method from `A` runs with the `B` object as `self`.
Q. Which method lets you write `len(thing)` for your own objects?
+ `__len__` | Yes. Python calls it whenever somebody uses `len` on the object.
- `length` | You may write such a method, but `len()` will not know about it.
- `__getitem__` | That one is for square brackets, as in `thing[0]`.
:::
