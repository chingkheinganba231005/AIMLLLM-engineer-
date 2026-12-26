A computer is a machine that follows instructions. You give it a list of small steps, and it carries them out one after another, very quickly and without ever getting bored. That list of steps is called a ==program==.

This can be hard to believe when you look at what computers do today. They show films, they help to fly planes, and they hold conversations with us. But if you could slow any of them down enough to watch, you would see the same thing every time. A small part of the machine reads one instruction, does what it says, and then reads the next one. The large language models at the end of this book work in this way too, and the only difference is that they need a very large number of instructions.

In this chapter we will look at the parts of the machine that a programmer needs to know about, and then we will watch a tiny program run. You don't have to remember every name. What I would like you to take away is a picture in your head, so that later on, when one of your programs is slow or runs out of memory, you will know which part of the machine is in trouble.

## The three parts of the machine

Imagine a cook working in the kitchen of a restaurant. The cook stands at a worktop, and the worktop has room for a few bowls and some ingredients. Behind the kitchen there is a store room, which is much bigger, and that is where all the food is kept. The cook can reach anything on the worktop straight away. Getting something from the store room means walking there and back, which takes a while, so a good cook first brings over what is needed for the next dish and then works from the worktop.

A computer is arranged in almost the same way.

::: fig kitchen
The processor works on what is in memory. Anything that is only in storage has to be brought into memory first.
:::

The cook is the ==processor==, which people also call the CPU (short for central processing unit). It is the part that follows the instructions. The worktop is the ==memory==, also called RAM. A program keeps the things it is working on here, because the processor can reach them quickly. The store room is the ==storage==, which means the disk or the flash chip where your photos, documents and apps are kept. Storage is large and cheap, but it is slow to reach.

There is one more difference between the worktop and the store room, and it catches everybody out at some point. Memory is wiped clean when the power goes off, while storage keeps whatever you put there. If you write an essay and the computer crashes before you press save, the essay is gone because it was only on the worktop.

## Everything is stored as numbers

You can picture memory as a very long row of small boxes. Every box has an address, which is its position in the row, in the same way that every house on a street has a number. Every box can hold one small number between 0 and 255, and the space for one such number is called a ==byte==. A laptop with 16 gigabytes of memory has about 16 billion of these boxes.

The strange limit of 255 comes from how a box is built. Inside each box there are eight tiny switches, and each switch can only be on or off. We write on as 1 and off as 0, and we call one switch a ==bit==. Each switch has its own value. The first is worth 128, the next is worth 64, and then come 32, 16, 8, 4, 2 and 1. To find out which number is in the box, you add up the values of all the switches that are on. When every switch is off you get 0, and when every switch is on you get 255.

::: fig switches
One byte. Tap a switch to turn it on or off. Can you make the number 100?
:::

This way of writing numbers is called ==binary==. We people count in tens, most likely because we have ten fingers. A computer counts in twos, because a switch has two positions.

You may be wondering how a box that only holds a number can store a word or a photo. It works because people sat down and agreed on codes. For letters there is a table which says that capital A is 65, capital B is 66, small a is 97, small b is 98 and so on. So when you type the word Cab, the computer stores the numbers 67, 97 and 98. A photo is stored as a grid of small dots with three numbers for each dot, and those numbers say how much red, green and blue light the dot should give. A song is a long list of numbers that say where the speaker should be at each moment.

::: fig letters
Type a short word and you will see the number for each letter, with its eight switches underneath.
:::

This is worth keeping in mind for the rest of the book, because a machine learning model can do nothing except arithmetic. It can work with language and pictures only because they had already been turned into numbers before the model saw them.

People measure large amounts of memory in thousands, millions and billions of bytes. The table below gives you a rough feeling for the sizes.

| Name | About how many bytes | What fits in it |
|---|---|---|
| Kilobyte (KB) | a thousand | half a page of plain text |
| Megabyte (MB) | a million | a long book of plain text |
| Gigabyte (GB) | a billion | a few hundred photos from a phone |
| Terabyte (TB) | a thousand billion | all the files on a large laptop disk |

A language model that you can run on a good laptop takes up around 5 to 20 gigabytes, and the largest ones take up many hundreds. We will work out where those sizes come from in [[scaling-laws]].

## What an instruction looks like

The processor doesn't understand English, and it doesn't understand Python either. It only understands a small set of very basic instructions. One of them might say "pick up the number in box 0". Another might say "add the number in box 1 to the one you are holding". While it works, the processor keeps a few numbers in places of its own that are called ==registers==, and you can think of those as the cook's hands.

Here is a very small machine with six boxes of memory. Box 0 holds the price of a cup of tea and box 1 holds the price of a samosa, and the program adds the two prices together. Press Next to let the processor carry out one instruction at a time, and watch where the numbers go.

::: fig toycpu
A program is a list of instructions, and the processor works through it from the top.
:::

Adding two prices took four instructions, and a useful program needs far more than four. This is fine, because a processor gets through a few billion of them every second. It is difficult to imagine how many a billion is, so here is one way to feel it. If you counted out loud, one number every second, and never stopped to eat or sleep, you would reach a billion after almost 32 years. The processor in your phone counts past that before you have finished saying "one".

## Why we write programs in Python

Writing a program as a list of instructions about boxes is slow work, and it is easy to get wrong. So people invented programming languages, which let us write something much closer to what we mean. In the language called Python, the program from the figure looks like this.

```py run
tea = 15
samosa = 12
total = tea + samosa
print(total)
```

This is a real program, and it runs here on the page. Press the Run button once to see it work. After that, tap on one of the prices, change it to another number, and run it again. You will find small programs like this one all through the book, and changing them is the best way to learn what they do. You can't break anything by trying.

When you run a Python program, another program called the ==interpreter== reads your lines one at a time and takes care of all the boxes and registers for you. Some other languages, such as C++, use a ==compiler==. A compiler translates your whole program into instructions for the processor first, and it gives you a file that you can run later as many times as you like. Python's way is easier to work with, and the C++ way gives you a faster program. We will write Python for most of this book, and we will come back to C++ in [[cpp]], when speed becomes the main thing we care about.

## The program that looks after all the others

At this moment your phone or computer is running many programs together. One is showing you this page, another is listening for new messages, and another is watching the battery. They all have to share one machine, so there has to be somebody in charge. That somebody is a program as well, and it is called the ==operating system==. Windows, macOS, Linux, Android and iOS are all operating systems.

When you open an app, the operating system copies it from storage into memory, gives it some memory of its own, and lets the processor start on the first instruction. A program that is running like this is called a ==process==. The operating system also takes care that one process cannot write into the memory of another. Without that, a mistake in a game could spoil the letter you were writing.

Most machine learning work happens on Linux, so we will spend some time with it in [[terminal]]. Before that you need to learn how to write programs, and that is what the next chapter is about.

::: quiz
Q. You are typing a letter and have not saved it yet. Where is the letter?
+ In memory | Yes. It moves to storage only when it is saved, and this is why it is lost if the power goes off before that.
- In storage | Storage is where it goes when you save it. Until then it is only in memory.
- In the processor | The processor holds only a few numbers at a time, in its registers. A letter would not fit there.
Q. Two switches of a byte are on, the one worth 64 and the one worth 1. Every other switch is off. Which number is in the box?
+ 65 | Yes. You add the values of the switches that are on, and 64 + 1 is 65. It is also the code for a capital A.
- 2 | Two switches are on, but each one has its own value, so counting them is not enough. You have to add the values, 64 and 1.
- 641 | The values are added together. They are not written next to each other.
Q. Why does a computer count in twos?
+ Its memory is made of switches with two positions | Yes. A switch is either on or off, so every number has to be built out of ones and zeros.
- Counting in twos is faster to read for people | It is harder for people to read. It suits the machine because a switch has two positions.
- A processor has two registers for its numbers | The number of registers has nothing to do with it. The reason is that each switch has two positions.
Q. What does an interpreter do?
+ It reads your program line by line and carries it out | Yes. You write Python, and the interpreter deals with the processor and the memory for you.
- It translates your whole program into a file before anything runs | That describes a compiler, which is what languages like C++ use.
- It decides which programs may use the processor and the memory | That is the job of the operating system.
Q. A model is said to work with pictures. What does it really receive?
+ A long list of numbers | Yes. Each dot of the picture is three numbers, for red, green and blue, and a model can do arithmetic with those.
- The picture itself, in the way that we see it | A computer has no such thing. Inside the machine, a picture is stored as numbers and nothing else.
- A description of the picture in words | Nobody has described it in words. The model gets the numbers for the dots, and a description would have to be turned into numbers too.
:::
