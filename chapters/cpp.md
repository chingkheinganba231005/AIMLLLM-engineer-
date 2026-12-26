---
needs: functions, inside-the-machine, how-gpus-work
---
Programs for graphics cards are written in a language called ==C++==, with a few additional words for the GPU. C++ is about forty years old, very large and full of dark corners, and many people spend their whole lives with it. We need only a small part. After this chapter you will be able to read and write CUDA programs, and also to understand the inside of libraries such as PyTorch, whose fast parts are written in C++.

If you know Python, you know most of the ideas already. What is new is that you have to say things that Python decides for you, such as the kind of each variable and what happens to the memory.

## The first program

```cpp made
#include <iostream>

int main() {
    int count = 3;
    double price = 49.5;
    for (int i = 1; i <= count; i++) {
        std::cout << i << " tickets cost " << i * price << "\n";
    }
    return 0;
}
```

Let us compare this with Python. A program begins with the function `main`. The first line fetches a part of the standard library, like `import`. Each variable gets a type when it is created. `int` is a whole number and `double` is a decimal number with 64 bits. For neural networks you will mostly see `float`, which has 32 bits.

Groups of lines are not marked by their distance from the left edge but by curly brackets, and each command ends with a semicolon. The loop has three parts, namely the start, the condition for going on, and what happens after each round. The expression `i++` means that `i` grows by one.

A C++ program can't be run directly. A program called the ==compiler== first translates it completely into the language of the processor.

```sh
g++ -std=c++20 -O2 tickets.cpp -o tickets
./tickets
```

The part `-O2` tells the compiler to make the program fast. This translation is the reason why C++ is often a hundred times faster than plain Python. The compiler knows all the types in advance, and so it can plan everything before the program starts. It also finds many mistakes at this moment that Python would only notice when it reaches the line.

## Functions and arrays

A function says which types it takes and which type it gives back. If it gives nothing back, you write `void`.

```cpp made
#include <cstdio>
#include <vector>

float mean(const std::vector<float>& x) {
    float sum = 0.0f;
    for (float v : x) sum += v;
    return sum / x.size();
}

int main() {
    std::vector<float> marks = {4.0f, 7.0f, 8.5f};
    marks.push_back(6.5f);
    printf("%zu marks, mean %.2f\n", marks.size(), mean(marks));
}
```

A `std::vector` is a list that can grow, but all its elements have the same type and lie next to each other in memory. The `f` after a number says that it is a `float`. The function `printf` is an older way to print, and in CUDA programs you will see it often. The signs beginning with `%` are places for the values.

Look at `const std::vector<float>& x`. The sign `&` makes a ==reference==. The function gets the original list and not a copy of it, and copying a list with a million numbers would be a waste. The word `const` is a promise that the function won't change it.

## Pointers

Now we come to the part that has the worst reputation, and that you need most for CUDA. The memory of a computer is a very long row of boxes, and each box has a number, its address. A ==pointer== is a variable that contains such an address. It doesn't hold the value itself, but it knows where the value lies.

You can picture a piece of paper with the number of a hotel room. The paper is not the guest. But with the paper you can go to the room and find the guest there, and you can also give copies of the paper to other people.

::: fig memory
Eight boxes of memory. Move the pointer and write through it.
:::

```cpp made
#include <cstdio>

int main() {
    float a[4] = {1.5f, 2.5f, 3.5f, 4.5f};
    float* p = &a[0];          // p holds the address of the first number

    printf("%.1f\n", *p);      // go to the address and look
    p = p + 2;                 // two numbers further
    printf("%.1f\n", *p);
    *p = 100.0f;               // write through the pointer
    printf("%.1f %.1f %.1f %.1f\n", a[0], a[1], a[2], a[3]);
    printf("%.1f\n", p[1]);    // the same as *(p + 1)
}
```

There are three things to remember. `float*` is the type "address of a float". With `&` in front of a variable you get its address. And with `*` in front of a pointer you go to the address and use what is there.

An array and a pointer are close relatives. If `p` points to the first element, then `p[3]` means "go three elements further and look". The computer doesn't check whether there is still anything there. If your array has four elements and you write to `p[10]`, you write into some other part of the memory. Perhaps the program crashes, or perhaps a different variable has a strange value ten minutes later. This is the most common and the most annoying mistake in C++.

## Memory that you ask for

Normal variables live on the ==stack==. They appear when a function begins and disappear when it ends. The stack is fast but small. For large amounts, or for things that should live longer than a function, you ask the system for memory on the ==heap==. In C++ this is done with `new`, and then you have to give it back with `delete`.

```cpp
float* data = new float[1000000];   // ask for memory
data[0] = 3.0f;
delete[] data;                      // give it back
```

If you forget the last line, the memory stays occupied until the program ends. This is called a memory leak. If you use the memory after you have given it back, anything can happen. In modern C++ you let an object do this work. A `std::vector` asks for its memory when it is created and gives it back by itself when it disappears. So write `std::vector<float> data(1000000)`, and you never have to think about it.

On the graphics card you will do it by hand again, with the functions `cudaMalloc` and `cudaFree`.

## Tables in a row

A matrix has rows and columns, but the memory has only one direction. So the rows are written one after another. To find the element in row `i` and column `j`, you skip `i` complete rows and then go `j` further.

$$\text{place} = i \cdot \text{columns} + j$$

You know this from [[numpy]], where it was called row-major order. In CUDA programs, you will write this formula yourself all the time. Here is a matrix multiplication in which everything comes together.

```cpp made
#include <cstdio>
#include <vector>

// C = A * B, all of them n by n
void multiply(const float* A, const float* B, float* C, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;
            for (int k = 0; k < n; k++)
                sum += A[i * n + k] * B[k * n + j];
            C[i * n + j] = sum;
        }
}

int main() {
    std::vector<float> A = {1, 2, 3, 4}, B = {5, 6, 7, 8}, C(4);
    multiply(A.data(), B.data(), C.data(), 2);
    printf("%g %g\n%g %g\n", C[0], C[1], C[2], C[3]);
}
```

The function takes only pointers and the size, because this is the form in which a GPU gets its data. With `A.data()` you get the pointer to the first element of a vector.

## The order of the loops

In [[inside-the-machine]] you learned that the memory delivers whole lines of neighbouring numbers. In the program above, the inner loop goes down a column of B, and so each step jumps a whole row further in memory. If you swap the two inner loops, it goes along the rows, and the program does exactly the same calculations.

```cpp made
#include <chrono>
#include <cstdio>
#include <vector>

int main() {
    const int n = 700;
    std::vector<float> A(n * n, 1.0f), B(n * n, 2.0f), C(n * n), D(n * n);
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    auto t0 = now();
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            for (int k = 0; k < n; k++)
                C[i * n + j] += A[i * n + k] * B[k * n + j];
    auto t1 = now();
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++)
            for (int j = 0; j < n; j++)
                D[i * n + j] += A[i * n + k] * B[k * n + j];
    auto t2 = now();
    printf("i, j, k: %.0f ms\n", ms(t0, t1));
    printf("i, k, j: %.0f ms\n", ms(t1, t2));
    printf("same result: %s\n", C == D ? "yes" : "no");
}
```

Only the order of the loops is different. On a GPU, the way in which you walk through the memory matters even more.

The program also shows two useful things. With `auto` you let the compiler find out the type by itself. And the part that begins with `[]` is a small function without a name, like `lambda` in Python.

## Structures and templates

A `struct` puts several values together under one name, like a small class.

```cpp made
#include <cstdio>

struct Point {
    float x, y;
    float length2() const { return x * x + y * y; }
};

template <typename T>
T larger(T a, T b) { return a > b ? a : b; }

int main() {
    Point p{3.0f, 4.0f};
    printf("%.1f\n", p.length2());
    printf("%d %.2f\n", larger(3, 8), larger(2.5, 1.0));
}
```

A ==template== is a function in which the type is left open. The compiler makes a version for `int` and another one for `double` when it sees that you need them. In fast libraries you find templates everywhere, because the same calculation is needed for 32, 16 and 8 bits. The expression `a > b ? a : b` is a short form of an `if`. It means "if `a` is larger than `b`, then `a`, otherwise `b`".

## Reading error messages

The messages of the C++ compiler can be very long, and for templates they fill whole pages. Read only the first error, repair it, and compile again. The others are often only a consequence of it. If the program crashes with "Segmentation fault", it has touched memory that it isn't allowed to touch, nearly always because of a wrong index. Compile it once with `-g -fsanitize=address`, and it will tell you the line in which this happened.

::: try
What does this program print? Work it out on paper before you look.

```cpp
int a[5] = {10, 20, 30, 40, 50};
int* p = a + 1;
int* q = &a[4];
printf("%d %d %d %ld\n", *p, p[2], *(q - 1), (long)(q - p));
```
---
The pointer `p` points to 20. Two places further there is 40. One place before `q` there is 40 as well. And the difference of two pointers is the number of elements between them, which is 3.

```cpp made
#include <cstdio>

int main() {
    int a[5] = {10, 20, 30, 40, 50};
    int* p = a + 1;
    int* q = &a[4];
    printf("%d %d %d %ld\n", *p, p[2], *(q - 1), (long)(q - p));
}
```
:::

::: quiz
Q. What does the variable `p` contain after `float* p = &x;`?
+ The address of `x` | Yes. With `*p` you get to the value itself.
- The value of `x` | It only knows where the value lies.
- A copy of `x` | Nothing is copied. If you write to `*p`, then `x` changes.
Q. A matrix with 100 columns lies in memory row by row. Where is the element in row 3 and column 7, if we count from 0?
+ At place 307 | Yes, $3 \cdot 100 + 7$.
- At place 703 | You have mixed up the row and the column.
- At place 21 | The two numbers aren't multiplied with each other.
Q. Your array has 10 elements, and you write to element 15. What does C++ do?
+ It writes somewhere into the memory, and anything can happen | Yes. There is no check, and this makes such mistakes hard to find.
- It makes the array larger | Python lists don't do this either, and C++ doesn't even warn you.
- It always stops with an error message | You are lucky if this happens.
Q. Why is a compiled program faster than plain Python?
+ The types are known in advance, and everything is translated into the language of the processor before the start | Yes. Python has to look up the type of each value again and again.
- It uses more cores | It uses one, as long as you don't ask for more.
- It leaves out the parts that aren't important | It does everything that you have written.
:::
