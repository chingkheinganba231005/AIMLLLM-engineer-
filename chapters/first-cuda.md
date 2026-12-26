---
needs: cpp, how-gpus-work
---
In this chapter you write your first programs for a graphics card. You will be surprised how little is new. You write an ordinary C++ function that says what one single thread should do. Then you tell the card to run it a million times at once.

You need a graphics card from NVIDIA to run the programs. If you don't have one, use the link below the first program, which opens Google Colab, where you can borrow one. The computer that made this page has no graphics card. So all programs in this book were translated with NVIDIA's own compiler, and their results were checked with a small simulator on an ordinary processor. That is also why you won't find any measured times here.

## What one thread does

Let us add two long lists of numbers. In C++, you would write a loop that goes through all the elements. In CUDA there is no loop. Each thread takes care of a single element, and there are as many threads as elements.

```cpp
__global__ void add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        c[i] = a[i] + b[i];
}
```

Such a function is called a ==kernel==. The word `__global__` tells the compiler that it runs on the card and is started from the normal processor. A kernel can't return a value, so it is always `void`, and it writes its results into the memory.

All threads run the same function. The only thing in which they differ is their number. Each one first finds out which element belongs to it, and this is what the first line does.

## Blocks and threads

The threads are organised in two levels. A number of threads forms a ==block==, and all the blocks together form the ==grid==. A block is always given to one SM, one of the classrooms from the last chapter. Its threads can work together closely and share the fast memory. Different blocks have nothing to do with each other, and they can run in any order.

Each thread knows a few numbers. `threadIdx.x` is its place in the block, `blockIdx.x` is the number of the block, and `blockDim.x` is how many threads a block has. With these you can calculate a number that exists only once in the whole grid.

::: fig index
Each box is a thread. Tap on one to see its numbers. Threads whose number is too large have nothing to do.
:::

If we have 1,000 elements and blocks with 256 threads, we need 4 blocks, and these have 1,024 threads. The last 24 have no element. This is the reason for the line `if (i < n)`. Without it, they would read and write behind the end of the lists.

## The complete program

The card has its own memory. So the program must first ask for space there, then copy the data to the card, start the kernel, copy the result back, and give the memory back.

::: fig flow
The way of the data. The upper half is the ordinary computer, which is called the host, and the lower half is the card, which is called the device.
:::

```cpp cuda name:add.cu
#include <cstdio>
#include <vector>

__global__ void add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        c[i] = a[i] + b[i];
}

int main() {
    const int n = 1000;
    std::vector<float> a(n), b(n), c(n);
    for (int i = 0; i < n; i++) { a[i] = i; b[i] = 2 * i; }

    size_t bytes = n * sizeof(float);
    float *da, *db, *dc;                         // d stands for device
    cudaMalloc(&da, bytes);
    cudaMalloc(&db, bytes);
    cudaMalloc(&dc, bytes);
    cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice);

    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;       // round up
    add<<<blocks, threads>>>(da, db, dc, n);

    cudaMemcpy(c.data(), dc, bytes, cudaMemcpyDeviceToHost);
    printf("%d blocks, c[1] = %g, c[999] = %g\n", blocks, c[1], c[999]);
    cudaFree(da); cudaFree(db); cudaFree(dc);
}
```

```out
4 blocks, c[1] = 3, c[999] = 2997
```

The three pointy brackets are the most visible new thing. Between them you say how many blocks there should be and how many threads are in each block. After that come the normal arguments.

You compile the file with NVIDIA's compiler `nvcc`, which works just like `g++`.

```sh
nvcc -O2 add.cu -o add
./add
```

## Two worlds

The pointers `a.data()` and `da` look the same, but they belong to two different worlds. The first one is an address in the memory of the computer, and the second one is an address on the card. If the normal program writes `da[0] = 5`, it crashes, because it can't reach this memory. If a kernel uses `a.data()`, it fails as well. Mixing them up is the most common mistake at the beginning, and a letter such as `d` in the name helps to avoid it.

There is a second trap. When you start a kernel, the normal program doesn't wait for it. It gives the order and goes on at once. This is good, because it can do something else in the meantime. But if you want to measure the time or be sure that everything is finished, you have to call `cudaDeviceSynchronize()` first. The function `cudaMemcpy` waits by itself, so the program above is correct.

## Finding mistakes

If something goes wrong on the card, you usually see nothing at all, except that the results are nonsense. Every CUDA function returns a code that says whether it has worked, and you must look at it yourself. People write a small macro for this and put it around every call.

```cpp
#define CHECK(call)                                                   \
    do {                                                              \
        cudaError_t e = (call);                                       \
        if (e != cudaSuccess) {                                       \
            printf("%s:%d: %s\n", __FILE__, __LINE__,                 \
                   cudaGetErrorString(e));                            \
            exit(1);                                                  \
        }                                                             \
    } while (0)

CHECK(cudaMalloc(&da, bytes));
add<<<blocks, threads>>>(da, db, dc, n);
CHECK(cudaGetLastError());               // could the kernel be started?
CHECK(cudaDeviceSynchronize());          // did it crash?
```

For wrong indices there is a tool that comes with CUDA. If you start your program with `compute-sanitizer ./add`, it tells you which thread in which block has touched memory that it shouldn't.

## How many threads in a block?

A block may have at most 1,024 threads. Take a multiple of 32, because the threads work in rows of 32, and an incomplete row wastes places. 128 or 256 are good values to begin with. The number of blocks can be as large as you like. The card runs as many of them at the same time as it has space for, and the others wait for their turn. So the same program runs on a small card for games and on a huge one in a data centre, only at a different speed.

## Two directions

For pictures and matrices it is convenient to number the blocks and the threads in two directions. Then you use `.x` for the column and `.y` for the row. Here every thread calculates one element of a matrix product.

```cpp cuda name:matmul.cu
#include <cstdio>
#include <vector>

__global__ void matmul(const float* A, const float* B, float* C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= n) return;
    float sum = 0.0f;
    for (int k = 0; k < n; k++)
        sum += A[row * n + k] * B[k * n + col];
    C[row * n + col] = sum;
}

int main() {
    const int n = 100;
    std::vector<float> A(n * n), B(n * n), C(n * n);
    for (int i = 0; i < n * n; i++) { A[i] = i % 7; B[i] = i % 5; }
    size_t bytes = n * n * sizeof(float);
    float *dA, *dB, *dC;
    cudaMalloc(&dA, bytes); cudaMalloc(&dB, bytes); cudaMalloc(&dC, bytes);
    cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice);

    dim3 block(16, 16);                                // 256 threads
    dim3 grid((n + 15) / 16, (n + 15) / 16);           // 7 by 7 blocks
    matmul<<<grid, block>>>(dA, dB, dC, n);

    cudaMemcpy(C.data(), dC, bytes, cudaMemcpyDeviceToHost);
    float check = 0;
    for (int k = 0; k < n; k++) check += A[3 * n + k] * B[k * n + 7];
    printf("on the card %g, on the processor %g\n", C[3 * n + 7], check);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
}
```

```out
on the card 600, on the processor 600
```

Compare it with the program in the last chapter. The two outer loops have disappeared, because each pair of a row and a column has its own thread. Only the inner loop is left. This version is correct but not fast, since the threads read the same numbers from the slow memory again and again. In the next chapter we repair this.

::: try
Write a kernel that calculates $y = a \cdot x + y$ for a long list. This is called "saxpy", and it is the most common first exercise in CUDA. Then think about what happens if you start the kernel with only one block of 1,024 threads for a list with 5,000 elements.
---
```cpp cuda name:saxpy.cu
#include <cstdio>
#include <vector>

__global__ void saxpy(float a, const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

int main() {
    const int n = 5000;
    std::vector<float> x(n, 2.0f), y(n, 1.0f);
    float *dx, *dy;
    size_t bytes = n * sizeof(float);
    cudaMalloc(&dx, bytes); cudaMalloc(&dy, bytes);
    cudaMemcpy(dx, x.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dy, y.data(), bytes, cudaMemcpyHostToDevice);
    saxpy<<<(n + 255) / 256, 256>>>(3.0f, dx, dy, n);
    cudaMemcpy(y.data(), dy, bytes, cudaMemcpyDeviceToHost);
    printf("%g %g\n", y[0], y[n - 1]);
    cudaFree(dx); cudaFree(dy);
}
```

```out
7 7
```

With only one block, there are 1,024 threads, and only the first 1,024 elements are changed. The others keep their old values, and there is no error message. So always calculate the number of blocks from the length of the list.
:::

::: quiz
Q. A block has 128 threads. Which element belongs to thread 5 in block 3?
+ Element 389 | Yes, $3 \cdot 128 + 5$.
- Element 15 | You have multiplied the two numbers.
- Element 133 | This would be thread 5 in block 1.
Q. Why does the kernel contain the line `if (i < n)`?
+ The number of threads is a multiple of the block size, so there may be more threads than elements | Yes. The surplus ones must not touch the memory.
- To make the kernel faster | It costs almost nothing, but it doesn't make anything faster.
- Because `i` could be negative | It is calculated from numbers that are never negative.
Q. What does the normal program do right after it has started a kernel?
+ It goes on with the next line at once | Yes. If you want it to wait, you call `cudaDeviceSynchronize()`.
- It waits until the kernel has finished | Many people expect this, and then they measure a time of almost zero.
- It becomes a part of the kernel | It stays on the ordinary processor.
Q. What happens if the normal program writes to a pointer from `cudaMalloc`?
+ It crashes | Yes. The address belongs to the memory of the card, and the processor can't reach it.
- The value is copied to the card automatically | There is a kind of memory that does this, called managed memory, but `cudaMalloc` doesn't give you that.
- Nothing | This would be nice, but the program is stopped by the system.
:::
