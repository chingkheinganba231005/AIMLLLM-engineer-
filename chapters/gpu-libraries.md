---
needs: cuda-sync
---
You have now written several kernels, and perhaps you have noticed how much work it is to make one really fast. The engineers at NVIDIA have done this for years, for every new card, and they give the results away for free. So the most important skill in practice is to know what already exists. In this chapter we go through the libraries that you will meet again and again, and then through the ways to write your own kernel with less pain.

::: fig map
What do you want to do? Tap on a task to see the usual tool.
:::

## Matrices with cuBLAS

The multiplication of matrices has been the most important operation in scientific computing since the 1970s. In those days people agreed on a set of names for such functions, which is called BLAS, and the names are still used. ==cuBLAS== is the version for graphics cards. The function for our problem is called `sgemm`, where the s stands for numbers with 32 bits, and "gemm" for "general matrix multiply".

```cpp cuda name:blas.cu lib:cublas
#include <cstdio>
#include <vector>
#include <cublas_v2.h>

int main() {
    const int n = 512;
    std::vector<float> A(n * n), B(n * n), C(n * n);
    for (int i = 0; i < n * n; i++) { A[i] = i % 7; B[i] = i % 5; }
    size_t bytes = n * n * sizeof(float);
    float *dA, *dB, *dC;
    cudaMalloc(&dA, bytes); cudaMalloc(&dB, bytes); cudaMalloc(&dC, bytes);
    cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice);

    cublasHandle_t handle;
    cublasCreate(&handle);
    const float one = 1.0f, zero = 0.0f;
    // C = one * (A times B) + zero * C, see the text for the order
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                &one, dB, n, dA, n, &zero, dC, n);

    cudaMemcpy(C.data(), dC, bytes, cudaMemcpyDeviceToHost);
    float check = 0;
    for (int k = 0; k < n; k++) check += A[3 * n + k] * B[k * n + 7];
    printf("cuBLAS %g, by hand %g\n", C[3 * n + 7], check);
    cublasDestroy(handle);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
}
```

```out
cuBLAS 3079, by hand 3079
```

Did you see that B comes before A? BLAS is from the time of the language Fortran, in which matrices are stored column by column. We store them row by row. If you read a matrix in the wrong order, you see its transpose, and since $(AB)^\top = B^\top A^\top$, you only have to swap the two. If you forget this, the program runs without an error and gives a wrong result.

To compile it, you tell the compiler which library it needs, with `nvcc blas.cu -lcublas`.

## The other large ones

==cuDNN== contains the operations of neural networks, such as convolutions, normalisation and attention, and for many of them it has a version that uses the tensor cores. You hardly ever call it yourself, because PyTorch does this for you. But now you know what the word means when it appears in an error message.

==NCCL==, which people pronounce like "nickel", lets several cards talk to each other. If eight cards have each calculated a gradient, NCCL adds them up and gives the result to all of them. The next part of this book is built on it.

There are also cuFFT for the Fourier transform, cuSPARSE for matrices that consist mostly of zeros, and CUTLASS, a collection of templates for people who want to build their own fast matrix multiplications.

## Without any C++

If you know NumPy, you can use a graphics card at once. The library CuPy has the same functions with the same names.

```py
import cupy as cp

a = cp.random.rand(5000, 5000)
b = a @ a                      # runs on the card
print(b.sum().get())           # .get() brings it back to the host
```

PyTorch can do this too, of course. You don't have to train anything with it. It is also a very good library for all kinds of calculations with arrays.

For tables there is cuDF from the RAPIDS project. In a notebook, you write `%load_ext cudf.pandas` in the first cell, and then your normal pandas code runs on the card wherever this is possible.

And with Numba you can write a kernel in Python. You will recognise everything from the last chapters.

```py
from numba import cuda

@cuda.jit
def add(a, b, c):
    i = cuda.grid(1)           # block * size + thread
    if i < c.size:
        c[i] = a[i] + b[i]

add[blocks, 256](a, b, c)
```

## Triton, thinking in tiles

For neural networks, a language called ==Triton== has become popular. It is written in Python, too, but it takes a different view. In CUDA you say what a single thread does. In Triton you say what happens to a whole tile of numbers, for example 1,024 at once. The compiler decides how the tile is spread over the threads, what goes into the shared memory, and in which order it is read. These are the things that make CUDA so tedious.

```py
import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, TILE: tl.constexpr):
    tile = tl.program_id(axis=0)                 # which tile am I?
    places = tile * TILE + tl.arange(0, TILE)    # all places of the tile
    mask = places < n                            # the ones that exist
    x = tl.load(x_ptr + places, mask=mask)
    y = tl.load(y_ptr + places, mask=mask)
    tl.store(out_ptr + places, x + y, mask=mask)

def add(x, y):
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)               # how many tiles
    add_kernel[grid](x, y, out, n, TILE=1024)
    return out
```

Compare it with the first kernel in [[first-cuda]]. The variables `x` and `y` are not single numbers here but whole tiles. The mask does the work of the line `if (i < n)`.

Many new methods, for example fast versions of attention, are published as Triton programs, and the compiler inside PyTorch, which we meet in [[fast-pytorch]], also produces Triton code.

## When should you write your own?

Go through these questions from the top, and stop at the first yes.

1. Is there a function in PyTorch that does it? Then use it.
2. Can you express it with a few functions of PyTorch, and is it fast enough after `torch.compile`? Then leave it like this.
3. Is there a library that has it, for example for attention or for a special kind of convolution? Then install it.
4. Can you write it in Triton? Then you have it in an afternoon.
5. Only if you need the last ten percent, or something very unusual, write it in CUDA.

The reason for writing your own kernel is nearly always the same. You have a chain of small operations, and PyTorch runs one kernel for each. Every one of them reads its input from the slow memory and writes its result back. If you put the whole chain into one kernel, the numbers stay in the registers. This is called ==fusion==, and it often brings more than any other trick.

::: try
In PyTorch you calculate `y = torch.sqrt(a * b + c) * 2` for lists with a hundred million elements. How many times is each kind of memory used if every operation is its own kernel, and how many times if everything happens in one? Count the numbers that are read and written.
---
There are four operations. The multiplication reads two lists and writes one. The addition reads two and writes one. The root reads one and writes one, and the last multiplication reads one and writes one. Together these are ten lists that go through the slow memory.

In a single kernel, three lists are read and one is written, so only four. The calculation is the same, but it needs only 40% of the transport, and since the memory is the limit here, it will be about two and a half times as fast. This is what a compiler like `torch.compile` does for you automatically.
:::

::: quiz
Q. You need a fast multiplication of two large matrices. What do you do?
+ Use cuBLAS, for example through PyTorch | Yes. You won't be able to beat it easily.
- Write a tiled kernel in CUDA | It is a good exercise, but it will be slower.
- Write it in C++ for the normal processor | It would be far slower than on the card.
Q. Which library is used when several cards have to add up their gradients?
+ NCCL | Yes. It is made for the communication between cards.
- cuDNN | This one contains the operations of neural networks for one card.
- cuFFT | It calculates Fourier transforms.
Q. What is the main difference between Triton and CUDA?
+ In Triton you describe what happens to a whole tile, and the compiler takes care of the threads | Yes. That makes the programs much shorter.
- Triton runs on the normal processor | It produces programs for the graphics card.
- Triton can only add and multiply | It can do nearly everything that is needed for neural networks.
Q. Why is one fused kernel faster than four small ones?
+ The results in between don't have to go to the slow memory and back | Yes. They stay in the registers.
- It needs fewer calculations | The number of calculations is the same.
- It uses more threads | It uses about as many as each of the small ones.
:::
