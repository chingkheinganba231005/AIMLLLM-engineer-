---
needs: first-cuda
---
The matrix multiplication from the last chapter is correct, and on a good card it uses only a few percent of what the card could do. The reason isn't the calculation. Nearly all of the time, the threads are waiting for numbers from the memory. So if you want to write fast programs for a GPU, you don't have to become clever at calculating. You have to become clever at moving data.

In this chapter we look at the different kinds of memory, at the way in which you should walk through them, and then we rewrite the multiplication with a method that is used in every serious library.

## Which memory is where

| Memory | Who can see it | Size | Speed |
|---|---|---|---|
| registers | one thread | a few hundred bytes | at once |
| shared memory | all threads of one block | up to about 200 KB | very fast |
| global memory | all threads | the whole memory of the card | several hundred steps |
| constant memory | all threads, only for reading | 64 KB | fast if it is already in the cache |

The normal variables in your kernel, such as `sum`, are in the ==registers==. Everything that you get from `cudaMalloc` is ==global memory==, and this is the slow one. The shared memory lies between the two. It is empty at the beginning, and your program decides what comes in.

There is also something with the misleading name "local memory". If a thread needs more registers than there are, the compiler puts the surplus into the global memory. It is as slow as everything there, so avoid large arrays inside a kernel.

## Reading in whole lines

The global memory never delivers a single number. It delivers pieces of 32 bytes, which is enough for eight numbers with 4 bytes each, and the cache works with lines of 128 bytes. When a row of 32 threads reads 32 numbers that lie next to each other, they fit exactly into one line, and everything arrives with one single request. This is called ==coalescing==.

If the numbers lie far apart, the card has to fetch a new piece for each thread, and most of what arrives is thrown away.

::: fig coalesce
A row of 32 threads reads from the memory. Each box is one number, and the coloured pieces have to be fetched. Change the distance between the numbers.
:::

So neighbouring threads should read neighbouring numbers. This has a consequence for the way in which you store your data. Suppose you have a million particles, and each has a position and a mass. In normal programs you would make a structure with four numbers for each particle.

```cpp
struct Particle { float x, y, z, mass; };
Particle particles[N];                // x y z m x y z m x y z m ...

struct Particles {                    // the other way round
    float x[N], y[N], z[N], mass[N];  // x x x x ... y y y y ...
};
```

If a kernel needs only the masses, then in the first form three quarters of everything that is fetched is useless. In the second form, all the masses lie side by side. People call the first one an array of structures and the second one a structure of arrays. For the GPU, the second one is nearly always better.

## Using a number more than once

In our matrix multiplication, each thread needs a whole row of $A$ and a whole column of $B$. With matrices of size $n$ there are $n^2$ threads, and each reads $2n$ numbers. That makes $2n^3$ numbers from the slow memory for $n^3$ multiplications. For $n = 4096$, these are 137 billion numbers, although the two matrices together have only 34 million. So each number is fetched 4,096 times.

The remedy is called ==tiling==. We cut the matrices into small squares, for example 32 by 32, and give each block of threads one square of the result. The block fetches one square of $A$ and one square of $B$ into its shared memory. Then all of its threads use these numbers together. After that it fetches the next two squares, and so on.

::: fig tile
One block calculates one square of the result. In each step it brings one square from A and one from B into the fast memory.
:::

If the squares are 32 by 32, each number that is fetched is used 32 times. So the slow memory has 32 times less to do, while the number of multiplications stays the same.

```cpp cuda name:tiled.cu
#include <cstdio>
#include <vector>
#define T 16                                    // size of a square

__global__ void matmul(const float* A, const float* B, float* C, int n) {
    __shared__ float a[T][T], b[T][T];          // one copy for each block
    int y = threadIdx.y, x = threadIdx.x;
    int row = blockIdx.y * T + y;
    int col = blockIdx.x * T + x;
    float sum = 0.0f;

    for (int t = 0; t < n / T; t++) {           // go through the squares
        a[y][x] = A[row * n + (t * T + x)];     // each thread brings one
        b[y][x] = B[(t * T + y) * n + col];     // number of each square
        __syncthreads();                        // wait until all are there
        for (int k = 0; k < T; k++)
            sum += a[y][k] * b[k][x];           // only fast memory
        __syncthreads();                        // wait before overwriting
    }
    C[row * n + col] = sum;
}

int main() {
    const int n = 64;                           // a multiple of T
    std::vector<float> A(n * n), B(n * n), C(n * n);
    for (int i = 0; i < n * n; i++) { A[i] = i % 7; B[i] = i % 5; }
    size_t bytes = n * n * sizeof(float);
    float *dA, *dB, *dC;
    cudaMalloc(&dA, bytes); cudaMalloc(&dB, bytes); cudaMalloc(&dC, bytes);
    cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice);
    matmul<<<dim3(n / T, n / T), dim3(T, T)>>>(dA, dB, dC, n);
    cudaMemcpy(C.data(), dC, bytes, cudaMemcpyDeviceToHost);

    int wrong = 0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            float s = 0;
            for (int k = 0; k < n; k++) s += A[i * n + k] * B[k * n + j];
            wrong += s != C[i * n + j];
        }
    printf("%d of %d elements are wrong\n", wrong, n * n);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
}
```

```out
0 of 4096 elements are wrong
```

Let us look at the new things. A variable with `__shared__` exists once for each block, and all its threads can read and write it. This is the blackboard of the classroom.

The function `__syncthreads()` is a meeting point. No thread goes on until all the threads of the block have arrived there. We need it, because a thread uses numbers that other threads have written. Without the first meeting, some threads would read places on the blackboard that nobody has filled in yet. Without the second one, a fast thread could already overwrite a number that a slow one still needs. More about this in the next chapter.

## How far can you go?

Tiling helps in the same way on every level. The large libraries cut the matrices into big squares for the cache of the chip, these into smaller squares for the shared memory, and these again into very small ones for the registers. On top of that they use the tensor cores, which multiply small squares in one go.

This is a lot of work, and you will hardly ever do it yourself. For a normal matrix multiplication you call the library cuBLAS, which we meet in [[gpu-libraries]]. But the idea is worth knowing, because the same thought solves many other problems. The famous FlashAttention is nothing other than tiling for the attention of a transformer, as you will see in [[fast-pytorch]].

## Between the computer and the card

The slowest way of all is the one between the two worlds. The normal memory of a computer can be moved around by the operating system at any time. So before the data can be sent, it has to be copied into a special region that stays where it is. You can ask for such memory yourself. It is called ==pinned memory==, and the transport from there is about twice as fast.

```cpp
float* h;
cudaMallocHost(&h, bytes);       // pinned memory on the host
cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice);
cudaFreeHost(h);
```

In PyTorch you get the same thing with `pin_memory=True` in the DataLoader. Don't use too much of it, since the system can't use this memory for anything else.

::: try
A picture is stored as `r g b r g b ...`, with one byte for each colour. Your kernel turns it into a grey picture, so it needs all three colours of each pixel. Is a structure of arrays better here? And what about a kernel that only makes the red part brighter?
---
For the grey picture, it doesn't matter much. All three bytes of each pixel are needed, so nothing that is fetched is wasted. With 32 threads and 3 bytes each, 96 bytes are read, and they lie next to each other.

For the red part alone, only every third byte is needed, and two thirds of the transport are useless. If all the red values lay in a row, the kernel would need a third of the requests. So there is no layout that is always the best. Ask which parts are used together, and put those next to each other.
:::

::: quiz
Q. Thirty-two threads read 32 numbers that lie next to each other. How often does the card have to go to the slow memory?
+ Once, for a line of 128 bytes | Yes. This is the best case.
- 32 times | This happens if the numbers are far apart from each other.
- Never | The numbers have to come from somewhere.
Q. Who can see a variable with `__shared__`?
+ All threads of the same block | Yes. Each block has its own copy.
- All threads of all blocks | For this you need global memory.
- Only one thread | This is true for normal variables in a kernel.
Q. What does tiling improve in a matrix multiplication?
+ Each number that is fetched from the slow memory is used many times | Yes. The number of multiplications stays the same.
- Fewer multiplications are needed | There are exactly as many as before.
- The matrices need less space | They have the same size, and a little shared memory is needed in addition.
Q. Why does the tiled program need `__syncthreads()`?
+ The threads use numbers that other threads have to bring first | Yes. Without the meeting, some would read empty places.
- To send the result to the computer | This is done by `cudaMemcpy`.
- To start the next kernel | Kernels are started by the normal program.
:::
