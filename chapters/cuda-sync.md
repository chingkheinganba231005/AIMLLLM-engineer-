---
needs: cuda-memory
---
When a thousand threads work at the same time, they sometimes get in each other's way. Two of them want to change the same number, or one of them needs a result that another one hasn't finished yet. In this chapter you will learn the tools that keep order, and how to use them without losing all the speed. At the end we let the card do two things at once, namely calculate and fetch new data.

## Two threads and one number

You know the problem from [[inside-the-machine]], where two threads counted together and got a wrong result. On a GPU it is the same, only much worse, because there are so many of them.

Suppose that we want to count how often each letter appears in a text. Each thread looks at one letter and adds 1 to the right counter. The line `count[c]++` looks like a single step, but it is three. The thread reads the number, adds one, and writes it back.

::: fig lost
Two threads add 1 to the same counter. Press Next and see how one of the additions gets lost.
:::

This is called a ==race condition==. The result depends on who is faster, and it is different each time. The remedy is an ==atomic operation==. With `atomicAdd` the three steps are done in one piece, and no other thread can come in between.

```cpp cuda name:letters.cu
#include <cstdio>
#include <cstring>

__global__ void letters(const char* text, int* count, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && text[i] >= 'a' && text[i] <= 'z')
        atomicAdd(&count[text[i] - 'a'], 1);
}

int main() {
    const char* text = "the threads count the letters of this text together";
    int n = strlen(text), count[26];
    char* dt; int* dc;
    cudaMalloc(&dt, n);
    cudaMalloc(&dc, sizeof(count));
    cudaMemcpy(dt, text, n, cudaMemcpyHostToDevice);
    cudaMemset(dc, 0, sizeof(count));
    letters<<<(n + 31) / 32, 32>>>(dt, dc, n);
    cudaMemcpy(count, dc, sizeof(count), cudaMemcpyDeviceToHost);
    for (int i = 0; i < 26; i++)
        if (count[i] > 3) printf("%c: %d  ", 'a' + i, count[i]);
    printf("\n");
    cudaFree(dt); cudaFree(dc);
}
```

```out
e: 8  h: 5  t: 11  
```

Atomic operations are correct, but they have a price. If all the threads want the same counter, they stand in a line, and your thousand workers become one. So use them only where you must, and let each block do as much as possible alone.

## Adding up a million numbers

This leads to a problem that comes up everywhere. How do you add up a long list? If every thread uses `atomicAdd` on one common sum, it is hopelessly slow.

Think of how you would do it with a school. Each class adds up its own numbers on its blackboard, and in the end only the results of the classes have to be added. Inside a class, it can be done in a clever way too. Two children add their numbers, then two such pairs come together, and so on. With 256 children you need only eight rounds.

::: fig tree
Sixteen numbers are added in four rounds.
:::

This is called a ==reduction==. Here is the program for it. Each block takes a part of the list, reduces it in its shared memory, and only one thread of each block touches the common sum.

```cpp cuda name:sum.cu
#include <cstdio>
#include <vector>
#define T 256

__global__ void sum(const float* x, float* total, int n) {
    __shared__ float s[T];
    int t = threadIdx.x;
    float mine = 0.0f;                        // first, everybody alone
    for (int i = blockIdx.x * T + t; i < n; i += gridDim.x * T)
        mine += x[i];
    s[t] = mine;
    __syncthreads();
    for (int half = T / 2; half > 0; half /= 2) {
        if (t < half) s[t] += s[t + half];    // then in pairs
        __syncthreads();
    }
    if (t == 0) atomicAdd(total, s[0]);       // then one for each block
}

int main() {
    const int n = 1000000;
    std::vector<float> x(n);
    for (int i = 0; i < n; i++) x[i] = i % 4;
    float *dx, *dt, total;
    cudaMalloc(&dx, n * sizeof(float));
    cudaMalloc(&dt, sizeof(float));
    cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(dt, 0, sizeof(float));
    sum<<<16, T>>>(dx, dt, n);
    cudaMemcpy(&total, dt, sizeof(float), cudaMemcpyDeviceToHost);
    printf("%.0f\n", total);
    cudaFree(dx); cudaFree(dt);
}
```

```out
1500000
```

Look at the three stages. In the first one, each thread adds up a part of the list for itself, without any contact to the others. In the second one, the threads of a block work in pairs. The function `__syncthreads()` after each round makes sure that everybody has finished before the next round begins. In the last stage there are only 16 atomic additions left for the whole program.

There is one rule for `__syncthreads()` that you must never break. Every thread of the block has to reach it. If you put it inside an `if` that only some of the threads enter, the others never arrive at the meeting, and the program can hang for ever.

## Working on several things at once

So far, the processor gives an order, and the card carries it out. But the card can calculate and move data at the same moment, because these are different parts of the chip. To use this, you need ==streams==. A stream is a list of orders that are carried out one after another. Orders in different streams may run at the same time.

Imagine a training run in which the data comes in portions. Without streams, the card waits during each transport. With two streams, it fetches the next portion while it still calculates with the current one.

::: fig streams
Six portions of data are sent to the card and then used. Compare one stream with two.
:::

```cpp
cudaStream_t s[2];
cudaStreamCreate(&s[0]);
cudaStreamCreate(&s[1]);
for (int i = 0; i < portions; i++) {
    cudaStream_t now = s[i % 2];
    cudaMemcpyAsync(d[i % 2], h[i], bytes, cudaMemcpyHostToDevice, now);
    work<<<blocks, 256, 0, now>>>(d[i % 2], n);
}
cudaStreamSynchronize(s[0]);
cudaStreamSynchronize(s[1]);
```

The function `cudaMemcpyAsync` gives the order for the transport and doesn't wait. For this, the data on the host must be in pinned memory. The kernel gets the stream as the fourth value in the pointy brackets. If one stream has to wait for a certain moment in another one, you use an ==event==, which is a kind of flag that is put into the list of orders.

In PyTorch you find the same idea in the option `non_blocking=True` for `.to(device)`. The DataLoader prepares the next batch in pinned memory, and the card fetches it while it is still calculating.

## Measuring time correctly

Now you also understand why so many people measure wrong times. If you look at the clock before and after starting a kernel, you only measure how long it takes to give the order. Either you wait with `cudaDeviceSynchronize()` before you look at the clock again, or you use events, which are recorded by the card itself.

```cpp
cudaEvent_t start, stop;
float ms;
cudaEventCreate(&start);
cudaEventCreate(&stop);
cudaEventRecord(start);
work<<<blocks, 256>>>(d, n);
cudaEventRecord(stop);
cudaEventSynchronize(stop);
cudaEventElapsedTime(&ms, start, stop);
```

Run the kernel once before you measure. The first start is always slower, because the program has to be loaded onto the card.

::: try
In the program that counts the letters, a text of ten million letters would lead to long queues in front of a few counters, since some letters are very frequent. How could you use the idea of the reduction here?
---
Give each block its own 26 counters in the shared memory. The threads count there with `atomicAdd`, which is much faster in the shared memory than in the global one. When all the threads of the block have finished, they meet with `__syncthreads()`, and then 26 of them add the numbers of the block to the global counters. For each block there are only 26 atomic operations in the slow memory, and it doesn't matter how long its part of the text was.

```cpp cuda name:letters2.cu
#include <cstdio>
#include <vector>

__global__ void letters(const char* text, int* count, int n) {
    __shared__ int c[26];
    int t = threadIdx.x;
    if (t < 26) c[t] = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + t; i < n; i += gridDim.x * blockDim.x)
        if (text[i] >= 'a' && text[i] <= 'z') atomicAdd(&c[text[i] - 'a'], 1);
    __syncthreads();
    if (t < 26) atomicAdd(&count[t], c[t]);
}

int main() {
    const int n = 100000;
    std::vector<char> text(n);
    for (int i = 0; i < n; i++) text[i] = "abacad e"[i % 8];
    char* dt; int *dc, count[26];
    cudaMalloc(&dt, n);
    cudaMalloc(&dc, sizeof(count));
    cudaMemcpy(dt, text.data(), n, cudaMemcpyHostToDevice);
    cudaMemset(dc, 0, sizeof(count));
    letters<<<8, 128>>>(dt, dc, n);
    cudaMemcpy(count, dc, sizeof(count), cudaMemcpyDeviceToHost);
    printf("a: %d  b: %d  e: %d\n", count[0], count[1], count[4]);
    cudaFree(dt); cudaFree(dc);
}
```

```out
a: 37500  b: 12500  e: 12500
```
:::

::: quiz
Q. What is a race condition?
+ The result depends on which thread is faster | Yes. So it can be right today and wrong tomorrow.
- A test of which kernel is the fastest | This would be a benchmark.
- A thread that runs in an endless loop | This is a different mistake.
Q. Why shouldn't every thread use `atomicAdd` on the same number?
+ Then they stand in a line and work one after another | Yes. It is correct, but all the speed is lost.
- The result would be wrong | The result is right. This is what atomic operations are for.
- Only one block may use atomic operations | All of them may.
Q. You need the sum of 1,024 numbers, and 1,024 threads work in pairs. How many rounds are there?
+ 10 | Yes, because $2^{10} = 1024$.
- 1,023 | This is the number of additions, but many of them happen at the same time.
- 512 | This is how many pairs there are in the first round.
Q. What are streams good for?
+ The card can fetch new data while it is still calculating | Yes. Orders in different streams can overlap.
- They make each kernel run faster | A single kernel takes as long as before.
- They protect a number from being changed by two threads | For this you need atomic operations.
:::
