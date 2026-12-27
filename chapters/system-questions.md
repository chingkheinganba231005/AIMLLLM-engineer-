---
needs: llm-questions, system-design, clusters
---
Somebody who can cook a wonderful soup at home isn't yet the cook of a restaurant. There, two hundred guests come at the same time, the oven breaks down at eight o'clock, and somebody has to know what each plate costs. The questions in this chapter are about the restaurant. How does the graphics card do its work? How do you serve thousands of people at once, and how do you train on a thousand cards? And what do you do when something breaks?

Nobody needs all of the 88 questions. If the job is mostly about data and models, the sections about production and design will help you the most. If it is close to the hardware, begin with the graphics cards. The last two sections are for everybody. One of them is about the big question "How would you build this?", and the other one is about you.

::: draw
:::

## Graphics cards and CUDA

::: ask
Q! Why is a graphics card so much faster than a processor for neural networks? | how-gpus-work
A processor has a few strong cores that are good at doing complicated things one after another. A graphics card has thousands of simple units that do the same thing with different numbers at the same time. A neural network is mostly multiplication of matrices, and there each number of the result can be calculated without the others. The memory of the card is also much faster. For work in which each step needs the result of the last one, the processor wins.

Q! What are threads, blocks, warps and SMs? | how-gpus-work, first-cuda
A thread is one worker that goes through the kernel with its own numbers. You put the threads into blocks, and the threads of one block can share a fast memory and wait for each other. An SM is one of the small processors on the chip, and each block runs on one of them from beginning to end. The hardware always moves 32 threads together, and this group is called a warp. An H100 has 132 SMs.

Q! What does an `if` cost on a graphics card? | how-gpus-work
Nothing, if all the 32 threads of a warp go the same way. If some of them go one way and the rest the other way, the warp has to do both ways one after the other, and in each of them a part of the threads sits still. This is called divergence. In a loop with a different length for each thread, all of them wait for the slowest. So I try to sort the work so that neighbours decide in the same way, or to replace a small `if` by arithmetic.

Q! Which kinds of memory does a card have? | cuda-memory
The registers belong to one thread and are the fastest. The shared memory belongs to one block, has up to about 200 KB for each SM, and is almost as fast. The global memory has 80 GB on an H100 and is visible to all, but a request takes several hundred steps. Between them there is a cache. The art of writing a fast kernel is mostly to bring a number once from the slow memory and then to use it often.

Q! Why does it matter in which order the threads read the memory? | cuda-memory
The memory doesn't deliver single numbers but pieces of 32 bytes, and the cache works with lines of 128 bytes. If the 32 threads of a warp read 32 numbers that lie side by side, one line is enough for all of them. If each number lies in another line, the card has to fetch 32 pieces and throws most of them away. This is why one array for each property is usually better than one array of large structures.

Q! How does tiling make a multiplication of matrices faster? | cuda-memory
In the simple version each thread reads a whole row and a whole column from the slow memory, so for matrices of 4,096 by 4,096 every number is fetched 4,096 times. With tiling, a block of 32 by 32 threads brings a square of each matrix into its shared memory, and all the threads use it together. Each number that was fetched is then used 32 times, and the slow memory has 32 times less to do. In practice I would call cuBLAS, which does this on several levels and also uses the tensor cores.

Q. A square of 32 by 32 numbers is stored in shared memory as `tile[32][33]`. What is the additional column for? | ml-coding
The shared memory is divided into 32 ==banks==, and in one step each bank can deliver one number. Numbers that lie side by side are in different banks, so reading a row is fast. But in an array that is exactly 32 wide, all the numbers of one column lie in the same bank, and the 32 threads have to wait for each other. With one more column, each row is shifted by one bank, and then a column is spread over all the banks as well.

Q! Many threads add to the same counter, and the result is too small. Why, and what do you do? | cuda-sync
To add 1, a thread has to read the number, change it and write it back. If two threads read the same old value, one of the additions gets lost. This is a race condition. `atomicAdd` does the three steps in one piece, so the result is right. But if thousands of threads want the same counter, they stand in a line. So I let each block count for itself first, and only the results of the blocks are added with atomics.

Q! How do you add up a hundred million numbers on a card? | cuda-sync
Not with one atomic addition for each number. Each thread first adds up a part of the list for itself. Then the threads of a block add their sums in pairs, in the shared memory, so that 256 of them need only eight rounds. At the end, each block adds one number to the total. Floating point numbers give a slightly different result with a different order, so I wouldn't compare it with an exact value. In a real project I would use a library.

Q. What does `__syncthreads()` do, and what happens if only some of the threads call it? | cuda-sync
It is a meeting point for the threads of one block. Nobody goes on until all of them have arrived. I need it when one thread reads something from the shared memory that another one has written. If it stands inside an `if` that only some threads enter, the others never come, and the program can hang or give nonsense. It says nothing about other blocks, because they can't wait for each other like this.

Q! Your kernel reaches only 30% of the speed of the memory. How do you find out why? | profiling-gpus, cuda-memory
First I check the measurement. Did I wait for the card before I looked at the clock, and is the task large enough? Then I check whether the memory is the limit at all, by calculating how many operations I do for each byte. If it is, I look at the order in which the threads read, because numbers that lie far apart waste most of each line. After that come too few threads at the same time, threads of a warp that go different ways, and atomics on one address. Nsight Compute shows for what the threads were waiting. I change one thing and measure again.

Q. What is occupancy? | how-gpus-work, profiling-gpus
An SM can keep many warps at the same time, up to 64 on an H100, and while one of them waits for the memory, another one works. The ==occupancy== says how many it really keeps, compared with the most that is possible. It falls if each thread needs many registers or each block needs a lot of shared memory. Low occupancy can mean that nobody is there to work while the others wait. But more isn't always better. If the memory is already busy all the time, additional warps only make the line longer.

Q! Explain the roofline model with an example. | profiling-gpus
A kernel can't be faster than the units of the chip, and it can't get more numbers than the memory delivers. Which limit it reaches depends on how many calculations it does for each byte. Adding two vectors does one addition for 12 bytes, so with 3,350 GB per second it reaches at most about 280 billion additions in a second, a tiny part of what the chip could do. More units wouldn't help it at all. A multiplication of large matrices uses each number very often, and there the units are the limit.

Q. `nvidia-smi` says that the card is 100% busy. Is everything fine? | profiling-gpus
Not necessarily. This number only says for how much of the time at least one kernel was running. A kernel that uses a single one of the 132 SMs counts as well. The power is a better hint. If the card may use 700 watts and uses 250, it isn't working hard. To know more, I would look at a timeline and compare the speed of the most important kernels with the roofline.

Q. How do you measure how long a kernel takes? | cuda-sync, fast-pytorch
The processor only gives the order and goes on at once, so a simple clock around the call measures almost nothing. I call `cudaDeviceSynchronize()` before I look at the clock, or `torch.cuda.synchronize()` in PyTorch, or I use events that the card records itself. I leave out the first runs, because the program has to be loaded and memory has to be reserved. Then I repeat the measurement and look at the median.

Q. How can a card fetch new data while it is still calculating? | cuda-sync, cuda-memory
The parts of the chip that move data work independently of the calculating units. I put the transport into one stream and the kernel into another one, so that both can run at the same time. For this, the data on the side of the computer must be in pinned memory, which the operating system doesn't move around. In PyTorch this is `pin_memory=True` in the DataLoader together with `non_blocking=True`. If one stream has to wait for the other, I use an event.

Q! What is mixed precision, and why is BF16 easier to use than FP16? | number-formats
The large matrix multiplications are done with 16 bits, which is about twice as fast and needs half the memory for the activations. The weights themselves stay in 32 bits, because the small steps of the optimiser would be lost otherwise. FP16 can't hold numbers above 65,504, and very small gradients become zero, so the loss has to be multiplied by a large factor first. BF16 has the same range as 32 bits and only fewer digits, and so it needs no such trick.

Q. What does `torch.compile` do? | fast-pytorch, gpu-libraries
Normally, PyTorch starts one kernel for each operation, and each of them reads its input from the slow memory and writes its result back. `torch.compile` looks at the whole model first and joins neighbouring operations into one kernel, so the numbers in between stay in the registers. The first call takes much longer because of this. It has to be done again when the shapes change, so it helps if they stay the same.

Q. When would you write a kernel yourself? | gpu-libraries
Hardly ever as the first step. I look whether PyTorch or a library has it, and then whether a few existing functions together with `torch.compile` are fast enough. If I have a long chain of small operations that doesn't get joined, or something unusual, I would try Triton, where I describe what happens to a whole tile. I would write CUDA if I need the last ten percent or full control over the shared memory. And before that I would have measured that this kernel really matters.

Q. What is the difference between a pointer and a reference in C++? | cpp
A pointer is a variable that holds an address. It can be empty, it can point to something else later, and I can calculate with it. A reference is a second name for something that already exists. It can't be empty, and it always means the same thing. For the inputs of a function I use a `const` reference if I don't want to copy a large object. In a CUDA kernel I need pointers, because the memory of the card is given to me as an address.

Q. What does RAII mean, and what is it good for on a graphics card? | cpp
It means that an object gets its memory when it is created and gives it back when it disappears. The long name is "resource acquisition is initialisation". A `std::vector` works like this. For the card I would write a small class that calls `cudaMalloc` at the beginning and `cudaFree` in its destructor. Then the memory is given back even if an error happens in between. Such an object must not be copied, because two of them would free the same memory. It can only be moved, and then the old one is left empty.
:::

## Answering many people at once

::: ask
Q! What are prefill and decode, and why do they behave so differently? | serving-llms, generating-text
In the prefill, the model reads the question. All the tokens are known, so they go through the model together, and the calculating units of the card are busy. In the decode phase it writes, one token after another. For each token all the weights have to be fetched from the memory and are used only once, so here the memory is the limit. This is why reading a token costs much less than writing one, and why a long question makes the pause before the first word longer.

Q! Which numbers do you look at to judge a server for language models? | serving-llms
The time to the first token, the time for each token after that, and how many tokens per second all the users get together. I look at the 95th or 99th percentile and not at the average. The three pull in different directions. If I put more people on one card, each token gets cheaper, but at some point everybody waits longer. So I would first agree on what the users need, for example the first word within half a second, and then find the highest load at which this still holds.

Q. How fast can a model with 70 billion weights answer on a single H100? | serving-llms
With 16 bits it doesn't fit at all, because it needs 140 GB. With 8 bits it needs 70 GB, and for each token all of this has to be read once. The memory delivers 3,350 GB per second, so a single answer can't be faster than 48 tokens per second, and in practice it is perhaps two thirds of this. There would also be only a few GB left for the KV cache. So I would take two cards or use 4 bits.

Q. Why is it a waste to serve one person at a time? | serving-llms, profiling-gpus
Because the card then fetches all the weights from the memory and uses each of them for a single token. The calculating units have almost nothing to do. If fifty people are served in the same step, the weights are fetched once as well and used fifty times, and the step takes hardly any longer. The cost of a token falls by nearly the same factor. This goes on until the units are busy or the memory is full of KV caches.

Q! What is continuous batching? | batching-and-paging
In the simple method, a group of requests starts together, and the next group has to wait until the longest answer is finished. With continuous batching, the server looks after every token whether an answer is complete. If one is, a new request takes its place at once. It is like an escalator and not like a bus. The card stays full, and short answers don't have to wait for long ones.

Q! How does a server like vLLM manage the memory for the KV cache? | batching-and-paging
At the start nobody knows how long an answer will be. If you reserve space for the longest one, most of it stays empty. So vLLM cuts the memory into small blocks, for example for 16 tokens each, and a conversation gets another block only when the last one is full. A table remembers which blocks belong together. This is the same idea as the pages of an operating system, and the method is called PagedAttention. If the memory is full, one request is taken out and calculated again later.

Q. A thousand people write at the same time to Llama 3.1 with 8 billion weights, and each conversation has 4,000 tokens. How many H100 cards do you need? | serving-llms, batching-and-paging
The KV cache takes 128 KB for each token, so a conversation needs about 0.5 GB, and a thousand of them need 520 GB. Each card has 80 GB. The weights take 16 of them, and I leave a little free, so there are about 60 GB for the cache. This makes nine cards. Then I have to check whether nine cards also write fast enough, and I would add one or two in case one breaks down. If all the conversations begin with the same long text, they can share its blocks, and I need less.

Q. All your requests begin with the same 2,000 tokens of instructions. What can the server do with this? | batching-and-paging, prompting
It can keep the keys and values of this beginning and use them for every request, which is called prefix caching. Then only the new part has to be read, so the first word comes sooner, and the prefill costs less. It only works if the beginning is the same down to the last token. A date or the name of the user in the first line would spoil it, so such things belong at the end.

Q! What is quantisation, and what do you lose? | quantisation
The weights are stored with 8 or 4 bits and not with 16. For each small group of weights there is a scale, and every weight is rounded to the nearest step. The model needs half or a quarter of the memory, and when it writes for a single person it is nearly as many times faster, because fewer bytes have to be fetched. With 8 bits you can hardly measure a difference. With 4 bits, long calculations, code and rare languages get worse first, so I would test with my own cases.

Q. What do GPTQ and AWQ do better than simple rounding? | quantisation
Both look at how the weights are really used, with a few hundred example texts. GPTQ rounds the weights one after another and changes the remaining ones a little, so that they make up for the error so far. AWQ finds the few inputs that are always very large and protects the weights behind them, because errors there do the most harm. Neither of them needs any training, and the work is done in minutes or hours.

Q! How does speculative decoding work, and when doesn't it help? | speculative-decoding
A small model writes a few tokens ahead, and the large one checks them all in a single step. This works because checking five tokens takes about as long as writing one, since the weights are fetched only once. The tokens up to the first mistake are kept, and the text is as good as if the large model had written it alone. It is worth it when few people use the card and the text is easy to guess, such as code. If the card is already full, the rejected tokens only take time away from others.

Q! People wait three seconds for the first word. What do you do? | serving-llms, batching-and-paging
I find out where the three seconds go. If the requests stand in a line, I need more cards or a limit for the load. If the prompts are long, I make them shorter, for example with fewer passages from the search, and put the fixed part at the beginning so that it can be cached. If a search or a second model runs before the answer, I measure these too. And I check that the answer is really streamed, because sometimes a proxy collects it and sends it in one piece.

Q. The average time is good, but one percent of the requests take ten times as long. What could be the reason? | monitoring, batching-and-paging
I look at what these requests have in common. Perhaps they have very long prompts, or they arrived while somebody else's document with 30,000 tokens was being read. For this, one can cut the prefill into pieces. Perhaps the memory was full, and they were thrown out and calculated again. Perhaps they went to a copy that had just started, or they had to wait for another service. The one percent matters, because a page that needs ten such answers is slow in nearly ten percent of the cases.

Q! The service costs too much. How would you cut the costs in half? | serving-llms, quantisation, distillation
First I look at where the money goes, for each kind of request. Often a few of them cause most of the cost. Then I go through the simple things. Shorter prompts and answers, a cache for the fixed part, and a cheaper model for the easy questions. If we run the model ourselves, I check whether the cards are busy, because a card that is half empty costs the same. After that come 8 bits, and for a narrow task a small model that has learned from the large one. After each step I run the evals.

Q. Could you store finished answers and use them again? | databases-and-queues, embeddings-and-position
For exactly the same question this is easy and saves a lot. One can also compare the vectors of the questions and use a stored answer if a new one is very similar, which is called a ==semantic cache==. But this is risky. "Can I cancel my order?" and "Can I cancel my account?" are close to each other and need different answers. An answer that depends on the person or on the day must never be shared. So I would set a strict limit, let the entries expire soon, and check a sample by hand.

Q. The company that runs your model doesn't answer. What does your program do? | web-services, monitoring
It has a time limit, so that nobody waits for ever. If the error says "too many requests" or comes from the server, it tries again a few times and waits longer each time, with a bit of chance in it. If this goes on, it stops asking for a minute, so that the line doesn't grow, and takes a second model, perhaps from another company. I have tested this one with the same cases before. If nothing works, the user gets an honest message and whatever is possible without the model, for example the results of the search.

Q. Would you use a model from a company, or run an open one yourself? | serving-llms, cloud
At the beginning I would use the service of a company. It is ready today, I pay only for what I use, and the best models are often there. Running my own is worth it if the data must not leave the house, if I need a special model, or if the cards would be busy most of the day. I shouldn't forget the people who have to look after it at night. In both cases I would write the program so that the model can be exchanged, and keep my own test cases.
:::

## Training on many cards

::: ask
Q! How does data parallel training work, and why is the result the same as with one card? | data-parallel
Each card has a complete copy of the model and gets a different part of the batch. After the backward pass, the gradients of all the cards are averaged, and every card makes the same step. The gradient of a batch is the average over its examples, so the average of eight equal parts is the gradient of the whole batch. Since all copies start equal and make equal steps, they stay equal. Small differences come only from rounding, and from layers such as batch normalisation, which look at their own part.

Q. What is an all-reduce, and how do eight cards do it without one of them doing all the work? | gpus-talking
Every card has a list of numbers, and at the end every card should have the sum of all the lists. In the ring method, the cards stand in a circle, and the lists are cut into eight pieces. In each step, every card passes a piece to its right neighbour and adds the one that it gets from the left. After seven steps each card has one finished piece, and in seven more steps these are passed around. Each card sends a little less than twice the size of its list, no matter how many cards there are.

Q. With eight cards, your training is only five times faster. Where did the rest go? | data-parallel, gpus-talking
Probably into waiting. The cards may wait for data, since eight cards read eight times as much. They may wait for the gradients, especially if the network between two computers is slow or if there are many small tensors. All of them also wait for the slowest one. And if I kept the total batch the same, each card now has so little to do that the sending takes a large share. I would look at a timeline of two cards and see where the gaps are.

Q! What are ZeRO and FSDP? | sharded-training
In ordinary data parallel training, every card stores the same weights, gradients and averages of Adam. This is a waste. ZeRO divides them among the cards, in three stages. First it divides the averages of Adam, then also the gradients, and in the end the weights too. Then the cards have to collect the weights of a layer just before they need it, and throw them away afterwards. The third stage is built into PyTorch with the name FSDP. It costs more sending, and in return a model can be trained that would never fit onto one card.

Q! What is the difference between tensor parallelism and pipeline parallelism? | model-parallel
In tensor parallelism, each layer is cut into pieces, and all the cards work on the same layer at the same time. They have to add up their parts twice in every block, so they need a very fast connection such as NVLink. In pipeline parallelism, each card has some of the layers, like the stations of an assembly line. It sends little, so it can go between computers. But at the beginning and the end of each step some cards have nothing to do, and one makes this shorter by cutting the batch into many small parts.

Q. How would you divide the training of a model with 70 billion weights among 1,024 cards? | model-parallel, clusters
With 16 bytes for each weight, the model needs 1,120 GB, so it takes at least 14 cards, and with the activations rather 32. I would cut each layer among the 8 cards of one computer, because they are connected by NVLink. Four such computers form a pipeline with the layers. This makes 32 cards for one copy, and with 1,024 cards there are 32 copies that see different data. Then I would measure one or two other divisions for a few minutes each, since the best one depends on the network.

Q. What do you have to change in a program when it goes from one card to eight? | data-parallel
The model gets a wrapper such as DDP. Each process must see a different part of the data, or I pay for eight cards and get the work of one, and the order has to change in every epoch. The total batch is now eight times as large, so I raise the learning rate and make the warm-up longer. Only one process prints and saves. And all of them must do the same number of steps, or the others wait for ever at the end. Before all this, the program should run well on one card.

Q. A training run on many cards stops moving, without any error message. What do you suspect? | gpus-talking, clusters
One process is waiting for another one that never comes. Perhaps it had less data and is already finished, or it went into an `if` that calls a collective operation only there. Perhaps one process has crashed or one card has failed, and the others don't know it. I look at where each process stands at the moment, for example with `py-spy`. For the future I set a time limit for the collective operations, and a small program watches whether the step number is growing.

Q! What belongs in a checkpoint, and how often would you save one? | clusters
The weights, the averages of the optimiser, the number of the step, the place in the data and the state of the random numbers. If something is missing, the loss makes a jump after the restart. How often depends on how long saving takes and how often something breaks. A good rule is the square root of twice the product of the two. If saving takes 2 minutes and there is a failure every two days, this gives about one and three quarter hours. I keep the last few and not only the newest, and I test the restart on the first day.

Q. In the middle of a long training, the loss suddenly jumps up. What do you do? | debugging-training, clusters
If it is a small jump that disappears after some steps, I note it and go on. If it stays high, I go back to a checkpoint from before. Then I look at the batch in which it happened, at the length of the gradients in the steps before, and at whether all the cards had the same trouble or only one, because a broken card can calculate wrongly without a message. If the data is fine, I go on from the checkpoint with a lower learning rate or stricter clipping. Some teams also skip any batch whose gradient is far too long.

Q. What is activation checkpointing? | sharded-training
During the forward pass, all the results in between have to stay in the memory, because the backward pass needs them. With this method you keep only the input of each block and forget what is inside. When the backward pass reaches the block, its forward pass is calculated once more. The step takes about a third longer, and the activations need only a small part of the memory. It is also called gradient checkpointing, and it has nothing to do with the checkpoints on the disk.
:::

## From the notebook to the users

::: ask
Q! How do you put a model behind a web address? | web-services
I write a small server, for example with FastAPI. The model is loaded once when the program starts, and not for every request. The form of the input is described and checked, so that nonsense is refused with a clear message. If many requests come at the same time, I collect them for a few milliseconds and calculate them together. There is an address that says whether the server is ready, a limit for the size and the number of requests, and a log. Then I pack everything into a container and test it with a realistic load.

Q. When does `async` make a server faster, and when doesn't it? | async-and-profiling, web-services
It helps when the program mostly waits, for a database or for another service. While one request is waiting, the same thread can work on others. It doesn't help when the program calculates, because then nobody else gets a turn. If I calculate for two seconds inside an `async def` function, the whole server stands still during this time. Such work belongs in another thread or process, or in a separate service.

Q! When would you put a queue between the website and the model? | databases-and-queues
When the work takes longer than a person wants to look at a waiting page, or when many jobs may arrive at once. The website writes down the job and answers immediately, and workers take one job after another. If a hundred videos arrive, they wait in line and nothing breaks. If a worker crashes, its job goes back into the queue. For this reason a job can be done twice, and it must not do any harm if this happens.

Q. A request to pay arrives twice, because the answer to the first one got lost. How do you prevent the customer from paying twice? | web-services, databases-and-queues
The client gives each payment its own number and sends the same number when it tries again. The server stores the number together with the result, in the same transaction as the payment. If the number comes a second time, it doesn't pay again but returns the stored result. An operation that can be repeated without harm is called idempotent. The number must be unique in the database, so that two requests that arrive at the same moment can't both get through.

Q! What is the difference between a Docker image and a container, and how do you keep an image small? | docker
The image is the finished package with the program, the libraries and a small system, and it never changes. A container is a running copy of it, and you can start many from the same image. To keep it small, I begin with a slim base, install only what is needed and leave the data and the model weights outside if they are large. If I need a compiler for one library, I build it in a first stage and copy only the result. The lines that rarely change come first, so that a new version is built quickly.

Q. What does Kubernetes do for you? | kubernetes
I write down what should be running, for example three copies of my server with one graphics card each, and Kubernetes makes sure that it is so. If a machine fails, it starts the copies somewhere else. If I release a new version, it replaces one copy after another. It asks each copy whether it is ready to take requests and whether it is still alive. For a model that takes two minutes to load, these two questions must be set up with care, or it is restarted for ever. For a single small service I wouldn't use it.

Q! How do you give a new model to the users without much risk? | ci-cd-terraform, hypothesis-tests
First I let it run in the shadow. It gets a copy of the real requests, and its answers are stored and compared, but nobody sees them. Then one percent of the users get it, and I watch the errors, the waiting times and the most important number of the business. If all is well, it goes to ten percent and further. To know whether it is really better, I compare the two groups like in any A/B test. The old model stays ready, so that I can go back within a minute.

Q. What do you test before a new model may be released? | ci-cd-terraform, evals
Besides the usual tests of the code, I check whether the new data has the expected form. Then the new model has to be at least as good as the old one on the same test set, and I also look at important groups one by one, because an average can hide a lot. It must be fast enough and fit into the memory. I send a few known examples through the finished container, because this finds mistakes in the preparation of the inputs. For language models, the collection of test cases runs here.

Q! What do you watch when a model is running? | monitoring
First the things that matter for every service: how many requests there are, how many fail, how long they take, and how full the machines are. Then the inputs. Are there suddenly many empty values, or is a column distributed differently from the training data? Then the predictions, for example whether the share of "yes" has doubled. And as soon as the true answers are known, the quality itself, which can take weeks. For language models I also watch the costs and read a sample of the conversations.

Q! What is the difference between data drift and concept drift? | monitoring
In data drift, the inputs change. A bank has learned from older customers, and now many students come. The rules may still be the same. In concept drift, the connection between the input and the right answer changes, for example because thieves have found a new trick. The inputs can look the same as before, so it is harder to notice. In both cases I first check that it isn't simply a mistake in the data. Then I train with fresh examples, and the new model has to beat the old one before it takes over.

Q. How often should a model be trained again? | monitoring
It depends on how quickly it gets worse, and this can be measured. I take an old model and test it on the data of each following month. If it loses little in half a year, training twice a year is enough. For fraud or advertisements it may have to be every day. If the whole way is automatic, a fixed plan is simple and works well. But every new model must be compared with the running one on fresh data, or one bad week of data could ruin it.

Q! How do you make sure that a result can be repeated in a year? | experiment-tracking
For each run, a program stores the commit of the code, the exact version of the data, all the settings, the seed, the versions of the libraries and the results. Nobody does this by hand for longer than three days, so I use a tool such as MLflow. The data itself lies in a file storage and gets a fingerprint. The finished model goes into a registry with a link back to its run. On graphics cards, the last digits may still differ, and I would say so.

Q. The model should run on a phone. What do you have to think about? | quantisation, distillation
First about the reason, which can be private data, places without a network, or a quick answer. Then I take a small model or teach one with a large one, and store its weights with 8 or 4 bits. It has to be converted into a format for the phone, such as Core ML or LiteRT, so that it can use the special chip in there. I measure on real phones, also on an old one: the time, the memory, the battery, and whether it gets slower when the phone gets warm. And I need a way to send a new version.

Q! A query to the database takes ten seconds. What do you do? | sql, databases-and-queues
I ask the database for its plan with `EXPLAIN`. If it reads the whole table to find a few rows, an index on the column that I search by usually solves the problem. I also check whether I fetch columns or rows that I don't need, and whether the program sends a thousand small queries in a loop where one would do. If it is a sum over years of data, I calculate it at night and store the result. More indexes aren't always better, because each of them has to be updated with every change.

Q. The cache still shows the old price, although it was changed an hour ago. What went wrong, and what do you do? | databases-and-queues
The entry in the cache lives longer than the price stays the same. The simple way is a short lifetime, for example one minute, if a minute of old prices is acceptable. Otherwise the program that changes the price must delete the entry at the same time. I would do both, because sometimes the deleting fails. And at the moment of the payment I would never trust the cache but ask the database.

Q. Where do passwords and keys belong? | cloud, docker
Not in the code, not in the image and not in Git, where they stay in the history even if somebody deletes the line. They lie in a store for secrets, and the program gets them when it starts. Even better is a role in the cloud, for which the key changes by itself every few hours. Each program gets only the rights that it needs. If a key has got out, I make it invalid at once, before I look for the person who did it.

Q. A job in Spark takes six hours. Where do you look first? | data-pipelines
At the shuffles, where rows have to travel between the machines. I filter earlier and keep only the columns that I need, so that less has to travel. If a large table is joined with a small one, the small one can be sent to all the machines. Then I check whether one part takes much longer than all the others, for example because half of the rows belong to a single customer. And I ask whether the data would fit on one good machine, since then a simple tool could be faster than the whole cluster.

Q. At three in the morning the service is down. What do you do? | monitoring, ci-cd-terraform
First I make it work again, and only then do I look for the cause. If something was released shortly before, I go back to the old version. If this isn't the reason, I check the usual suspects, such as a full disk, an expired key or another service that doesn't answer. I tell the others what I know and what I am doing. When it is over, we write down what happened, without looking for somebody to blame, and we decide what will prevent it or at least show it earlier the next time.
:::

## Designing a whole system

In this round somebody says a single sentence, such as "Find the fraud among our payments", and then you have about 45 minutes. In [[system-design]] we went through one example slowly. The most common mistake is to begin with the model. Divide your time roughly like this.

::: fig clock
Tap on a part of the hour to see what belongs there.
:::

Here are eleven such sentences, each with a plan that is short enough to remember. Try to draw your own plan first. There are other good answers, and the interviewer will be more interested in your reasons than in the choice itself.

::: ask
Q! Find the fraud among our card payments. | system-design, metrics
| | |
|---|---|
| Goal | less money lost, and few honest customers who are stopped |
| Size | 100 million payments a day are about 1,200 per second, and each answer must come within 100 milliseconds |
| Simple version | a few rules, such as "ten payments in one minute" |
| Data | who pays, where, how much, and what this card did in the last hours. The truth is known only after weeks, when customers complain |
| Model | boosted trees, which are fast and good with tables |
| Test | on later weeks than the training. Precision and recall, weighted with the money |
| Bad day | the thieves change their tricks, so train often, watch closely, and let people check a sample |

A trap is that you never learn what would have become of the payments that you stopped. So let a tiny random share of them through.

Q. When will the bus arrive? | system-design, boosting
| | |
|---|---|
| Goal | a time that people can trust, and it is worse to miss the bus than to wait for two minutes |
| Size | 6,000 buses that send their position every 30 seconds are 200 messages per second |
| Simple version | the timetable plus the delay that the bus has now |
| Data | the times between two stops on earlier days, the hour, the weekday, the rain. Positions are missing or jump, so they have to be cleaned |
| Model | predict the time for each section with boosted trees, and add up the sections |
| Test | average error in minutes, separately for 5, 10 and 20 minutes ahead, and how often the bus came earlier than we said |
| Bad day | a road is closed, or the bus sends nothing. Then show the timetable and say that it is only the timetable |

I would show a range, such as "4 to 7 minutes", because one number promises too much.

Q. Let people search their photos with words. | rag, embeddings-and-position
| | |
|---|---|
| Goal | the right photo is among the first ten results |
| Size | 100 million photos with vectors of 512 numbers are 205 GB with 32 bits, and about 50 GB with 8 bits |
| Simple version | search by date, place and file name |
| Model | a pair of networks such as CLIP, which gives photos and sentences vectors that can be compared |
| How it runs | the vector of a photo is calculated once after the upload, by workers behind a queue. For a search, only the vector of the sentence is needed |
| Search | approximate neighbours, and only among the photos of this person |
| Test | a few hundred real searches with the photos that people were looking for |
| Bad day | names of friends and rare words fail, so combine it with ordinary search in the labels |

Photos are very private. So I would ask early where they may be processed and who may look at mistakes.

Q. Remove harmful comments from our website. | llm-safety, metrics
| | |
|---|---|
| Goal | few people see something harmful, and few harmless comments disappear |
| Size | 10 million comments a day are about 100 per second |
| First | write down with examples what is forbidden. If two people don't agree, no model can learn it |
| Simple version | a list of words and a button to report a comment |
| Model | a small encoder for all the comments, and a larger model only for the unsure ones |
| Decision | very sure cases are removed at once, unsure ones go to people, and everybody can object |
| Test | precision and recall for each kind of harm, each language and each group of users |
| Bad day | people invent new spellings within days, so new examples must go into the training every week |

Q. Complete the code while a programmer is typing. | serving-llms, evals
| | |
|---|---|
| Goal | the share of suggestions that are accepted and are still there a day later |
| Speed | it must appear within about 300 milliseconds, or the person has gone on typing |
| Size | 10,000 programmers with one request every 10 seconds are 1,000 per second |
| Model | a small fast one that was trained to fill a gap between the text before and after it |
| Prompt | the lines around the cursor and pieces of other open files, with the fixed part at the beginning for the cache |
| How it runs | wait for a short pause in the typing, stop old requests, and use speculative decoding |
| Test | hide lines of real programs, let the model fill them in, and run the tests of the project |
| Bad day | it suggests secrets or code with a licence, so filter the suggestions |

Q! Build a chat with a language model for a million people a day. | serving-llms, batching-and-paging
| | |
|---|---|
| Goal | the first word within a second, and answers that people find helpful |
| Size | five messages each are 5 million a day, about 60 per second on average and perhaps 200 at the busiest time |
| Cards | with 300 tokens for each answer, this makes 60,000 tokens per second. If a test shows 5,000 for each card, you need 12 cards and a few in reserve |
| Way of a message | check who it is and how much they have used, filter, load the conversation, put it into the line for the model, stream the answer |
| Memory | send people back to the same server, so that the cache of their conversation can be used again |
| Test | a collection of cases, and an A/B test for each new model |
| Bad day | too many people at once. Then use a smaller model or shorter answers, and tell the last ones to wait |

Q! An assistant should help our customers and also change their orders. | agents, llm-safety
| | |
|---|---|
| Goal | the share of requests that are solved without a person, and satisfied customers |
| Simple version | a good page with answers and a form for the five most common wishes |
| Method | search in the help pages, and a few narrow tools, such as "show order" and "change address" |
| Rights | the program and not the model knows who the customer is, and it only shows the orders of this person |
| Limits | small changes at once, refunds above a certain sum only after a person has agreed |
| Test | invented customers with prepared orders. At the end, check in the database whether the right thing has happened |
| Bad day | it is unsure, or the customer is angry. Then hand over to a person, together with a summary |

Texts that customers write can contain instructions for the model. So the safety must lie in the tools and not in the prompt.

Q. Build an assistant that people can talk to on the telephone. | agents, serving-llms
| | |
|---|---|
| Goal | the share of calls in which the person got what they wanted, and few who hang up |
| Speed | a pause of more than a second feels wrong. This must be enough to notice that the person has finished, to begin the answer and to turn it into sound |
| Simple version | a menu with four choices, and a person behind it |
| Way of a sentence | speech becomes text while the person is still speaking, the language model streams its answer, and the voice begins after the first few words |
| Difficult | people interrupt. Then the assistant must stop at once and listen |
| Mistakes | names, numbers and accents on a bad line. So it repeats important things, such as "Was that fifteen or fifty?" |
| Test | recorded calls with many different voices, the word error rate, the time until the first sound, and whether the goal was reached |
| Bad day | it doesn't understand twice in a row. Then hand over to a person |

The caller should hear at the beginning that this is a machine, and nothing may be recorded without asking.

Q. Read the amount, the date and the sender from scanned invoices. | evals, prompting
| | |
|---|---|
| Goal | fewer hours of typing, and no wrong payment |
| Size | 50,000 invoices a month are only one or two per minute, so nothing has to be fast |
| Simple version | text recognition and a few patterns for the ten largest senders |
| Model | a model that can read pictures and fills in a fixed form, with "not found" as an allowed value |
| Checks | do the single lines add up to the total? Does the sender exist? Is the date possible? |
| Decision | if all the checks agree, it goes through. Otherwise a person sees the picture and the fields side by side |
| Test | 500 invoices that two people have typed in, and the share of right values for each field |
| Bad day | a sender changes its form, and the share of cases for people rises. This is also the alarm |

Every correction by a person is a new example for the next version.

Q. Choose the advertisement that this person sees. | system-design, logistic-regression
| | |
|---|---|
| Goal | income in the long run, so also few people who leave because they are annoyed |
| Size | 10 billion a day are more than 100,000 per second, and there are about 50 milliseconds |
| Simple version | the average rate of clicks for each advertisement |
| Data | the person, the advertisement, the page and the hour. Only about 1% are clicks, and some clicks are fake |
| Model | first a quick choice of a few hundred candidates, then a network with vectors for people and advertisements |
| Important | the probability must be right and not only the order, because the price is calculated from it. So check the calibration |
| Test | log loss on the next day, and then an A/B test with the income and with the people who leave |
| Bad day | the model is some hours old, and new advertisements are unknown, so train all the time and show new ones sometimes by chance |

Q. Train a language model with 70 billion weights on 1,024 cards. | scaling-laws, model-parallel, clusters
| | |
|---|---|
| Goal | the best model for a fixed amount of money, for these languages and tasks |
| Work | with 2 trillion tokens it is $6 \cdot 7 \cdot 10^{10} \cdot 2 \cdot 10^{12} = 8.4 \cdot 10^{23}$ calculations. At 40% of the speed of 1,024 H100 cards, this takes about 24 days |
| Before | clean the data, remove duplicates and test questions, and train small models with 1% of the work to choose the settings |
| Division | 8 cards for each layer, 4 groups in a pipeline, and 32 copies |
| Numbers | BF16, with FP32 for the weights in the optimiser |
| Failures | with so many cards something breaks about every two days, so save the state every hour or two and restart automatically |
| Watch | the loss, the length of the gradients, the tokens per second, and small tests every few thousand steps |
| Bad day | the loss jumps. Go back to the last good state, look at the data, and lower the learning rate |
:::

## Questions about you

Nearly every interview begins with you and ends with you. Many people prepare only for the technical part, and then they are surprised by "So, tell me something about yourself". There are no right answers here, so below each question I tell you what a good answer contains. Write yours down once in a few key words, and then say it aloud until it sounds like you.

::: ask
Q! Tell me something about yourself. | where-next
Take one minute. Say what you do now, one thing that you have built or found out and are proud of, and why you are interested in this job. Leave out your school years, unless something from them belongs to the story. It should end at a point where they want to ask more, for example "and this is how I came to work with speech". Many people tell their whole life here, and after three minutes nobody is listening any more.

Q! Tell me about one of your projects. | where-next
Choose one that you know in every detail. Begin with the problem and for whom it mattered. Then say what you did, and be clear about which part was yours if there was a team. Give the result as a number and compare it with something simple. End with what doesn't work yet. They will ask about your decisions, so for each of them you should know what the other possibility was and why you didn't take it.

Q. What was the hardest mistake that you have ever had to find? | debugging-training
Tell it like a detective story. What did you see, what did you suspect first, and how did you find out that it was something else? The best stories are those in which the cause was small and silly, and the way to it was careful. At the end, say what you changed so that it can't happen again, such as a new test. They want to hear whether you search with a plan or just try things out.

Q. What would you do differently today in this project? | where-next
If you say "nothing", they will think that you haven't learned anything. Choose something real, for example that you began with a complicated model before you had a baseline, or that you collected the test data too late. Say what it cost you and how you do it now. It should be a true weakness of the project but not a sign that you are careless.

Q! How do you know that the improvement came from your change? | hypothesis-tests, reading-papers
Say what you compared, and that only one thing was different between the two. Say how many times you repeated it and how large the differences were without any change. If you have only a single run with a single seed, admit it, and say what you would do with more time. This question decides whether they trust all your other numbers.

Q. Explain your project to somebody who knows nothing about computers. | learning-from-data
Leave out all the technical words and use a comparison from daily life. "The program listens to a language that hardly any computer understands, and writes down what it hears" says more than the name of the network. Stop after three or four sentences and ask whether it was clear. In a company, you often have to explain things to people who decide about money and have never seen a matrix.

Q. Tell me about a time when you disagreed with somebody in your team. | git
Choose a disagreement about the matter and not about a person. Say what both sides wanted and why the other view made sense too. Then tell how it was decided, for example with a small test that took one day. It is no problem if you were wrong. It is a problem if everybody in your story is stupid except you.

Q! How do you use AI when you write programs? | prompting, projects-and-tests
Be honest, because nearly everybody uses it. Say for what, for example for tests, for unfamiliar libraries, or to find mistakes. Then say what you never hand over. You read every line before it is used, you can explain it, and you don't put secret code into a service that isn't allowed. Ask before the interview whether you may use such tools in it. Some companies want you to, and others forbid it.

Q! Why do you want to work here? | where-next
Find out before the interview what the team really does. Read one of their articles, try their product, or look at their code if it is open. Then name one thing that interests you and say how it fits with something that you have done. "I have read how you cut your waiting times in half, and I would like to know how you test such changes" is much better than praise for the famous name.

Q! Do you have any questions for us? | where-next
Always have some. Good ones show that you think about the work. What would I do in the first three months? How do you find out whether a model is good enough to be released? What is the biggest problem that the team has at the moment? Who looks after the system when something breaks at night? You are also finding out whether you want to work there. If all the answers are vague, this tells you something too.
:::

::: quiz
Q. A design interview begins with "We want to recommend music. How would you do it?" What is your first sentence?
+ A question about the goal and the number of users | Yes. Without them, you can't know which solution fits.
- The name of the model that you would use | You would choose the answer before you know the question.
- A drawing of all the services in the cloud | The drawing comes later, and it should begin with the simplest version.
Q. A kernel adds two long vectors and reaches 2% of the arithmetic speed of the card. What do you say?
+ This is normal, because the memory is the limit here | Yes. For each addition, 12 bytes have to be moved. Compare it with the speed of the memory and not with the units.
- It needs more threads | If the memory is busy already, more threads only wait longer.
- It should be written in Triton | The memory wouldn't get any faster.
Q. After the release of a new version, the errors rise from 0.1% to 4%. What do you do first?
+ Go back to the old version | Yes. The search for the cause can wait until the users can work again.
- Look for the mistake in the new version | This can take hours, and all this time the users have the problem.
- Wait and see whether it gets better | It rarely does.
Q. The KV cache of a conversation takes 0.5 GB, and 60 GB are free on the card. What limits the number of people?
+ The memory, at about 120 conversations | Yes. After that, somebody has to wait or another card is needed.
- The calculating units, at about 10 conversations | With so few people, the units are mostly bored.
- Nothing, because the weights are shared | The weights are shared, but each conversation needs its own cache.
Q. They ask what your last project was good for, and it didn't work in the end. What do you say?
+ What you tried, why it failed, and what you know now | Yes. A failed project that you understand says more than a success that you can't explain.
- That it worked, more or less | The next questions will show that it didn't.
- That it was the fault of the others | Then they imagine what you will say about them one day.
:::
