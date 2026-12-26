---
needs: serving-llms, databases-and-queues
---
In the last chapter we saw that a card should serve as many people as possible at the same time. This sounds easy, but people don't behave in an orderly way. They come at different moments. One of them wants a yes or a no, and another one wants an essay. In this chapter you will see how modern servers bring order into this, with two ideas that made them many times faster. Both of them were borrowed from operating systems, which have had the same problems for fifty years.

## The bus and the escalator

The simple way to serve several people at once is to collect a group of requests, process them together, and then take the next group. It works like a bus. The bus waits until enough people have come, and nobody can get off before the last stop. If one of eight answers is ten times longer than the others, seven places stay empty for most of the time, and the people in the line outside are waiting for nothing.

An escalator does it better. People step on whenever they come, and step off when they have arrived. In a language model this is possible, because each token is a separate step. After every step, the server looks whether an answer is finished. If so, it takes it out and puts the next request into the free place. This is called ==continuous batching==.

::: fig seats
A card with four places. Each colour is one request. Compare the two ways.
:::

This idea was published in 2022 under the name Orca, and today every serious server works like this.

## The puzzle with the memory

The second problem is the KV cache. When a request begins, nobody knows how long the answer will be. So the first servers reserved space for the longest possible answer, for example 2,048 tokens. If the answer then had 50, nearly all of the space was wasted. And because every conversation needed one long piece without a gap, there were many holes between them that were too small for anybody. Measurements showed that only 20% to 40% of the memory was really used.

Operating systems solved this puzzle long ago. They cut the memory into small pages of equal size, and a program gets one page after another, wherever there is a free one. A table remembers where the pages are. In 2023, a group in Berkeley did the same with the KV cache. The method is called ==PagedAttention==, and the server that they built around it is ==vLLM==.

::: fig pages
The memory for the KV cache. Let the conversations grow, and compare one long piece for each with small blocks.
:::

The cache is divided into blocks for 16 tokens, for example. A conversation gets a new block only when the last one is full. So at most a few places at the end are wasted. With the same card you can now serve two to four times as many people.

If the memory is full nevertheless, the server takes away the blocks of the newest request, puts it back into the line, and calculates its cache again later.

## Sharing the beginning

There is another advantage. Many requests begin with the same text. All the users of a company share the same system prompt, and in a conversation everything that was said before comes back with each new message. If the beginning is the same, the keys and values are the same as well. So two conversations can simply point to the same blocks. This is called ==prefix caching==.

For the user, the pause before the first token almost disappears, because only the new part has to be read. For you, it saves a large part of the prefill. This is also the reason for the advice in [[prompting]] to put the fixed part of the prompt at the beginning. If the very first token is different, nothing can be shared.

The server SGLang, which is another popular choice, stores all the known beginnings in a tree. It finds the longest common part of a new request very quickly, and it was the first to use this idea in full.

## Long questions and short steps

Imagine that forty people are watching their answers appear, and then somebody sends a document with 30,000 tokens. Reading it takes a second or two, and during this time nobody gets a new token. For the forty others, the text freezes.

One remedy is to cut the long question into pieces of perhaps a thousand tokens. In each step, the server processes one piece together with the next tokens for everybody else. This is called ==chunked prefill==. The newcomer waits a little longer, and nobody freezes.

Large services go further. They use some of their cards only for reading and others only for writing. When a question has been read, its KV cache is sent over the fast network to one of the writing cards. In this way both groups can be tuned for their own kind of work. This is called disaggregated serving.

## Using it

You don't have to build any of this. To start a server with vLLM, one line is enough.

```sh
vllm serve Qwen/Qwen2.5-7B-Instruct \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.9 \
    --max-num-seqs 256
```

After this, the server answers at port 8000 in the form that you know from [[prompting]], and the program with the client from that chapter runs without any change.

The settings are easy to understand now. The first number limits the length of a conversation. If you allow less, more conversations fit. The second one says how much of the card may be used. After the weights are loaded, everything that is left becomes blocks for the KV cache. And the third one is the highest number of requests in one step. If the model is too large for one card, `--tensor-parallel-size 2` divides it among two, as in [[model-parallel]].

| Program | Good for |
|---|---|
| vLLM | nearly everything, it supports the most models and kinds of cards |
| SGLang | many requests with a common beginning, agents, answers in a fixed form |
| TensorRT-LLM | the last bit of speed on cards from NVIDIA, with more work to set it up |
| llama.cpp | a laptop, a phone, or a computer without a large card |

Their speeds change with each version, and each project shows the test in which it wins. So measure them with your own model and your own kind of requests.

::: try
A server has 60 GB for the KV cache, and each token needs 128 KB. The conversations have 1,500 tokens on average, but some of them reach 8,000. How many conversations fit, if you reserve the longest possible length for each? How many fit with blocks?
---
```py run
tokens = 60e9 / (128 * 1024)
print(f"{tokens:,.0f} tokens fit into the memory")
print(f"with 8,000 reserved for each: {tokens / 8000:.0f} conversations")
print(f"with blocks of 16 tokens:     {tokens / (1500 + 8):.0f} conversations")
```

With blocks, about half a block is wasted for each conversation, which is 8 tokens. So more than five times as many people can be served. In reality you leave some reserve, because it can happen that many conversations get long at the same time.
:::

::: quiz
Q. What is different in continuous batching?
+ After each token, finished requests leave and new ones come in | Yes. No place stays empty while somebody is waiting.
- The batches are larger | They may be, but the important thing is that they change all the time.
- Each request gets its own card | This would be the opposite of batching.
Q. What does PagedAttention avoid?
+ Memory that is reserved and never used | Yes. A conversation gets a new block only when it needs one.
- The calculation of the attention | The attention is calculated as before. Only the storage is different.
- Long conversations | They are possible, and they are stored more cleverly.
Q. Two requests have the same system prompt, but the first one begins with the current time. Can they share their cache?
+ No, because the beginnings are different | Yes. Put changing things at the end, and then the common part can be used again.
- Yes, since most of the text is the same | Each key and value depends on everything that comes before it.
- Yes, if both come from the same user | It only depends on the tokens.
Q. A very long question makes the answers of all the others freeze. What helps?
+ Cutting the reading into pieces, so that others get their tokens in between | Yes. This is chunked prefill.
- A higher temperature | This changes the choice of the tokens and not the speed.
- A larger batch | The step would take even longer.
:::
