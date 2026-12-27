---
needs: ml-questions, modern-llms, evals
---
Good mechanics can hear from the next room what is wrong with an engine. They don't know every car that has ever been built, but they know how an engine works. With language models it is the same. A new one appears every week, and nobody expects you to know all their names. In an interview, people want to see whether you know what happens under the bonnet, and whether you can tell from a symptom where to look.

This chapter has 108 questions. The first half is about the models themselves, from tokens to training with rewards. The second half is about the things that people build with them, such as a search in documents, agents, and tests. How a model is served to thousands of users, and what happens on the graphics card, comes in the next chapter.

As before, begin with the questions that are marked with "first", and say your own answer aloud before you open mine.

::: draw
:::

## Numbers that you can work out in your head

Sooner or later somebody will ask, "And how much memory would that need?" You don't have to be exact. But you should be able to say within half a minute whether it is ten gigabytes or a thousand. Only a few numbers are needed for this.

| What | How much |
|---|---|
| English text | about 4 letters, or three quarters of a word, for each token |
| One weight with 16 bits | 2 bytes |
| Training with Adam | about 16 bytes for each weight |
| Weights in one block with the width $d$ | $12d^2$ |
| Calculations for a whole training | 6 · weights · tokens |
| Tokens to read, by the rule of Chinchilla | 20 for each weight |
| Memory of an H100 | 80 GB, which can be read with 3.35 TB per second |

::: fig napkin
Work it out in your head, and tap on the number that comes closest.
:::

## Tokens and attention

::: ask
Q! Why do language models work with tokens, and not with letters or whole words? | tokenisation
With single letters, a text becomes about four times as long, and the work of attention grows with the square of the length. With whole words, the list would never end, and the model couldn't read a name or a typing mistake that it has never seen. Tokens lie in between. Common words are one piece, and rare words are put together from several pieces, so that every text can be written.

Q! How does byte pair encoding find its pieces? | tokenisation
It begins with single bytes and counts which two neighbours appear together most often. This pair becomes a new piece, and the counting starts again. After perhaps a hundred thousand rounds the vocabulary is finished. To cut a new text, you apply the same rules in the same order. All of this is only counting, and no neural network takes part in it. WordPiece, which BERT uses, chooses the pairs by a slightly different rule. The program SentencePiece treats the space as a character like any other, which helps with languages that write without spaces.

Q. Why do these models have trouble counting the letters in a word? | tokenisation
Because they never see the letters. A word like "strawberry" arrives as one, two or three numbers, and you can't read from a number how often the letter r appears in it. The model has to know the spelling from somewhere else in its training. Long numbers have a similar problem, since their digits are cut into groups. It helps to let the model write the word letter by letter first, or to let it run a small program.

Q! What happens between your question and the first word of the answer? | transformer, generating-text
The text is cut into tokens, and each token picks its row from a large table, which gives a vector. The vectors go through the blocks one after another. In each block, attention collects information from the earlier tokens, and then the MLP works on each token by itself. Both results are added to the vector. At the end, the vector of the last token is compared with every token in the vocabulary. This gives a score for each of them, softmax turns the scores into probabilities, and one token is drawn.

Q! Explain queries, keys and values. | attention
Each token makes three vectors out of its own. The query says what this token is looking for, and the key says what it has to offer. The value is what it hands over if somebody is interested. You take the dot product of one query with all the keys, and softmax turns the results into shares. The new vector is the sum of all the values, weighted with these shares. In this way the word "it" can find the noun that it stands for.

Q! What is the difference between self-attention and cross-attention? | attention
In self-attention, the queries, the keys and the values all come from the same text. In cross-attention, the queries come from one side and the keys and values from another. When a model translates, the new sentence asks the questions and the original one gives the answers. When a model paints a picture from a description, the picture asks and the description answers. The calculation is the same in both cases.

Q! Why are the scores divided by the square root of d? | attention
Suppose that the numbers in the query and in the key are random with a spread of 1. Then their dot product has a spread of $\sqrt{d}$, because it is a sum of $d$ products. With such large scores, softmax would give nearly everything to one token, and the gradient for all the others would disappear. If you divide by $\sqrt{d}$, the spread is 1 again, no matter how long the vectors are.

Q! Why does attention have several heads? | attention
One head can only make one mixture for each token. But a verb may need its subject and at the same time the little word "not" that stands in front of it. With eight heads, the vector is cut into eight parts, and each head looks for something of its own. This costs no more than one large head, because each of the eight works with vectors of only an eighth of the length.

Q! What is the causal mask for? | attention, build-a-gpt
In the training, the model predicts the next token at every place of the text at the same time. Without the mask it could look at the next token and copy it. So the scores for all the later tokens are set to minus infinity before the softmax, and they get a share of zero. This brings a second advantage. What an early token has calculated never changes when the text gets longer, and only for this reason we can keep it in a cache.

Q! The word "bank" has two meanings. How does a model keep them apart? | embeddings-and-position, attention
In the table at the beginning there is only one vector for this token, so at first there is no difference. Then attention brings in information from the neighbours. Near "river" the vector is moved in one direction, and near "money" in another, and after a few blocks the two are far apart. Older methods such as word2vec stopped at the table. There, a word had the same vector in every sentence.

Q! How does the model know in which order the words stand? | embeddings-and-position
From attention alone it wouldn't know. If you mixed up the earlier words, each of them would still get the same share. GPT-2 therefore adds a learned vector for each place in the text. Most models today use RoPE. It turns pairs of numbers in the queries and keys by an angle that grows with the place. In the dot product only the difference between two angles is left, so the model sees how far two tokens are apart. For longer texts one can turn everything more slowly.

Q! How do the work and the memory grow with the length of the text? | attention, generating-text
Every token looks at all the tokens before it, so a text that is twice as long means four times as much work for the attention. The KV cache only doubles. For short texts most of the time goes into the MLP, and attention takes over when the texts get long. Writing down the whole table of scores would also need memory that grows with the square, but FlashAttention avoids this.

Q. What does the MLP do, and where are most of the weights? | transformer
Attention carries information from one token to another. The MLP then works on each token alone, with the same weights for all of them. If the vector has the length $d$, the attention has $4d^2$ weights and the MLP has $8d^2$, so two thirds of a block belong to the MLP. Experiments suggest that much of what a model knows about the world is stored there.

Q. How many weights does a GPT have with a width of 768, 12 blocks and a vocabulary of 50,257? | transformer
One block has $12 \cdot 768^2$ weights, which is about 7 million, so twelve of them have 85 million. The table of the tokens has $50{,}257 \cdot 768$, which is about 39 million. Together this makes 124 million, and it is the smallest GPT-2. The table of the positions and the bias terms are so small that you can leave them out.

Q. Where in the block does the normalisation stand, and why? | transformer, healthy-training
In the first transformer it stood behind each part, after the addition. Today it stands in front of the attention and in front of the MLP, which is called pre-norm. Then nothing lies on the way of the skip connections from the first block to the last one, and the gradient can run back along it without being changed. Deep models can be trained much more easily in this way. At the very end, one more normalisation is needed.

Q! What is the difference between a model like BERT and a model like GPT? | transformer
GPT is a decoder. Each token sees only the ones before it, and so the model can write. BERT is an encoder. Each token sees the whole text in both directions, and it has learned by guessing words that were hidden. It can't write, but for its size it understands a finished text very well. If I only have to sort emails or make vectors for a search, a small encoder is often good enough and costs very little.

Q! What exactly does a language model learn from? | build-a-gpt, information
It gets a piece of real text, and at every place it has to predict the next token. The loss is the cross-entropy, which is the negative logarithm of the probability that it gave to the right token. The average is taken over all the places, so a text with a thousand tokens gives about a thousand exercises at once. At each place the model sees the real text before it, and not its own guesses. This is called ==teacher forcing==.

Q. What are logits? | generating-text, information
They are the raw scores that the last layer gives to all the tokens, before the softmax. Only the differences between them matter, so you can add the same number to all of them and nothing changes. Everything that steers the writing works on the logits. The temperature divides them, and a token that is forbidden gets minus infinity. Many services can also return the logarithm of the probabilities, and from this you can see how sure the model was when it wrote "yes" and not "no".

Q. What is perplexity? | information
It is $e$ to the power of the average loss. If the loss is 2.3, the perplexity is 10, and this means that the model is as unsure as if it had to choose among ten equally likely tokens. You can only compare two models in this way if they use the same tokens and the same text. A low perplexity also doesn't promise that the model gives helpful answers.

Q. What is weight tying? | transformer
At the beginning, a table turns tokens into vectors. At the end, a layer turns vectors into a score for each token. Both have one row for each token, and so one can use the same numbers for both. In a small model, this saves a large part of all the weights. In a very large model the table is only a small part anyway, and people often keep the two separate.
:::

## What newer models changed

::: ask
Q! What does a model like Llama do differently from GPT-2? | modern-llms
The plan is the same, and only some parts have been exchanged. The normalisation is RMSNorm, which only divides by the typical size of the numbers. The MLP has a gate and is called SwiGLU. The positions come from RoPE and not from a table. The bias terms are gone, and several query heads share one set of keys and values. The largest difference is somewhere else, though. GPT-2 read about 40 GB of text, and Llama 3 read 15 trillion tokens.

Q! What is grouped-query attention, and what is it good for? | modern-llms
The KV cache stores a key and a value for each token in every head and every layer, and for long texts this gets very large. In grouped-query attention, for example four query heads share one set of keys and values. Then the cache needs only a quarter of the memory, and less has to be read for each new token. The answers hardly get worse. If all the heads share a single set, the quality suffers a bit more.

Q. How does DeepSeek make its KV cache smaller? | modern-llms
With a method called multi-head latent attention. For each token, the keys and values of all the heads are squeezed into one short vector, and only this vector is stored. When it is needed, two small matrices unfold it again. So the cache is small, and still every head has its own keys and values. The price is a more complicated program and a little more calculation.

Q! How does a mixture of experts work, and what are its disadvantages? | modern-llms
The MLP in each block is replaced by many smaller ones, and a small layer, the router, picks a few of them for each token. DeepSeek-V3 has 671 billion weights, but only 37 billion of them are used for a token. So it knows as much as a very large model and calculates like a much smaller one. But all the weights still have to be in the memory. The training must also take care that the router doesn't always choose the same few experts. And if the experts lie on different cards, the tokens have to be sent to and fro.

Q. A model can read 200,000 tokens. Does it use all of them equally well? | rag, modern-llms
Usually not. In many tests, models find something more easily if it stands at the beginning or at the end of a long text than if it stands in the middle. It gets harder still if the answer has to be put together from several places. So I would put the important things at the beginning or the end, leave out what isn't needed, and test it with my own documents. The number in the advertisement only says how much fits in.

Q. A model was trained with texts of 8,000 tokens. How can it learn to read 100,000? | embeddings-and-position, modern-llms
If the positions come from RoPE, the model has never seen the angles that belong to the later places. So you turn everything more slowly, until the 100,000 places fit into the range that it knows. Better methods, such as YaRN, slow down some of the pairs more than others. Then you train it for a short time with long texts. For the memory and the time you need FlashAttention or layers that look only at the neighbourhood. In the end you must test whether it really finds something in the middle.

Q. What does FlashAttention do? | fast-pytorch, cuda-memory
It gives the same result as ordinary attention, and it gets there faster. For a long text, the table of scores doesn't fit into the small fast memory on the chip. It would have to be written to the main memory and read again, and this takes longer than the calculation itself. FlashAttention works through the table in tiles and finishes each tile while it is still in the fast memory. The number of calculations stays the same, but the memory no longer grows with the square of the length.

Q. How can a language model look at a picture? | transformer
Another network cuts the picture into small squares and makes a vector out of each. A small layer translates these vectors into the space of the language model, and then they stand in the row between the words, as if they were tokens. The attention can look at them like at anything else. Often both networks are trained separately first, and afterwards the connection is trained with pairs of pictures and texts.

Q! What is a reasoning model? | preferences, scaling-laws
It is a model that writes down its thoughts before it answers, often for hundreds or thousands of tokens. It has practised with tasks that a machine can check, such as calculations and programs. Nobody showed it how to think. It got a reward when the result was right, and it found out that it is right more often when it writes down the steps and checks them. For hard questions this helps a lot. For easy ones it only costs time and money.

Q. Are there language models without attention? | rnn, modern-llms
Yes. So-called ==state space models==, of which Mamba is the best known, read the text token by token and keep a state of a fixed size, a little like a recurrent network. But they are built in such a way that the training can still be done in parallel. The work grows only in step with the length, and there is no cache that gets larger and larger. On the other hand, they can't look up an exact word from far back as easily. So many newer models mix a few layers of attention with many layers of this kind.
:::

## Training a model from the beginning

::: ask
Q. How do you turn the internet into training data? | pretraining-data
You take the raw pages, for example from Common Crawl, and pull out the main text without menus and advertisements. Then you find out the language and throw away pages that are obviously rubbish, with simple rules such as "nearly no full stops". After that come the duplicates, and they are a large part. A small classifier can sort the rest by quality. Private data and the questions of known tests have to go too. In the end you mix in good sources, such as books, science and code, and you decide how large the share of each should be.

Q. Why is it so important to remove duplicates? | pretraining-data
A model learns a text by heart if it reads it a hundred times, and later it may write it out word for word, including somebody's phone number. The computing time is also wasted. And if a test question is among the copies, the results look better than they are. Exact copies are easy to find with a hash. For texts that are only nearly the same there is MinHash, which compares the small groups of words that they contain.

Q! What did the Chinchilla paper show? | scaling-laws
Before it, people built larger and larger models and let them read about the same amount of text. The paper showed that for a fixed amount of computing, the size and the text should grow together, and that about 20 tokens for each weight are a good choice. A model with 70 billion weights that had read more was better than one with 280 billion. Today many models read far more than 20 tokens for each weight. It makes the training more expensive, but the small model that comes out is cheaper to use, and it is used for years.

Q. How long would it take to train a model with 7 billion weights on 2 trillion tokens? | scaling-laws
The rule is 6 times the weights times the tokens, so $6 \cdot 7 \cdot 10^9 \cdot 2 \cdot 10^{12} = 8.4 \cdot 10^{22}$ calculations. An H100 can do nearly $10^{15}$ in a second, but in practice you may get 40% of it. With a thousand cards this makes $4 \cdot 10^{17}$ in a second, and so the training takes about 210,000 seconds, or two and a half days. If one card costs 2.50 dollars an hour, the bill is about 150,000 dollars. The runs that failed before come on top.

Q! How much memory does a model with 7 billion weights need? | scaling-laws, quantisation
To use it, you need 14 GB with 16 bits for each weight, 7 GB with 8 bits, and about 4 GB with 4 bits. The KV cache comes on top, and it grows with the length and the number of conversations. To train all the weights with Adam, you need about 16 bytes for each of them: 4 for the weight, 4 for the gradient and 8 for the two averages. This makes 112 GB, and then you haven't stored any activations yet.

Q! What is the difference between a base model and a chat model? | fine-tuning, preferences
A base model has only learned to continue texts from the internet. If you ask it a question, it may answer with three more questions, because it has seen such lists. A chat model has been trained further with examples of good conversations, and then with comparisons or rewards. It has learned to answer, to ask back and to refuse. If I want to fine-tune a model for a very special form of text, the base model can be the better start. For an assistant I would start from the chat model.

Q. What happens if a model learns from texts that other models have written? | pretraining-data, distillation
It depends on how they were chosen. If you take everything without looking, mistakes are copied, rare things get lost, and from one generation to the next the texts become more and more alike. This is called ==model collapse==. But chosen texts can help a lot, for example exercises whose results have been checked, or explanations by a stronger model. So I would check them, mix them with real texts, and take care that rare things stay in.

Q. When would you train a language model from the beginning? | scaling-laws, fine-tuning
Hardly ever. It is worth thinking about if the data has nothing to do with ordinary text, such as DNA or the signals of a machine, or if the law demands that you know every text that went in. Otherwise I would take an open model and let it read more texts from my field, which costs a small part of the money. And before that I would check whether a good prompt and a search in my documents are already enough.

Q. The model should work in a language for which there is very little text. What do you do? | tokenisation, pretraining-data, fine-tuning
First I look at how the tokeniser cuts this language. If each letter becomes three tokens, everything will be slow and hard to learn, and I would add new tokens for the common pieces. Then I would let an open model go on reading with everything that I can find, such as news, books and transcribed speech, mixed with some English so that it doesn't forget what it knew. Translated texts help too, but they often sound stiff. Most of all I need speakers of the language, who write a small collection of test questions and judge the answers.
:::

## Changing a finished model

::: ask
Q! When do you write a better prompt, when do you add a search, and when do you fine-tune? | fine-tuning, rag, prompting
I begin with the prompt, because this takes minutes and is often enough. If the model lacks facts that are new, private or change often, I search for them and put them into the prompt. I fine-tune if the behaviour is wrong although the instructions are clear, for example because the answer must always have a special form, or if a small cheap model should do one narrow task very well. Fine-tuning is a poor way to teach facts. And before any of this I would collect test cases, or I couldn't tell whether something has helped.

Q. When are good examples enough, and when do you need comparisons? | fine-tuning, preferences
I always begin with examples, because they show what an answer should look like, and for a format or a narrow task this is enough. Comparisons help when there is no single right answer but people can say which one is better, as with the tone or the length. They also help when the model should stop doing something, since a good example never shows the mistake. The two answers of a pair should come from the model itself, so that it learns from what it really does.

Q! How does LoRA work? | fine-tuning
The large weight matrix stays frozen. Next to it you train a correction, which is the product of two thin matrices. For a layer of 4,096 by 4,096 and the rank 16, the two have 131,072 weights together, less than one percent of the 17 million in the layer. It works because the change that a new task needs is usually simple, compared with everything that the model already knows. The result is a small file. You can add it to the weights once and for all, or keep several of them for different tasks.

Q. In LoRA, one of the two matrices begins with zeros. Why only one? | fine-tuning, backpropagation
Because one is zero, their product is zero, and at the start the model behaves exactly like before. If both were zero, nothing would ever move. The gradient of each matrix is multiplied by the other one, so both gradients would be zero as well.

Q. What does the rank do, and how do you choose it? | fine-tuning
It says how complicated the correction may be. With a small rank, the file is small and the model can't learn the examples by heart so easily. With a large one, it can learn more difficult things. I would begin with 8 or 16 and only go up if the training loss stays too high. The learning rate and the quality of the examples usually matter more than the rank.

Q! What is QLoRA? | fine-tuning, quantisation
It is LoRA on top of a model whose frozen weights are stored with only 4 bits each. These weights aren't trained, so it doesn't matter much that they are a little inexact. The thin matrices are kept with 16 or 32 bits, because they need the small steps. In this way a model with 8 billion weights takes about 4 GB and not 16, and you can train the correction on an ordinary gaming card.

Q. How else can you train only a small part of a model, besides LoRA? | fine-tuning, cnn
You can freeze everything except the last layers. You can put small new layers between the old ones, which are called adapters. Or you train only a few vectors that stand in front of the text, like words that nobody can pronounce, and this is called prompt tuning. All of these give small files too. LoRA is the most popular because the quality is good, and because its correction can be added to the weights in the end, so that the model doesn't get slower.

Q. You train on conversations. Which tokens should count for the loss? | fine-tuning
Only the tokens of the answers. The model should learn how to answer and not how to imitate the questions of the user. For the other tokens you do the forward pass and ignore the prediction, which is called loss masking. In PyTorch you set their labels to −100, and the cross-entropy leaves them out. And the special token at the end of the answer has to count, or the model never learns to stop.

Q. How many examples do you need for fine-tuning, and what should they look like? | fine-tuning
For a style or a format, a few hundred to a few thousand good ones are often enough. They should be as varied as the real requests, and they should contain the difficult cases and also some where the right answer is "I don't know". A few wrong examples do more harm than you would think, so I would read them myself before the training. A thousand careful examples are usually better than fifty thousand that somebody has collected without looking.

Q. After the fine-tuning, the model does its task well, but it has become worse at everything else. What do you do? | fine-tuning
It has forgotten something, because the new examples pulled all the weights in one direction. I would train for a shorter time and with a smaller learning rate, or use LoRA. It also helps to mix in some general conversations, so that the old abilities are practised as well. And if the model has only this one task, I would ask whether it matters at all.

Q. The fine-tuned model was good in your test and talks nonsense on the server. What is your first thought? | fine-tuning, serving-llms
The chat template. In the training, a conversation was written down with certain special tokens, for example to show who is speaking. If the server uses a different form, or adds the start token twice, the model sees something that it has never learned, and there is no error message. I would print the exact tokens in both places and compare them. After that I would check the temperature and whether the server has loaded the right adapter.

Q! Explain RLHF. | preferences
The model writes two answers to the same question, and people choose the better one. From many such pairs, a second network learns to give marks, and it is called the reward model. Then the language model practises. It writes answers, the reward model gives marks, and answers with good marks become more likely. At the same time, the model is punished if it moves too far away from where it started. In this way it learns things that are easy to judge and hard to demonstrate, such as being polite or helpful.

Q. Why does the model have to stay close to the original one? | preferences
The reward model is only a network and has weak points. If you let the language model look for the best mark without any limit, it finds these points, for example that long answers or a lot of praise get good marks, and in the end it writes nothing else. This is called reward hacking. So one measures with the KL divergence how far the probabilities have moved, and subtracts this from the reward.

Q. After the training with rewards, the model refuses harmless questions. What do you do? | preferences, llm-safety
Probably caution was rewarded too often. I collect harmless questions that sound dangerous, such as "How do I kill a process in Linux?", and measure how many of them are refused. Next to it I measure how many of the really dangerous ones are answered. Then I add pairs in which the helpful answer is the chosen one, and make the rules for the judges clearer. Both numbers have to be watched together, because it is easy to improve one of them at the cost of the other.

Q! How does DPO differ from RLHF? | preferences
DPO uses the pairs directly, without a reward model and without letting the model practise. For each pair, it makes the chosen answer more likely and the rejected one less likely, always compared with the original model. The formula is the one of logistic regression. This is much simpler and more stable, and one card can be enough. On the other hand, the model learns only from answers that already exist and never from its own latest mistakes.

Q. What is GRPO, and when would you use it? | preferences
You use it when a program can check the result, as in mathematics or programming. The model writes a group of answers to the same question, for example 16. Answers that are better than the average of the group become more likely, and the others become less likely. Because the group itself says how hard the question is, no second network is needed for this. The work goes into the reward function. If it has a hole, the model will find it, for example by changing the tests and not the program.

Q. Why would you distil a large model, and not simply train a small one? | distillation
The large one can tell the small one more than the data can. For one word, the data only says which one came next. The teacher gives a probability for every possible word, and it can also write answers to questions for which there are no labels. So the small model learns faster and gets better than it would alone. It is worth it if you have one narrow task and many requests. You should also read the licence, because some companies forbid training with the answers of their models.

Q. A hundred customers each want a model that writes in their own style. How do you do this without a hundred servers? | fine-tuning, serving-llms
I would keep one base model in the memory and train a small LoRA adapter for each customer. An adapter often has less than 100 MB, so hundreds of them fit next to the model or can be loaded when they are needed. Servers such as vLLM can even answer requests for different adapters in the same batch. Before I build this, I would try whether a prompt with a few examples from each customer is already good enough.
:::

## Writing the answer

::: ask
Q! What do temperature, top-k and top-p do? | generating-text
All three change how the next token is drawn. The temperature divides the scores before the softmax. A small one makes the likely tokens even more likely, and a large one gives the others a better chance. Top-k allows only the $k$ best tokens. Top-p goes down the list until the probabilities add up to $p$, so it allows few tokens when the model is sure and many when it isn't. For calculations and code I would use a low temperature, and for ideas a higher one.

Q! How can you get better answers from the same model if you may spend more time? | preferences, prompting
You can let it think longer before it answers. Or you ask the same question ten times with some temperature and take the most common result, which is called self-consistency. If a program can check the result, as with code that has tests, you let the model try until one attempt passes. You can also let a second model choose the best of several answers. All of this costs many times as much, so I would keep it for the hard questions.

Q. The temperature is 0, and still the same question gets two different answers. How can that be? | generating-text, number-formats
With a temperature of 0 the server always takes the token with the highest score. But the scores can differ in the last digits. The question is calculated together with those of other users, and depending on the size of the batch the numbers are added up in a different order. In 16-bit numbers, a different order gives a slightly different sum. If two tokens are almost equally good, this decides between them, and from there on the texts go different ways. The company may also have changed the model.

Q! What is the KV cache, and how large does it get? | generating-text, batching-and-paging
When the model writes a new token, it needs the keys and values of all the tokens before it. They never change, so one keeps them and doesn't calculate them again each time. For each token, every layer stores a key and a value for each head. For Llama 3.1 with 8 billion weights, this makes $2 \cdot 32 \cdot 8 \cdot 128$ numbers with 2 bytes each, which is 128 KB. A conversation with 100,000 tokens needs 13 GB, nearly as much as the model itself.

Q. Why don't chat programs use beam search? | generating-text
Beam search follows several beginnings at once and looks for the most likely text as a whole. This is right for translation, where the meaning is fixed. In a conversation, the most likely text is a dull one that often repeats itself. It also costs several times as much, and the user would have to wait, because the first words can still change while the search is going on.

Q. The model repeats the same sentence again and again. Why, and what can you do? | generating-text
Once a sentence has appeared twice, a third time looks very likely to the model, because it has learned that patterns go on. It happens most with a very low temperature and with small models. I would first check that the chat template is right and that the model can produce its token for the end. Then I would raise the temperature a little. Many servers also have a setting that lowers the scores of tokens that were just used, but too much of it makes the text strange.

Q! How do you make sure that the answer is valid JSON? | prompting
Asking nicely works most of the time, but not always. The safe way is constrained decoding. At each step, a small program knows which characters are allowed by the format, and all other tokens get the probability zero. So the form is always right, unless the answer is cut off in the middle because it has reached the limit. But the content can still be wrong. So I check the values in my program, and I give the model a field in which it can say that something is missing.

Q! Why do language models invent things? | llm-safety
They were trained to write a likely continuation, and a likely sentence isn't always a true one. When the model has seen a fact only once or never, it still has to produce some token, and a wrong name in a fitting style is more likely than a gap. In the later training, answers that sound sure often got better marks than "I don't know". So it helps to give the model the documents, to allow it to say that it doesn't know, and to check whatever can be checked.

Q. How does the model know when it should stop? | generating-text, fine-tuning
There is a special token for the end of an answer. In the training it stood after every good answer, so the model has learned when it is likely. When it is drawn, the program stops. Besides this there is a limit for the number of tokens, so that nothing runs for ever. If a model never stops after your fine-tuning, this token was probably missing in your examples or was left out of the loss.
:::

## Prompts and searching in documents

::: ask
Q! What belongs in a good prompt? | prompting
Everything that a clever new colleague would need, who knows nothing about our work. What is the task, and who will read the result? What should the answer look like, and how long should it be? What should happen if something is missing? I add the material, clearly separated from the instructions, and two or three examples if the form is unusual. Then I try it on real cases and change one thing at a time. I keep the prompt in Git together with the tests, because it is a part of the program.

Q. When does it help to put examples into the prompt? | prompting
When it is easier to show the result than to describe it, for example a special format or a fine line between two categories. The model has learned to continue patterns, and with two or three examples I give it one. They should differ from each other and contain a difficult case. If all of them have the same answer, the model will tend to give this answer. The disadvantage is that they are read again for every request, and this costs time and money.

Q. Why does it help to let the model think step by step? | prompting, preferences
For each token, the model can do only a fixed amount of work. If it has to give the result at once, all the steps would have to happen in a single pass. If it writes the steps down, each one becomes part of the input for the next. It is like doing a long multiplication on paper and not in your head. The reasoning must come before the answer, because a reason that is written afterwards only defends what is already there. For simple tasks I leave it out.

Q! Describe a system that answers questions about the documents of a company. | rag
There are two parts. In the first one, I read all the documents, cut them into pieces, calculate a vector for each piece and store everything, together with the title, the date and the people who may see it. The second part runs for every question. I search by words and by meaning, let a reranker choose the best five pieces, and put them into the prompt with the request to name the sources and to say so if the answer isn't there. Then I measure the search and the answers separately with about a hundred real questions.

Q! How large should the pieces of a document be? | rag
Large enough to be understood alone, and small enough to be about one thing. Between 200 and 500 tokens is a good start. It matters more where I cut. A paragraph, a table or a section should stay whole, and I write the title of the document and the section above each piece. One can also search with small pieces and then give the model the whole section around the best one. In the end I would try two or three sizes and see for how many test questions the right piece is found.

Q! Why do you search by words when you can search by meaning? | rag
Because each of them finds things that the other one misses. Vectors understand that "my laptop is broken" and "damaged devices" belong together. But they are bad at things without a meaning, such as an order number, an error code or a rare name. The search for words finds these at once. So I use both and join the two lists by their places, since their scores can't be compared.

Q! What does a reranker do, and why don't you use it for all the documents? | rag
The first search compares vectors that were calculated without knowing the question. A reranker is a network that reads the question and one passage together, so it notices much better whether the passage really answers it. But it has to do this again for every pair. For a million passages this would take minutes or hours. So the fast search finds fifty candidates, and the reranker puts them in the right order.

Q. How do you find the nearest among a hundred million vectors within a few milliseconds? | rag
I don't look at all of them. One way is to sort the vectors into groups in advance and to search only in the nearest groups. The other one is HNSW, where each vector has links to some neighbours, and you walk through this net and always go to the one that is closer to the goal. Both sometimes miss the very best result, and with a setting you choose between speed and accuracy. If I have only 50,000 vectors, I simply compare all of them.

Q! How do you know whether your search in documents is good? | rag, evals
I collect real questions and write down for each of them in which passage the answer stands. Then I count for how many questions this passage is among the first five results. This takes seconds and needs no language model. For the answers I check separately whether everything in them is supported by the passages, and whether the question has really been answered. I also include questions that the documents can't answer, because the system should admit it then.

Q! The right document exists, but the answer is wrong. How do you find the reason? | rag, evals
I follow the question through the system. Was the text of the document read correctly at all? Is the answer cut in two by the border between two pieces? Did the search find the piece, and did the reranker keep it? Was it in the prompt? If it was there, the problem is in the prompt or in the model, and perhaps two passages contradict each other because one of them is old. For this I need a record of every step for each request.

Q! Models can read a million tokens now. Do we still need a search? | rag, modern-llms
Often we do. The documents of a company are much larger than a million tokens. Reading so much for every question costs money, and it takes many seconds. The model may overlook things in the middle. And with a search I can control who sees what. But if I have only one contract or one book, I would put the whole text into the prompt. This is simpler, and if many questions are about the same text, the server can keep its cache.

Q. How do you make sure that nobody sees documents that aren't meant for them? | rag, llm-safety
The rights have to be checked in the search, with ordinary code, before anything gets into the prompt. Each piece carries the list of the people or groups who may read it, and the search leaves out all the others. It isn't enough to tell the model to keep something secret, because somebody will talk it into telling. I would also make sure that a change of the rights reaches the index quickly, and that the cache doesn't show one person the answers for another one.

Q. The documents change every day. What does this mean for the system? | rag, data-pipelines
I need a job that notices what is new, changed or deleted, and that updates only these pieces. People often forget the deleting, and then the system goes on quoting a rule that no longer exists. For each piece I store where it comes from and when it was changed, so the answer can show the date. If I change the model that makes the vectors, all the vectors have to be calculated again, because those of two models can't be compared.

Q. The second question of a user is "And for students?" Why does the search find nothing? | rag, prompting
Because the sentence means nothing without the first question. The search only sees these three words. So a small model first writes a complete question out of the conversation, such as "How long may students borrow a laptop?", and the search uses this one. The same step can also split a question that asks for two things. It costs a little time, and I would check with test conversations that it doesn't change the meaning.

Q. A question needs facts from three documents. Why does a simple search fail, and what can you do? | rag, agents
"Which of our suppliers had more complaints this year than last year?" There is no passage that says this. The search finds some pieces that sound similar, and the model has to guess the rest. It helps to let the model split the question into small ones, search for each of them, and look at the first results before it decides what to search next. If such questions are common, it is better to pull the facts out of the documents in advance and store them in a table, or as a graph of names and connections.

Q. The numbers are in a database. How can people ask for them in plain words? | sql, prompting, llm-safety
The model writes a query in SQL, and a program runs it. The prompt describes the tables and columns and what they mean, and it shows a few examples. The database account may only read, only the tables that this person may see, and there is a limit for the time and the rows. If the query gives an error, the model gets the message and tries again. I also show the user in one sentence what was counted, because a wrong query gives a number too, and it looks just as convincing.

Q. Half of the documents are scanned pages with tables. What do you do? | rag, evals
I look at what really comes out when the pages are read, because this is where most of the quality gets lost. Scanned pages need text recognition or a model that can read pictures. A table should stay together, and each row needs the headings of its columns, or "4 | 250 | yes" means nothing. I would check fifty pages by hand before I think about anything else. If the text is wrong here, no search can repair it later.

Q. The ready-made vectors aren't good enough for your field. How do you improve them? | embeddings-and-position, rag
First I add the search by words and a reranker, because this needs no training. If it isn't enough, I train the model for the vectors further, with pairs of a question and the passage that answers it. If there are too few of them, a language model can write questions for my passages. The most valuable examples are passages that look right and are wrong, because they teach the fine differences. Afterwards, all the documents have to be processed again.

Q. How do you choose the model that makes the vectors? | embeddings-and-position, rag
I take three or four candidates, among them a small one, and measure with my own questions how often the right passage is found. Public rankings help me to choose the candidates, but they were made with other texts. Then I look at the language of my documents, at how long a passage may be, and at the length of the vectors, because this decides how much memory the index needs. The choice is hard to change later, since all the documents would have to be processed again.
:::

## Agents and tools

::: ask
Q! What is an agent? | agents
It is a language model in a loop. It gets a goal and a few tools. In each round it decides what to do next, a program carries this out, and the result is added to the text that the model reads in the next round. This goes on until the goal is reached or a limit stops it. The difference from an ordinary program is that the model chooses the steps, and nobody has written them down in advance.

Q! What is ReAct? | agents
It is the simplest pattern for an agent, and the name is put together from "reason" and "act". In each round, the model writes a short thought about what it needs, calls a tool, and reads the result before it thinks again. The thoughts help it to choose the next step, and we can see later why it did something. The other common pattern is to write a complete plan first and then to work through it. This is cheaper and easier to check, but the plan has to be changed when something unexpected happens.

Q! When would you not use an agent? | agents
When I know the steps in advance. If every incoming letter has to be read, sorted and answered with one of five templates, I write a program that calls the model three times. It is cheaper and faster, and I can test each step. An agent is worth it when the way depends on what is found, as in the search for a mistake in a program, and when there is a way to check the result.

Q! What really happens when a model "calls a tool"? | prompting, agents
The model only writes text. My program gives it a list of the tools, each with a name, a description and the inputs that it needs. If the model wants to use one, it writes its name and the values in a fixed format and stops. My program reads this, checks the values, runs the function, and sends the result back as a new message. Then the model goes on writing. So my program always has the last word about what is really done.

Q! What is MCP, and which problem does it solve? | agents
It is an open standard for connecting assistants with tools and data. Without it, every assistant needs its own connection to every calendar and every database, so ten assistants and a hundred tools need a thousand connections. With a common plug, each side is written only once. A server says which tools and documents it offers, and any program that knows the standard can use them. One should only connect servers that one trusts, because their descriptions go straight into the prompt.

Q. Each step of your agent works in 95% of the cases. Why is this not enough? | agents
Because the mistakes add up. If a task has 20 steps and all of them must work, the chance is $0.95^{20}$, which is only 36%. I can use fewer and larger steps, or better tools. Above all, the agent should be able to notice a mistake, for example with a test after each change, and then try again. An agent that checks its work can reach a high rate even if the single steps are not perfect.

Q. After fifty steps, the history of the agent is too long. What do you do? | agents
First I make the results of the tools shorter, for example only the first lines of a file and a note that there is more. Older parts can be replaced by a summary. The agent can also keep a file with notes about what it has found out and what is still open, and read it again when it needs it. Parts of the task that are independent can go to another agent with a fresh history, which only returns a short report.

Q. When do several agents make sense? | agents
When the parts of the task don't depend on each other, such as reading twenty documents or searching in different places. Then they work at the same time, and none of them has to carry the whole history. If the parts depend on each other, as in writing one program, they contradict each other, and a single agent does better. Several agents also use many more tokens. So I would begin with one.

Q. How do you test an agent? | agents, evals
I judge the result and not the path, because there are many good ways to a goal. For each test there is a prepared environment, for example a small project with a mistake in it, and at the end a program checks whether the mistake is gone and nothing else is broken. I run each test several times, since the agent doesn't always do the same. I also count the steps, the time and the cost, and I read the records of the runs that failed.

Q! Which limits would you give an agent that can write emails and change files? | agents, llm-safety
It gets only the tools and rights that it needs for this task, and it works in a closed room, such as a container without access to anything else. There is a highest number of steps and a highest cost. Before something happens that can't be undone, such as sending an email or deleting a file, a person sees exactly what will be done and has to agree. Everything is written into a log. All of this is ordinary code around the model, because a rule in the prompt is only a request.
:::

## Testing and safety

::: ask
Q! How would you test an application that uses a language model? | evals
I begin with 50 to 100 real cases and read the answers myself, so that I know which kinds of mistakes there are. Whatever a program can check, I let a program check, such as the format, a number, or whether the code runs. For the rest I write clear questions that can be answered with yes or no, and a strong model answers them, after I have compared it with people. This collection runs after every change of the prompt or the model. Each new mistake that a user finds is added to it.

Q! What do you have to watch out for when a language model judges the answers? | evals
It has habits. It prefers longer answers, the first of two answers, and sometimes texts that sound like its own. So I ask for clear criteria one by one, swap the order of the two answers, and let it write the reason before the verdict. Most of all, I compare it with people on a hundred cases. If 90% of the answers are good, a judge that always says "good" is right in 90% of the cases, so I look at a measure such as Cohen's kappa.

Q. What are BLEU and ROUGE, and why are they rarely enough? | evals
They count how many words and groups of words an answer has in common with an answer written by a person. BLEU comes from translation and ROUGE from summaries. They are quick, cost nothing and always give the same result. But a good answer in other words gets a bad mark, and a wrong one that only lacks the word "not" gets an excellent one. I would use them at most to notice that something has changed, and judge the meaning in another way.

Q. The new prompt gets 84 of 100 cases right, and the old one got 80. Do you take the new one? | evals, hypothesis-tests
I can't be sure yet that it is better. With 100 cases, each of the two numbers can be off by about eight points. But both prompts have answered the same questions, so I look only at those where one was right and the other one wrong. If the new one won 4 of them and lost none, this looks good, although I would still like to have more cases. If it won 14 and lost 10, it says almost nothing. I would also read the cases that it lost, because they may be the important ones.

Q. A new model is in first place in a public test. Does this convince you? | evals, pretraining-data
It tells me that the model is worth a try. The questions of public tests are on the internet, so they may have been in the training data, and then the result is too good. The makers also choose which numbers they show. And the test may have little to do with my letters and my customers. I would run it through my own collection of cases and compare the quality, the speed and the price.

Q! What is prompt injection, and how do you protect yourself against it? | llm-safety
Somebody hides an instruction in a text that the model reads, for example in an email or on a web page, and the model follows it. For the model, all of this is one long row of tokens, and it can't reliably tell orders from data. Filters and good instructions make it rarer, but they never stop everything. So I build the system in such a way that little can happen. An assistant that sees private data and also reads texts from strangers must not be able to send anything out without a person who agrees.

Q. What is the difference between a jailbreak and a prompt injection? | llm-safety
In a jailbreak, the user is the attacker, who wants the model to say something that it shouldn't and tells it a clever story to get there. In an indirect prompt injection, the user is the victim. A stranger has hidden an instruction in something that the user's assistant will read. Against the first one, the training of the model and filters for questions and answers help. Against the second one, you mainly need strict rights for the tools.

Q. What are guardrails, and what is wrong with them? | llm-safety, metrics
They are checks around the model. One of them looks at the question before the model sees it, and another one looks at the answer before the user sees it. Some are ordinary code, for example against card numbers in a text, and others are small classifiers. Like every classifier they make two kinds of mistakes. So I measure how many bad things get through and also how many harmless ones are stopped. They cost time as well, and so the quick ones come first.

Q. How would you attack your own system before others do it? | llm-safety, evals
I ask people who haven't built it to try for an afternoon, and I give them goals. Make it show somebody else's data. Make it send something. Make it say something that would be bad for us in a newspaper. Make it cost a lot of money. They will hide instructions in documents, use other languages, and cut a request into harmless parts. A program can try thousands of variations as well. Each attack that works becomes a test that runs after every change. This is called red teaming.

Q! How do you reduce the number of invented answers? | llm-safety, rag
I give the model the documents that it needs and ask it to name the passage for each statement. Then a program or a second model can check whether the passage really says this. The model must be allowed to say that it doesn't know, and I test with questions that have no answer. For calculations and exact data it uses a tool. If a mistake would be serious, as with medicine or money, a person has to look at the answer before anything happens.

Q. How would you find out whether a model treats people differently? | evals, llm-safety
I take real requests and change only one thing, for example the name, the gender or the country, and compare the answers. If a letter of application gets a worse mark with another name, there is a problem. I need many such pairs, because single answers vary anyway. For decisions about people, I also compare the mistakes in the different groups. If I find something, better instructions may help, but for some decisions the right answer is not to use such a model at all.

Q. What do you do with the personal data in the requests? | llm-safety, monitoring
I store as little as possible. Names, addresses and numbers can be found and replaced before a text goes into the logs or to another company. I clear up which country the data is processed in, how long it is kept, and whether the other company may train with it. Requests of users only go into a training set if they have agreed, since a model can learn such things by heart. And there must be a way to delete everything that belongs to one person.

Q. Users say that the answers have got worse, but nobody has changed the program. What could it be? | monitoring, evals
Perhaps the company behind the model has replaced it by a new version. So I use a name with a fixed date, if there is one, and run my test cases every day. Or the users ask other questions than before, for example because a new group has joined. Or the documents have changed, and the search now finds old ones. I would compare the records from a good week with those from a bad one, and see at which step they begin to differ.
:::

::: quiz
Q. The server has a card with 24 GB. Which model fits on it, with some room for the KV cache?
+ 8 billion weights with 16 bits | Yes. This makes 16 GB, and 8 GB are left.
- 13 billion weights with 16 bits | This makes 26 GB, which is already too much.
- 70 billion weights with 4 bits | This makes 35 GB.
Q. A company wants its assistant to know the prices of this week. What do you recommend?
+ Look up the prices for each question and put them into the prompt | Yes. They change all the time, and they have to be exact.
- Fine-tune the model with the price list every Monday | It would mix some of them up, and you couldn't correct a single price.
- Use a larger model | It can't know the prices of this week either.
Q. The answers of your system are bad. What do you look at first?
+ Whether the right passage was in the prompt | Yes. If it wasn't there, no model could have given the right answer.
- Whether another model gives better answers | It would get the same wrong passages.
- Whether the temperature is too high | It has an influence, but it can't add a missing passage.
Q. An assistant reads your emails and can also send some. What is the best protection against hidden instructions?
+ A person has to agree before anything is sent | Yes. Then the attack can't get anything out, even if the model has been fooled.
- A sentence in the prompt that forbids it to follow orders from emails | It helps a little, but attackers can try as often as they like.
- A model with more weights | Large models can be fooled as well.
Q. You are asked how long a training would take, and you don't know the exact speed of the card. What do you do?
+ Say what you assume, and work it out with round numbers | Yes. They want to see the way, and you can correct the number later.
- Say that you would have to look it up | Then they learn nothing about how you think.
- Name a number that sounds right | The next question will be how you got it.
:::
