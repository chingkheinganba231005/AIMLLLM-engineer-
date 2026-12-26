---
needs: generating-text, fine-tuning
---
You can change what a model does in two ways. You can change its weights, which takes days, or you can change the text that you send to it, which takes a minute. The text is called the ==prompt==. For most real projects a good prompt is all you need, and even if you need more, it is always the first step.

Some people sell secret formulas for prompts. There are none. A model is a reader that knows a lot about the world and nothing about you. If you write to it as clearly as you would write to a new colleague on the first day, you will do well. In this chapter we look at how to write such texts, and then at how a program can work with the answers.

## A conversation is a list

When your program talks to a model, it sends a list of messages. Each message has a role. The ==system prompt== comes first. It says how the model should behave in the whole conversation, and the user normally doesn't see it. Then the messages of the user and the assistant follow in turn.

```py
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")

answer = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[
        {"role": "system", "content": "You answer in one sentence."},
        {"role": "user", "content": "What is the capital of Manipur?"},
    ],
    temperature=0,
)
print(answer.choices[0].message.content)
```

This form was introduced by OpenAI, and many other services and programs understand it as well. The address in this example belongs to a model that runs on your own machine. You will learn how to start such a server in [[batching-and-paging]].

The model doesn't remember anything between two calls. If the conversation goes on, your program has to send the whole list again, with the new message at the end. So a long conversation gets more expensive with every message.

## What a good prompt contains

::: fig parts
A prompt that gets better step by step. Press Next to add one part at a time.
:::

Say what the text is for and who will read it. Say how long it should be and in which form. If there is a special case, say what to do then. And always leave a way out. If you ask for the date of the contract, and the contract has no date, a model that has been told nothing will often invent one. Add a sentence such as "If the date isn't in the text, answer: not found."

Tell it what to do, and not only what to avoid. "Don't be so complicated" is hard to follow. "Write for a twelve-year-old and use sentences with fewer than fifteen words" is easy to follow. It also helps to give the reason for a rule. If the model knows that the text will be read aloud by a machine, it will understand by itself that it should avoid tables and abbreviations.

If the prompt contains a long document, put clear marks around it, for example `<document>` at the beginning and `</document>` at the end. Then the model can tell your instructions apart from the text that it should work on. Put the question after the document and not before it.

## Showing is better than telling

Some things are hard to describe and easy to show. If you want a certain style or format, put two or three examples into the prompt, each with an input and the output that you would like to have. This is called ==few-shot prompting==. The model has learned to continue patterns, and here you give it a pattern.

Choose examples that differ from each other, and include a difficult case. If all your examples are friendly reviews, the model will find every review friendly.

## Time to think

If a question needs several steps, let the model write down the steps before it gives the answer. Each token that it writes becomes part of the input for the next one, so a written step is a kind of memory. A model that has to give the result in the first word must do the whole calculation in one pass through its layers. This method is known as ==chain of thought==.

Reasoning models, which you met in [[preferences]], do this without being told. For them, you should describe the goal and the conditions, and not the single steps, because they usually find a better way than the one that you would tell them.

## Answers for a program

If a person reads the answer, any form is fine. If a program reads it, one friendly sentence such as "Here is the result you asked for" breaks everything. So we ask for ==JSON==, a text format that every programming language can read, and we describe exactly which fields we want. This description is called a schema.

```py
schema = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "amount": {"type": "number"},
        "paid": {"type": "boolean"},
    },
    "required": ["name", "amount", "paid"],
    "additionalProperties": False,
}
answer = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "Read this invoice: " + text}],
    response_format={"type": "json_schema", "json_schema": {
        "name": "invoice", "schema": schema, "strict": True}},
)
```

How can a service promise that the answer will always have this form? It uses what you learned in [[generating-text]]. The model gives a score to every token, and the program chooses. Before it chooses, it checks which tokens are allowed at this place, and sets the scores of all the others to minus infinity. After an opening bracket, for example, only a quotation mark is possible. This is called ==constrained decoding==.

We can build a small version. Our "model" gives completely random scores, so without help it writes rubbish. But we allow only signs that fit the form of a date.

```py run
import numpy as np
rng = np.random.default_rng(4)
signs = list("0123456789-abcxyz ")

def allowed(text):
    """Which signs may come next in a date like 2026-04-17?"""
    n = len(text)
    if n in (4, 7):
        return "-"
    if n == 5:                                   # first digit of the month
        return "01"
    if n == 6:
        return "012" if text[5] == "1" else "123456789"
    if n == 8:                                   # first digit of the day
        return "012"
    if n == 9:
        return "123456789" if text[8] == "0" else "0123456789"
    return "0123456789"

def write(use_rules):
    text = ""
    while len(text) < 10:
        scores = rng.normal(size=len(signs))     # the model
        if use_rules:
            ok = np.array([s in allowed(text) for s in signs])
            scores[~ok] = -np.inf
        text += signs[scores.argmax()]
    return text

print("without rules:", [write(False) for _ in range(3)])
print("with rules:   ", [write(True) for _ in range(3)])
```

The rules guarantee the form, but not the content. The date is always a possible date, and it can still be the wrong one. So check the answer in your program before you use it. Is the amount larger than zero? Does this customer exist? The library `pydantic` is made for such checks.

```py run
from pydantic import BaseModel, Field, ValidationError

class Invoice(BaseModel):
    name: str = Field(min_length=1)
    amount: float = Field(gt=0)
    paid: bool

for reply in ['{"name": "Leima", "amount": 450, "paid": true}',
              '{"name": "Tomba", "amount": -20, "paid": false}']:
    try:
        print(Invoice.model_validate_json(reply))
    except ValidationError as error:
        print("rejected:", error.errors()[0]["loc"], error.errors()[0]["msg"])
```

If the answer is rejected, you can send it back to the model together with the error message and ask for a corrected one. This often works at the first attempt.

## Letting the model use tools

A language model can't know today's weather, and it is bad at long calculations. But your program can look up the weather and calculate. So we tell the model which functions exist, what they do, and which inputs they need. When the model needs one, it doesn't answer the user but writes a request. Your program runs the function and sends the result back. This is known as a ==tool call== or function calling.

::: fig tool
The way of a question that needs a tool. The model never runs anything itself. It only asks.
:::

```py
import json

tools = [{"type": "function", "function": {
    "name": "weather",
    "description": "The weather in a city right now.",
    "parameters": {"type": "object",
                   "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}]

messages = [{"role": "user", "content": "Do I need a jacket in Imphal?"}]
while True:
    reply = client.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct", messages=messages, tools=tools,
    ).choices[0].message
    messages.append(reply)
    if not reply.tool_calls:
        break                                    # the final answer
    for call in reply.tool_calls:
        args = json.loads(call.function.arguments)
        messages.append({"role": "tool", "tool_call_id": call.id,
                         "content": weather(**args)})
print(reply.content)
```

This loop is short, and it is the heart of every agent, as you will see in [[agents]]. The model chooses a tool by reading its description, so write the descriptions as carefully as the prompt. And since the model chooses the inputs, your function must check them. Never give it a function that can do harm without asking a person first.

## Treating prompts like code

A prompt is a part of your program. Keep it in Git, write down why you have changed it, and test it. A change that repairs one case often breaks three others, and you won't notice this by trying two examples. How to test prompts properly is the subject of [[evals]].

One more thing for the budget. The service has to read the whole prompt for every request. If many requests begin with the same text, it can keep the KV cache of this part and use it again, and many services give you a discount for this. So put the parts that never change at the beginning, and the question of the user at the end.

::: try
Here is a prompt that a friend has written: "Summarise this customer email. Keep it short and professional, not too long, don't miss anything important!!" Find three problems, and write a better version.
---
"Short", "not too long" and "don't miss anything" pull in different directions, and nobody knows what "important" means. The prompt doesn't say who will read the summary. And it doesn't say what should happen if the email isn't a complaint or a question at all.

A better version could be: "You help the support team of an online shop. Read the email between the marks and write at most three sentences. Say what the customer wants, which order it is about, and by when an answer is needed. If one of these things isn't in the email, write that it is missing. The summary is read by a colleague who hasn't seen the email."
:::

::: quiz
Q. A model invents an answer when the document doesn't contain one. What helps most?
+ Tell it what to say if the answer isn't there | Yes. Without a way out, it will try to please you.
- Write the question in capital letters | This changes the tone and not the task.
- Raise the temperature | This would make inventions more likely.
Q. How does constrained decoding work?
+ Tokens that don't fit the form get a score of minus infinity before the choice | Yes. So the output always has the right form.
- The model is trained again for each form | It happens while the model writes, without any training.
- The answer is repaired afterwards | It never contains a mistake in the form, so nothing has to be repaired.
Q. Who runs the function in a tool call?
+ Your program | Yes. The model only writes down which function it wants and with which inputs.
- The model itself, inside its layers | A model can only produce tokens.
- The user | The user doesn't have to do anything, except perhaps give permission.
Q. Why should the fixed part of a prompt stand at the beginning?
+ The service can keep its KV cache and use it again for the next request | Yes. This is faster and often cheaper.
- The model reads only the first part carefully | It reads everything, even if it doesn't use all parts equally well.
- Otherwise the roles get mixed up | The roles are marked by special tokens.
:::
