---
needs: prompting, rag
---
In [[prompting]] you saw how a model can ask for a tool, get the result, and then answer. If you let this go on for more than one round, you have an ==agent==. You give it a goal, and it decides by itself what to do next, looks at the result, and decides again, until the goal is reached or it gives up.

That is really all. The word sounds like science fiction, but an agent is a language model in a loop. What makes it hard is everything around the loop, such as the choice of the tools, the memory, the limits, and the question of what happens when something goes wrong.

::: fig run
An agent at work. The goal is to find out why a small program gives a wrong result and to repair it.
:::

## The loop

Here is a complete agent. It can read and change files and run a test. To keep the example small enough for this page, a few lines of ordinary code play the part of the model. A real model would read the whole history and write the next step itself, but the loop around it would be the same.

```py run
files = {"price.py": "def total(price, count):\n    return price + count"}

def read(name):
    return files[name]

def replace(name, old, new):
    if old not in files[name]:
        return "error: the text was not found"
    files[name] = files[name].replace(old, new)
    return "changed"

def test():
    space = {}
    exec(files["price.py"], space)
    got = space["total"](5, 3)
    return "passed" if got == 15 else f"failed: total(5, 3) gave {got}, not 15"

tools = {"read": read, "replace": replace, "test": test}

def model(history):                         # stands in for a language model
    last = history[-1][1]
    if len(history) == 1:
        return "test", {}
    if last.startswith("failed"):
        return "read", {"name": "price.py"}
    if "price + count" in last:
        return "replace", {"name": "price.py", "old": "price + count",
                           "new": "price * count"}
    if last == "changed":
        return "test", {}
    return "finish", {}

history = [("goal", "Make the test pass.")]
for step in range(10):                      # never more than ten steps
    tool, inputs = model(history)
    if tool == "finish":
        print("finished")
        break
    result = tools[tool](**inputs)
    print(f"{step + 1}. {tool}({', '.join(inputs.values())})")
    print("   ->", result.replace("\n", " "))
    history.append((tool, result))
```

Look at two details. The loop has an upper limit, so that a confused agent can't run for ever and spend all your money. And when a tool fails, it doesn't stop the program, but returns a message. The agent can read the message and try something else. Good error messages are as useful for a model as they are for you.

## Small mistakes add up

Suppose that each step of an agent is right with a probability of 95%. This sounds good. But if a task needs 20 steps, and each of them has to be right, the chance of success is $0.95^{20}$, which is only 36%.

::: fig chain
The chance that a task succeeds when every single step has to work.
:::

There are two ways out. The first one is to make the steps better and fewer, for example with tools that do more at once. The second one is to give the agent a chance to notice its mistakes. A test that can be run after each change is worth more than a cleverer model. This is one of the reasons why agents are so successful in programming, where tests exist, and less successful in tasks where nobody can check the result.

## When a fixed plan is better

If you know the steps in advance, you don't need an agent. Suppose that every incoming letter has to be read, sorted, and answered with one of five templates. Then write a normal program that calls the model three times. It is cheaper, it is faster, and it does the same thing every time. Use an agent only when the way to the goal depends on what is found on the way.

Many good systems are a mixture. The large plan is fixed, and only inside one of its steps an agent may move freely. Libraries such as LangGraph help to build this. You describe the program as a graph, in which each node is a function that changes a common state, and the edges say what comes next.

```py
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    question: str
    notes: list[str]
    answer: str

def search(state):
    return {"notes": state["notes"] + [look_up(state["question"])]}

def write(state):
    return {"answer": ask_model(state["question"], state["notes"])}

def enough(state):                      # decides which node comes next
    return "write" if len(state["notes"]) >= 3 else "search"

graph = StateGraph(State)
graph.add_node("search", search)
graph.add_node("write", write)
graph.add_edge(START, "search")
graph.add_conditional_edges("search", enough)
graph.add_edge("write", END)
app = graph.compile()
result = app.invoke({"question": "...", "notes": [], "answer": ""})
```

The advantage of the graph is that the state can be saved after each node. If the program crashes, it can go on from there. It can also stop at a certain point and wait until a person has agreed.

## Memory

A model remembers only what stands in its prompt. After 50 steps with long results, the history is very long. Then every step is slow and expensive, and the model loses sight of the goal among all the details.

There are a few simple ways to help. Tools should return short results, for example the first 50 lines of a file and a note that there is more. From time to time, the old part of the history can be replaced by a summary. And the agent can keep a notebook, which is just a file where it writes down what it has found out and what is still to be done. It reads this file again when it needs it.

For things that should be remembered for weeks, such as the wishes of a user, you store short notes in a database and search them at the beginning of each conversation, as in [[rag]]. Decide carefully what is stored. People should be able to see it and to delete it.

A large task can also be divided among several agents. One of them makes the plan and gives small tasks to others. Each of these works with its own fresh history and returns only a short report. This helps when the parts are independent, for example when ten documents have to be read. If the parts depend on each other, the agents get in each other's way, and a single one does better.

## A common plug for tools

Every company used to write its own code to connect its assistant with its calendar, its database or its files. With ten assistants and a hundred tools, somebody would have to write a thousand connections. In November 2024, Anthropic published a common standard for this, the ==Model Context Protocol==, or MCP. It works like the USB plug. A tool that has this plug can be used by every program that has the socket, so a hundred and ten pieces are enough.

The program that offers the tools is called an MCP server. With the Python library it looks like this.

```py
from mcp.server import MCPServer

server = MCPServer("library")
books = {"Meghaduta": 2, "Gitanjali": 0}

@server.tool()
def copies(title: str) -> int:
    """How many copies of a book are in the library right now."""
    return books.get(title, 0)

if __name__ == "__main__":
    server.run()
```

The library reads the name of the function, the types of its inputs and the text in the three quotation marks, and makes the description for the model out of them. So this text is not a comment for yourself. It is the instruction from which the model learns when to use the tool.

Besides tools, a server can also offer documents to read and ready-made prompts. Be careful with servers that come from strangers. They run on your computer, and their descriptions go straight into the prompt of your model.

## Limits

An agent acts, and so its mistakes have consequences. Before you let it loose, set some limits.

- A highest number of steps, and a highest amount of money.
- Only the tools that it needs for this task, and only with the rights that it needs. If it only has to read, give it no right to write.
- A closed room to work in, such as a container without access to anything important. You will learn about containers in [[docker]].
- A person who has to agree before anything that can't be undone, such as sending an email, paying, or deleting.
- A complete record of every step, so that you can find out later what happened.

What can happen when these limits are missing is the subject of [[llm-safety]].

::: try
Our agent in the first program gives up if the text that it wants to replace isn't there. Add a tool that lists the names of all files, and think about its description. What should the model learn from it?
---
```py run
def list_files():
    """List the names of all files in the project. Use this first if you
    don't know which file to read."""
    return ", ".join(files)

tools["list_files"] = list_files
print(list_files())
```

A good description says what the tool does, what it returns, and when to use it. It also helps to say when not to use it. If two tools do almost the same thing, the model will often choose the wrong one, so it is better to have a few clearly different tools than many similar ones.
:::

::: quiz
Q. What is an agent?
+ A language model that chooses its next step in a loop, until the goal is reached | Yes. The model decides, and an ordinary program runs the tools.
- A special kind of neural network | It is an ordinary language model. Only the program around it is different.
- A person who checks the answers of a model | Such a person is useful, but this isn't what the word means.
Q. Each step works with 90%, and a task needs 10 steps that all have to work. How often does it succeed?
+ In about 35% of the cases | Yes, $0.9^{10} = 0.35$.
- In 90% of the cases | This is true only for a single step.
- Never | It is more than you might fear, but less than you would like.
Q. Every invoice has to go through the same four steps. What do you build?
+ A normal program that calls the model where it is needed | Yes. When the way is known, a fixed plan is cheaper and more reliable.
- An agent with four tools | It would have to find out the way again for every invoice.
- Four agents that talk to each other | This is the most expensive way to do something simple.
Q. What does the MCP standard bring?
+ A tool that is written once can be used by many different programs | Yes. It works like a common plug.
- It makes models more intelligent | The model stays the same. It only gets easier access to tools.
- It makes every tool safe | Tools from strangers are still dangerous.
:::
