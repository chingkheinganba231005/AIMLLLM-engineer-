---
needs: networks, async-and-profiling, data-pipelines
---
You have trained a model, and it works well in your notebook. But nobody else can use it there. The app on a phone, the website of a shop and the program of a colleague in another country all need a way to ask your model a question. The usual way is to put the model behind a web address. In this chapter you will learn how this works and what you have to think about, so that it still works when a thousand people ask at the same time.

## Asking and answering

The web works with a very simple game, which is called ==HTTP==. One computer, the client, sends a request. Another one, the server, sends back a response. After that, the matter is finished. The server doesn't remember anything about the client, unless you store it somewhere yourself.

A request has a method, an address, some extra lines that are called headers, and sometimes a body with data. The two most common methods are GET, which only wants to read something, and POST, which sends data. The response has a number that says how it went, and a body.

::: fig http
A request to a model, and five things that can happen. Choose one and look at the first line of the answer.
:::

The number is called the ==status code==, and you only need to know the pattern. Numbers that begin with 2 mean that everything is fine. Numbers that begin with 4 mean that the client has made a mistake. Numbers that begin with 5 mean that the server has a problem. This difference matters. After a 503 the client may try again later, but after a 422 it makes no sense to send the same thing once more.

A collection of such addresses, with a description of what goes in and what comes out, is called an ==API==.

## A model as a service

In Python, the library FastAPI is a popular choice. You write a normal function and say at which address it can be reached. The form of the input is described with a class from `pydantic`, which you know from [[prompting]]. FastAPI checks every request, and if something is missing or has the wrong type, it answers with a 422 by itself.

```py torch
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# load the model once, when the program starts
X, y = load_breast_cancer(return_X_y=True)
model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)

app = FastAPI()

class Question(BaseModel):
    values: list[float] = Field(min_length=30, max_length=30)

class Answer(BaseModel):
    benign: bool
    probability: float

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/v1/predict")
def predict(question: Question) -> Answer:
    x = np.array([question.values])
    if not np.isfinite(x).all():
        raise HTTPException(400, "the values must be finite")
    p = model.predict_proba(x)[0, 1]
    return Answer(benign=p > 0.5, probability=round(float(p), 4))
```

Before we start a real server, we can test the program with a client that calls it directly. This is also what you would do in your automatic tests.

```py torch
from fastapi.testclient import TestClient
client = TestClient(app)

r = client.get("/health")
print(r.status_code, r.json())
r = client.post("/v1/predict", json={"values": X[0].tolist()})
print(r.status_code, r.json())
r = client.post("/v1/predict", json={"values": [1.0, 2.0]})
print(r.status_code, r.json()["detail"][0]["msg"])
```

To start it as a real server, save the first part as `main.py` and run it with `uvicorn`. From another window you can send a request with the program `curl`.

```sh
uvicorn main:app --host 0.0.0.0 --port 8000
curl http://localhost:8000/health
```

If you open `http://localhost:8000/docs` in a browser, you find a page that describes your API and lets you try it. FastAPI has made it from your code.

There is one mistake that nearly everybody makes at first. They load the model inside the function `predict`. Then it is loaded from the disk for every single request, and each answer takes seconds. Load it once, when the program starts.

## Many people at once

What happens when twenty requests arrive at the same time? You know from [[async-and-profiling]] that waiting and calculating are different things. While a server waits for a database, it can easily serve others. While it calculates a prediction, the processor is busy.

If you write `def predict` as above, FastAPI runs the function in a separate thread, and the others don't have to wait for it. If you write `async def predict`, the function runs in the main loop, and a long calculation in it blocks everything, even the answer of `/health`. So use `async def` only for functions that mostly wait.

For the calculation itself, you have a few ways to serve more people. You can start several copies of the program. You can put a small number of requests together and send them through the model as one batch, because a graphics card needs hardly more time for sixteen inputs than for one. This is called ==dynamic batching==. The server waits a few milliseconds, collects what has arrived, and calculates it in one go.

::: fig batch
Requests arrive at random moments. Compare one at a time with small batches. The model needs 50 milliseconds for a run, no matter how many requests are in it.
:::

## Long answers

A language model needs several seconds for a long answer. If the user sees nothing during this time, it feels very slow. So the server sends each token as soon as it is there, and this is called ==streaming==. The response stays open, and the pieces arrive one after another.

```py
import json
from fastapi.responses import StreamingResponse

@app.post("/v1/chat")
def chat(question: Question):
    def pieces():
        for token in write_tokens(question.text):
            yield f"data: {json.dumps({'token': token})}\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(pieces(), media_type="text/event-stream")
```

The word `yield` makes a generator, which you know from [[more-python]]. This simple form, in which every piece is a line that begins with `data:`, is called server-sent events, and most language model services use it.

## When something fails

In a network, everything fails from time to time. The client should be prepared for it. It sets a time limit, so that it doesn't wait for ever. If the server says 429, which means "too many requests", or a number that begins with 5, the client waits a little and tries again. Each time it waits twice as long, and it adds a little randomness, so that a thousand clients don't all come back at the same moment.

```py run
import random

def wait_times(tries=5, first=0.5, longest=20.0):
    random.seed(1)
    for i in range(tries):
        pause = min(longest, first * 2 ** i)
        yield pause * random.uniform(0.5, 1.5)

print([round(t, 1) for t in wait_times()])
```

Trying again can do damage. If the request was "send an email", the first try may have worked, and only the answer got lost. Then the email goes out twice. The remedy is to give every request its own number. If the server sees the same number again, it doesn't do the work a second time but returns the old result. A request that can be repeated without any harm is called ==idempotent==.

## Not for everybody

When your service is on the internet, strangers will find it within hours. So three things have to be there from the first day.

Each client gets a secret key and sends it in a header with every request. Without a valid key, the answer is 401. The connection must be encrypted, which means that the address begins with `https`. And there has to be a limit for how many requests each client may send per minute. A broken program in an endless loop can otherwise cost you a lot of money in one night.

Did you notice the `/v1/` in the address? Someday you will want to change the form of the answer, and the old apps must go on working. Then you add `/v2/` and leave the first one alone.

::: try
Add an address `/v1/predict_many` to the service, which takes a list of questions and answers them all with one call of the model. Why is this better than many single requests? Which limit should it have?
---
```py torch
class Questions(BaseModel):
    items: list[Question] = Field(min_length=1, max_length=256)

@app.post("/v1/predict_many")
def predict_many(questions: Questions) -> list[Answer]:
    x = np.array([q.values for q in questions.items])
    return [Answer(benign=p > 0.5, probability=round(float(p), 4))
            for p in model.predict_proba(x)[:, 1]]

r = client.post("/v1/predict_many",
                json={"items": [{"values": v} for v in X[:3].tolist()]})
print(r.status_code, r.json())
```

The way through the network and the start of the model happen only once, so it is much faster for large amounts. The list must have a largest length. Otherwise somebody sends a million items, and the memory of the server is full.
:::

::: quiz
Q. A server answers with 422. Should the client send the same request again?
+ No, because the request itself is wrong | Yes. Numbers that begin with 4 mean a mistake of the client. It has to change something first.
- Yes, after a short pause | This would be right for 503 or 429.
- Yes, at once | It would get the same answer again.
Q. Where do you load the model?
+ Once, when the server starts | Yes. Then it is in memory for all the requests.
- Inside the function that answers a request | Every request would have to wait until the model is loaded.
- In the browser of the user | This is possible for small models, but it isn't what we are building here.
Q. A long calculation runs inside an `async def` function. What happens to the other requests?
+ They all have to wait | Yes. The main loop is blocked until the calculation is finished.
- They are answered at the same time | This works only while the function is waiting for something.
- They get a 404 | They get no answer at all until the loop is free again.
Q. Why does streaming make a chat feel faster?
+ The first words appear at once, although the whole answer takes just as long | Yes. The time to the last word hardly changes.
- The model calculates faster | It calculates exactly as fast as before.
- Fewer tokens have to be sent | All the tokens are sent, only in small pieces.
:::
