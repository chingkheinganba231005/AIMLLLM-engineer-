---
needs: sql, web-services
---
A server that answers questions soon needs a place to store things. Who are the users? What have they asked? Which files are still waiting to be processed? You could write all this into files, but as soon as two copies of your program write at the same time, the files are destroyed. In this chapter we look at three kinds of tools that solve this, namely databases, caches and queues. You will find all three in nearly every real system.

## Postgres, the reliable one

In [[sql]] you learned how to ask a database. The most popular open database for servers is ==PostgreSQL==, or Postgres for short. It has been developed since the 1980s, it is free, and it hardly ever loses anything. If you don't know which database to take, take this one.

The most valuable thing it gives you is the ==transaction==. Suppose that a user buys something. You have to take 100 rupees from one account and add them to another. If the computer crashes between the two steps, the money has disappeared. In a transaction, several changes are tied together. Either all of them happen, or none of them does.

```py run
import sqlite3
db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE account (name TEXT, money INT CHECK (money >= 0))")
db.executemany("INSERT INTO account VALUES (?, ?)",
               [("Leima", 150), ("Tomba", 20)])
db.commit()

def pay(sender, receiver, amount):
    try:
        with db:                                  # one transaction
            db.execute("UPDATE account SET money = money + ? WHERE name = ?",
                       (amount, receiver))
            db.execute("UPDATE account SET money = money - ? WHERE name = ?",
                       (amount, sender))
        return "done"
    except sqlite3.IntegrityError:
        return "refused, and nothing was changed"

print(pay("Leima", "Tomba", 100), db.execute("SELECT * FROM account").fetchall())
print(pay("Leima", "Tomba", 100), db.execute("SELECT * FROM account").fetchall())
```

We use the small database SQLite here, because it runs inside your browser. With Postgres it works in the same way. In the second call, Tomba has already received his money when the database notices that Leima doesn't have enough. The whole transaction is taken back, and both accounts are as before.

Opening a connection to a database takes a few milliseconds, and a database can hold only a few hundred connections. So a server opens perhaps ten of them at the start, lends them to the requests, and takes them back afterwards. This is called a connection pool.

## Redis, the fast one

Some things are read again and again and hardly ever change. If a thousand people per second want to see the same list, it is silly to ask the database a thousand times. So we put a ==cache== in front of it. A cache is a small and fast store for things that will probably be needed again soon. You have met the idea in [[inside-the-machine]], where the processor does the same with its memory.

The usual tool is ==Redis==. It keeps everything in the main memory, and it answers in less than a millisecond. You can think of it as a Python dictionary that many programs can use together. Each entry gets a time after which it disappears by itself.

```py
def get_profile(user_id):
    key = f"profile:{user_id}"
    saved = redis.get(key)
    if saved:
        return json.loads(saved)                  # found in the cache
    profile = load_from_postgres(user_id)         # slow
    redis.set(key, json.dumps(profile), ex=300)   # keep it for 5 minutes
    return profile
```

How much does it help? This depends on how often the thing you need is already there, and this share is called the ==hit rate==. In many systems, a few things are asked for very often and most things rarely. Then even a small cache does a lot.

```py run
import numpy as np
from collections import OrderedDict
rng = np.random.default_rng(0)

items = 10_000
popular = 1 / np.arange(1, items + 1)             # a few are very popular
asked = rng.choice(items, 100_000, p=popular / popular.sum())

for size in (10, 100, 1000, 5000):
    cache, hits = OrderedDict(), 0
    for x in asked.tolist():
        if x in cache:
            hits += 1
            cache.move_to_end(x)
        else:
            cache[x] = True
            if len(cache) > size:
                cache.popitem(last=False)         # throw out the oldest
    print(f"room for {size:4} of {items} things: hit rate {hits / 1e5:.0%}")
```

A cache that holds only one percent of the things answers a large part of the questions.

There is an old joke that there are only two hard things in computer science, and that one of them is to know when a cache is out of date. If somebody changes the profile in the database, the cache still has the old one. With a short lifetime, the error disappears by itself after a few minutes. If this is too long, your program must delete the entry when it makes the change.

Redis is also used for counting, for example how many requests a client has sent in the last minute, and for storing the state of a conversation.

## Work that takes longer

Suppose that a user uploads a video with a length of one hour, and your model should write down everything that is said. This takes ten minutes. You can't keep the web request open for such a long time. So the server only writes a note, "please process video 812", puts it into a ==queue==, and answers at once: "We have started, and we will tell you when it is ready." In another place there are some programs, called ==workers==. Each of them takes a note from the queue, does the work, and takes the next one.

This has many advantages. The website stays fast. If a hundred videos arrive at once, they simply wait in line. If a worker crashes, its note goes back into the queue and another worker takes it. And if there is too much to do, you start more workers.

::: fig line
Jobs arrive at random times and wait for a free worker. Move the sliders, and see what happens when the workers are nearly always busy.
:::

Look at what happens when the workers are busy for more than 90% of the time. The line doesn't grow a little. It explodes. Because the jobs come irregularly, there are always moments when several arrive together, and without any spare time the workers never catch up. So plan with workers that are busy for 60% to 70% of the time. It looks like waste, but it is what keeps the waiting time short.

A job can be processed twice. If a worker crashes just after the work is done, but before it has said so, another worker will do it again. Most queues promise only that each job is done at least once. So your jobs have to be idempotent, as you learned in [[web-services]].

For small systems, a queue in Redis or even a table in Postgres is enough. Cloud providers have ready-made ones, such as SQS from Amazon.

## Kafka, the long diary

In a normal queue, a note disappears when it has been processed. ==Kafka== works differently. It is like a diary, in which new lines are only ever added at the end and nothing is crossed out. Every reader has a bookmark and reads at its own speed.

::: fig log
A log with events from a shop. Two readers use it for different purposes, and each has its own bookmark.
:::

This is useful when several systems need the same events. A shop writes down every click and every order. One program calculates the sales of the day, another one looks for fraud, and a third one collects data to train the next model. If you invent a fourth one next month, it can start at the beginning and read everything that has happened since.

For very large amounts, a diary is split into several parts, called partitions, and each part is read by one worker of a group. Inside a part the order is always kept, but not between the parts. So all events of one customer should go into the same part.

Kafka is made for very large systems and needs a lot of care. Many teams start with it because it is famous, and then they have more work with Kafka than with their product. If you have fewer than a few hundred events per second, take something simpler.

## Which one for what?

| You want to store | Take |
|---|---|
| users, orders, anything that must not get lost | Postgres |
| things that are read very often, counters, short-lived notes | Redis |
| jobs that take longer than a second | a queue with workers |
| events that several systems want to read | Kafka |
| large files such as photos, models or training data | file storage in the cloud, see [[cloud]] |
| vectors for a search by meaning | Postgres with `pgvector`, see [[rag]] |

::: try
In the first program, swap the two updates, so that the money is taken from the sender first. Does the result change? Then remove the line `with db:` and think about what would happen after a failed payment.
---
With the transaction, the order doesn't matter. Either way, both changes happen or none.

Without it, the first version would leave the database in a strange state. Tomba has already got the 100 rupees, then the second update fails, and the change to Tomba's account would be saved with the next `commit`. Money would have appeared out of nothing. With the swapped order, the first update fails and nothing happens, so you would be lucky. It is better not to depend on luck.
:::

::: quiz
Q. What does a transaction guarantee?
+ Either all of its changes happen or none of them | Yes. Even if the computer crashes in the middle.
- That the changes are made very quickly | It has nothing to do with the speed.
- That nobody else can use the database | Others can go on working. They only don't see half-finished changes.
Q. A cache answers 80% of the questions. How many go to the database?
+ One fifth | Yes. So the database has five times less to do.
- Four fifths | These are the ones that the cache answers.
- None | The other 20% aren't in the cache and have to be fetched.
Q. Your workers are busy for 98% of the time. What will you see?
+ A long line, and very long waiting times | Yes. There is no spare time to catch up when several jobs arrive together.
- A very efficient system in which nobody has to wait | It is efficient for the workers and terrible for everybody who waits.
- Nothing special | Below 70% nothing special happens. Near 100% the line explodes.
Q. What is different in Kafka compared with an ordinary queue?
+ The events stay there after they have been read, and each reader has its own position | Yes. Even a new reader can start from the beginning.
- It can store only text | It can store any bytes.
- It is easier to run | It is quite the opposite.
:::
