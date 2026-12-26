---
needs: git, data-pipelines, learning-from-data
---
After three weeks of work you have a folder with the files `model_final.pt`, `model_final2.pt` and `model_really_final.pt`. One of them reached 94% in the test. You don't remember which one, or with which settings, or whether that was before you repaired the mistake in the data. Now your boss wants to know how you got the 94%, and you can't tell.

This is so common that there is a whole family of tools to prevent it. In this chapter you will learn how to write down your experiments without any effort, how to keep track of data and models, and how to make sure that a result can be repeated.

## What has to be written down

Imagine that a stranger should repeat your experiment in a year. What does this person need?

- The code, which means the number of the commit in Git.
- The data, and exactly which version of it.
- All the settings, such as the learning rate, the size of the model and the seed.
- The versions of the libraries.
- The results, with the curves and not only the last number.
- The finished model.

If you write all this down by hand, you will do it for three days and then stop. So a program has to do it. It is called ==experiment tracking==, and in its simplest form it needs only a few lines.

```py run
import json
import time
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

X, y = load_digits(return_X_y=True)
a, b, c, d = train_test_split(X, y, random_state=0)

def note(file="runs.jsonl", **facts):
    facts["time"] = time.strftime("%Y-%m-%d %H:%M")
    with open(file, "a") as f:
        f.write(json.dumps(facts) + "\n")

for k in (1, 5, 50):
    for rows in (100, 1347):
        model = KNeighborsClassifier(k).fit(a[:rows], c[:rows])
        note(neighbours=k, rows=rows, accuracy=round(model.score(b, d), 3))

runs = [json.loads(line) for line in open("runs.jsonl")]
for r in sorted(runs, key=lambda r: -r["accuracy"]):
    print(r["neighbours"], r["rows"], r["accuracy"])
```

This is a file with one line for each run, and for a small project it is enough. You can already sort the runs, compare them, and see which settings were good.

## With MLflow

When there are more runs or more people, you want a common place and a page with pictures. ==MLflow== is a free program that does this. It stores the settings, the results and the model, and with the command `mlflow ui` you can look at everything in your browser.

```py
import mlflow

mlflow.set_experiment("digits")
for k in (1, 5, 50):
    with mlflow.start_run(run_name=f"{k} neighbours"):
        model = KNeighborsClassifier(n_neighbors=k).fit(a, c)
        mlflow.log_params({"neighbours": k, "rows": len(a)})
        mlflow.log_metric("accuracy", model.score(b, d))
        mlflow.sklearn.log_model(model, name="model",
                                 registered_model_name="digits")
```

For a neural network you call `mlflow.log_metric("loss", loss, step=step)` every few steps, and you get a curve. ==Weights & Biases== is a well-known service on the internet that works in the same way, with `wandb.init(config=...)` at the start and `wandb.log({"loss": loss})` during the training. It has nicer pictures and makes it easy to share them. MLflow runs on your own machine, so your data stays there.

## Looking at many runs

All these notes become really useful when you look at many runs together.

::: fig runs
The results of 48 real runs with random settings on the handwritten digits. Choose what is shown on the horizontal axis, and tap on a point to see the run.
:::

You can see at a glance that the learning rate decides nearly everything, and that the size of the layer matters much less. A table with 48 lines would never have shown you this.

This also explains why it is better to choose the settings at random than to go through a fixed grid. Suppose that you try three learning rates with three sizes. These are nine runs, but only three different learning rates, and that is the setting that matters. With nine random runs you have tried nine different ones. Tools such as Optuna go one step further. They look at the runs so far and choose the next settings where a good result is most likely.

## Versions of the data

Git is made for text files of a normal size, and it breaks down with 50 GB of photos. The usual way is to store the data in a file storage and to keep only a small note in Git, which contains the fingerprint of the data. The fingerprint is a hash, as in [[stacks-queues-hashing]]. If a single byte is different, the hash is different.

==DVC== is a program that does this for you, with commands that look like Git.

```sh
dvc add data/photos          # makes the small file data/photos.dvc
git add data/photos.dvc
git commit -m "Add 2,000 new photos"
dvc push                     # sends the photos to the storage
```

If you go back to an old commit, `dvc checkout` brings back the data that belonged to it. For tables, there are formats such as Delta Lake and Iceberg, which remember every earlier state of the table.

## Where the models live

A trained model is a product, and it needs a place where everybody can find it. This place is called a ==model registry==. Every model has a name, and each new version gets a number. For every version you can see by whom, when and from which run it was made.

Then you put labels on the versions, for example "in-use" for the one that is answering the customers right now. The server always loads the model with this label.

```py
from mlflow import MlflowClient

MlflowClient().set_registered_model_alias("digits", "in-use", 2)
model = mlflow.sklearn.load_model("models:/digits@in-use")
```

To change to a new version, you only move the label. And if something goes wrong at night, you move it back, which takes a second.

Write a page about each important model, which is called a ==model card==. It says what the model is for and what it isn't for, with which data it was trained, how good it is for different groups of people, and which weaknesses are known. This helps your colleagues, and it helps you in a year, when you have forgotten all of it.

## The same result twice

Even with the same code and the same data, two runs give slightly different results. The starting weights, the order of the examples and the dropout are random. If you set the seeds at the beginning, most of this disappears.

```py
import random
import numpy as np
import torch

def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)          # also for the graphics cards
```

On graphics cards a small difference often remains, because the numbers are added up in a different order each time. You can forbid this in PyTorch, but the training gets slower. Usually you don't need exactly the same number. What you need is that your conclusion is the same with another seed. So run the important experiments with three or five different seeds and give the mean and the spread, as you learned in [[reading-papers]].

::: try
The file with the runs from the first program has a weakness. If you change the code in between, the lines before and after can't be compared, and you can't see it. Add the number of the commit to each note. How can a Python program find it out?
---
```py
import subprocess

def commit():
    run = lambda *c: subprocess.run(c, capture_output=True, text=True).stdout
    name = run("git", "rev-parse", "--short", "HEAD").strip()
    changed = run("git", "status", "--porcelain")
    return name + (" with changes" if changed else "")
```

The second part is important. If there are changes that you haven't committed, the number alone isn't true, because nobody can get back to this state of the code. Some teams don't allow a long training run to start in this case. MLflow and Weights & Biases store the number of the commit by themselves.
:::

::: quiz
Q. You want to repeat an experiment. Which of these can you do without?
+ The name of the person who has done it | Yes. It is nice to know, but the result doesn't depend on it.
- The version of the data | With other data you get another result.
- The number of the commit | Without it, you don't know which code was used.
Q. Why are random settings often better than a grid?
+ Each run tries a new value of the setting that matters most | Yes. In a grid, the same few values are repeated again and again.
- They are faster to calculate | Each run takes as long as before.
- They always find the best setting | Nothing guarantees this.
Q. How does Git know which photos belong to a commit when DVC is used?
+ It stores a small file with the hash of the data | Yes. The photos themselves lie in a file storage.
- It stores all the photos | This would make the repository huge and slow.
- By the date of the photos | A date can be changed and says nothing about the content.
Q. The new model causes trouble at night. What do you do with a model registry?
+ You move the label "in-use" back to the old version | Yes. The server then loads the old model again.
- You train the old model again | It is still there, so this isn't necessary.
- You delete the new model | You want to find out later what was wrong with it.
:::
