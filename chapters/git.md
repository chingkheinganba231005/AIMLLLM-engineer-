---
needs: terminal
---
Most of us have had a folder that looks like this: `essay.doc`, `essay_final.doc`, `essay_final2.doc`, `essay_really_final.doc`. We make copies because we are afraid of losing something that worked. After a while nobody knows which copy is the newest, or what the difference is between any two of them. When several people work on the same thing and send copies to each other, it gets much worse.

Programmers solve this with ==Git==. Git keeps the whole history of a folder. You can see what the project looked like at any time in the past, who changed which line and why, and you can go back. It also lets many people work on the same files and helps them to put their changes together. Nearly every company uses it, and an interviewer will expect you to know it.

## Snapshots

The basic idea is simple. From time to time, when your work is in a good state, you ask Git to take a snapshot of the whole folder. Such a snapshot is called a ==commit==. Every commit has a short message that says what was changed, it knows who made it and when, and it remembers which commit came before it. The commits form a chain, and the chain is the history of your project. The folder together with its history is called a ==repository==, or repo for short.

Making a commit has two steps. First you choose the changes that you want in the snapshot. Then you take it. In between, the chosen changes are in a place that is called the ==staging area==.

::: fig areas
The way of a change into the history. Press Next and follow the file.
:::

It may seem strange that there are two steps. Imagine that you mended a mistake and at the same time started on something new that isn't finished. With two steps you can put the mended file into the snapshot now and leave the unfinished one out of it.

## The commands of every day

You only need `git init` once, to turn a folder into a repository. After that, a normal hour of work looks like this.

```sh
git status                 # what has changed?
git diff                   # show me the changes line by line
git add train.py           # choose this file for the snapshot
git commit -m "Train for ten epochs"
git log --oneline          # show the history
```

The output of `git diff` needs a little practice. A line with a minus in front was taken out, and a line with a plus was put in. Changing a line therefore shows up as one of each.

```out
 learning_rate = 0.1
-epochs = 5
+epochs = 10
```

Get into the habit of reading the diff before every commit. You will often find a line that you put in for testing and forgot to remove.

Commit often, and put one thing into each commit. A message such as "Fix the average when the list is empty" is helpful to somebody who reads the history a year later. A message such as "changes" or "stuff" is not. Many teams write the messages like orders, so "Add a test" and not "Added a test", but it matters more that they say something.

## Trying something without breaking what works

Suppose the program works, and you want to try an idea that may turn out to be bad. You don't want to spoil the good version while you are trying. In Git you make a ==branch== for this. A branch is a separate line of work that starts at some commit and goes its own way.

::: fig graph
Two lines of work that start from the same commit and come together again. The coloured labels are the names of the branches.
:::

The main line is usually called `main`. When you make a branch and switch to it, your new commits go there, and `main` stays as it was. If the idea was bad, you delete the branch, and nothing has happened. If it was good, you bring its changes back into `main`, and this is called a ==merge==.

```sh
git switch -c smaller-steps     # make a branch and go to it
# ... edit, add, commit ...
git switch main                 # go back
git merge smaller-steps         # bring the changes over
```

A branch in Git is nothing more than a label that is stuck on a commit. Making one takes no time and no space, so make as many as you like. It is quite normal to have a branch that lives for only an hour.

## When two people change the same line

Git is good at putting changes together. If one person changed the top of a file and another person changed the bottom, the merge works by itself. If both of them changed the same line in different ways, Git can't know which one is right, and it asks you. This is called a ==merge conflict==, and the file then looks like this.

```text
<<<<<<< HEAD
learning_rate = 0.05
=======
learning_rate = 0.01
>>>>>>> smaller-steps
epochs = 10
```

The part above the line of equals signs is what your current branch says. The part below it is what the other branch says. You decide what should be there, delete the three lines with the arrows and the equals signs, and then add and commit the file as usual. New programmers are afraid of conflicts, but nothing is lost when one happens. Git has only stopped to ask a question. If you want to get out of it, `git merge --abort` puts everything back as it was before the merge.

## GitHub and working with others

So far everything has happened on your own computer. A copy of the repository on a server makes it possible to share it, and it also saves you when your laptop falls into the sea. ==GitHub== is the best-known website that stores Git repositories. Git and GitHub are often confused. Git is the program that keeps the history, and GitHub is a place where you can put it.

```sh
git clone https://github.com/someone/project.git   # get a copy
git pull                       # fetch what others have done
git push                       # send my commits
```

`clone` makes a full copy of a repository on your machine, with its entire history. After that you `pull` to get the new commits of other people, and you `push` to send them yours.

In a team, people normally don't push straight to `main`. They push their branch and then open a ==pull request== on GitHub, which is a page that says "I would like to bring these changes into main, please have a look". Others read the changes, ask questions, and suggest improvements. The tests run by themselves. When everybody is happy, somebody presses the merge button. You can take part in public projects in the same way. You make your own copy of the project, which is called a fork, change something in it, and send a pull request to the owners. A small improvement to a well-known library is one of the best things you can show to somebody who might give you a job.

## Going back

Everybody makes mistakes, and Git has a way out of nearly all of them, as long as you committed your work.

| What happened | What helps |
|---|---|
| I changed a file and want the last committed version back | `git restore train.py` |
| I added a file to the staging area by mistake | `git restore --staged train.py` |
| My last commit message has a mistake in it | `git commit --amend` |
| A commit from last week broke something | `git revert 9628557` |
| I must switch branches but my work isn't finished | `git stash`, and later `git stash pop` |
| I have lost a commit | `git reflog` shows where you have been |

`git revert` makes a new commit that undoes an old one, so the history stays honest and nobody else is disturbed. There is also `git reset --hard`, which throws commits and changes away. Use it only on your own branch and only when you are sure, and never change the history of commits that you have already pushed, because other people may have built on them.

## What does not belong in a repository

Some files should never go into Git. The file `.gitignore` lists them, one on each line, and Git will act as if they were not there.

```text name:.gitignore
.venv/
__pycache__/
data/
*.pt
.env
```

Leave out the virtual environment and anything else that can be made again from the code. Leave out large files such as datasets and trained models, because Git keeps every version of every file for ever, and the repository would grow until nobody wants to download it. There are other tools for those, which we will meet in [[experiment-tracking]].

Above all, leave out passwords and keys. If you ever push a key by accident, deleting it in the next commit doesn't help, because it is still in the history, and there are programs that search GitHub for keys all day long. Go to the service that gave you the key at once, cancel it, and make a new one.

::: try
Do this on your computer, because Git can only be learned with your hands. Make a folder with one text file in it, run `git init`, and commit the file. Make a branch, change a line there, and commit. Go back to `main`, change the same line in another way, and commit. Now merge the branch and solve the conflict. Then look at your work with `git log --oneline --graph`.
---
This is what the history of such an exercise looks like. The star marks a commit, and the lines show how the branch left and came back.

```out
*   a243ad7 Merge smaller-steps
|\
| * 9628557 Use a smaller learning rate
* | d74fa97 Lower the learning rate a little
|/
* 259e1f1 Train for ten epochs
* 33573da Add the first training script
```
:::

::: quiz
Q. What does `git add` do?
+ It chooses changes for the next commit | Yes. They wait in the staging area until you run `git commit`.
- It saves the changes in the history for good | That is what `git commit` does. After `git add` nothing is in the history yet.
- It sends the file to GitHub | Sending is done by `git push`, and only commits are sent.
Q. You want to try an idea that might not work. What do you do?
+ Make a branch and try it there | Yes. The main line stays as it is, and you can throw the branch away or merge it later.
- Copy the folder and work in the copy | It would work, but then you are back to having many copies and nobody knows which one is right.
- Commit straight to `main` and hope for the best | If the idea fails, everybody who uses `main` has the broken version.
Q. Git reports a merge conflict. What has happened?
+ Two branches changed the same lines in different ways | Yes. Git can't choose between them, so it asks you to edit the file and commit it.
- The repository is damaged and has to be cloned again | Nothing is damaged. The merge is paused, and you can finish it or cancel it with `git merge --abort`.
- Two people used Git at the same moment | Time has nothing to do with it. What matters is whether they changed the same lines.
Q. You pushed a password by accident. What is the first thing to do?
+ Change the password at the service it belongs to | Yes. It has to be treated as stolen, since others may have copied it already.
- Delete it from the file and push again | The old commit still holds it, and anybody can read the old commits.
- Add the file to `.gitignore` | This only works for files that Git does not know yet. The password is already in the history.
:::
