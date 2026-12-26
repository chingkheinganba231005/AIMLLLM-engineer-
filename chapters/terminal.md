---
needs: projects-and-tests
---
The large computers on which models are trained have no screen, no mouse and no windows. They stand in a room far away, and you talk to them by typing. So a machine learning engineer spends a good part of the day in a window that shows nothing but text. It looks unfriendly at first. After a week or two you will find that many jobs are quicker this way, because typing one line can do what would take two hundred clicks.

## Commands

The window where you type is called a ==terminal==, and the program inside it that reads what you type and does it is called the ==shell==. The most common shells are `bash` and `zsh`, and for our purposes they are the same. On a Mac and on Linux you already have a terminal. On Windows, install the Windows Subsystem for Linux (you can do that by typing `wsl --install` into the Windows terminal), and you will have a real Linux on your machine.

When the shell is ready, it shows a short text that is called the ==prompt==, often ending in a dollar sign. You type a command and press Enter. In books the dollar sign is printed in front of a command to show that you should type what comes after it, so please don't type the dollar sign itself.

A command is made of words with spaces between them. The first word is the name of a program, and the other words are arguments for it. Words that begin with a minus sign are called options, and they change how the program behaves.

```sh
ls -l photos
```

This runs the program `ls`, which lists files, on the folder `photos`, and the option `-l` asks for the long form with sizes and dates.

## Where am I?

Files are kept in folders, folders can hold other folders, and the whole thing looks like a tree that is growing downwards. On Linux the folder at the very top is written as a single slash, `/`. Every file has a ==path==, which is the list of folders you go through to reach it, such as `/home/leima/project/train.py`.

The shell is always standing in one of the folders. If you know three commands, you can move around: `pwd` tells you where you are, `ls` shows what is here, and `cd` takes you to another folder. Two dots mean the folder above, so `cd ..` goes up by one. The sign `~` stands for your own home folder.

Here is a small shell to practise in. It isn't connected to a real computer, so you can't damage anything.

::: fig shell
Type a command and press Enter. Good ones to begin with are `ls`, then `cd project`, then `ls` again, and then `cat train.py`.
:::

A path that begins with a slash starts from the top and means the same thing wherever you are. A path without a slash at the front starts from the folder you are standing in. When a program says that it can't find a file that you can clearly see, it is almost always looking from a different folder than you think. Type `pwd` and compare.

## Working with files

| Command | What it does |
|---|---|
| `mkdir data` | makes a folder |
| `cp a.txt b.txt` | copies a file |
| `mv a.txt data/` | moves a file, or gives it a new name |
| `rm a.txt` | deletes a file |
| `rm -r data` | deletes a folder and everything in it |
| `cat a.txt` | shows a whole file |
| `less a.txt` | shows a long file page by page (press `q` to leave) |
| `head a.txt`, `tail a.txt` | shows the first or the last ten lines |
| `nano a.txt` | opens a small editor inside the terminal |

Please be careful with `rm`. There is no bin that you could get the file back from, and the shell doesn't ask whether you are sure. Before you delete with a star, as in `rm *.csv`, first type `ls *.csv` and look at the list, since both commands will act on the same files.

You don't have to type long names. Write the first few letters and press the Tab key, and the shell fills in the rest. The arrow key that points up brings back the commands you typed before, and Ctrl and R together let you search in them.

## Joining small programs together

Most of the programs in the terminal do one small job. They become useful when you connect them. The sign `|` is called a ==pipe==, and it hands the output of one program to the next one as its input.

```sh
cat log.txt | grep error | wc -l
```

`cat` reads the file, `grep error` keeps only the lines that contain the word error, and `wc -l` counts the lines. So this tells you how many errors are in the log. You could do the same with a Python program, but this took ten seconds to write. Try `cat data/marks.csv | sort` in the shell above, after going into `project`.

The sign `>` sends the output into a file, and `>>` adds it to the end of a file. When you start a long training run, you will often write something like `python train.py > log.txt`, and then look at the end of the file while it grows with `tail -f log.txt`.

To find things, there are two commands you should know. `grep -r "learning_rate" .` searches for a word in all files below the current folder, and `find . -name "*.csv"` searches for files by their names.

## Who may do what

On Linux every file belongs to somebody, and there are three rights: to read it, to write to it, and to run it as a program. In the long listing of `ls -l` you see them as letters, like `rw-r--r--`. The first three letters are for the owner, the next three are for a group of users, and the last three are for everybody else. If the shell says "Permission denied", you don't have the right you need. `chmod +x run.sh` gives a file the right to be run.

One user, called root, may do everything. If you put `sudo` in front of a command, it is carried out as root. You need this to install programs for the whole machine, for example with `sudo apt install git` on Ubuntu. Use it only when you know why you need it, because root can also delete the whole system without being asked twice.

## Programs that are running

| Command | What it does |
|---|---|
| Ctrl and C | stops the program that is running in front of you |
| `ps aux` | lists all running processes |
| `htop` | shows a live picture of processor and memory use |
| `nvidia-smi` | shows what the GPUs are doing and how full they are |
| `kill 4312` | asks the process with that number to stop |
| `df -h`, `du -sh data` | shows free disk space, and the size of a folder |

When you close the terminal, the programs that you started in it are stopped too. That is a nuisance when a training run takes two days. The program `tmux` helps here. It keeps a shell alive on the machine even when you go away. You type `tmux` to begin, start your training, and press Ctrl and B and then D to leave. The next day you type `tmux attach`, and everything is still there.

## Settings of the shell

The shell has variables as well, and they are handed on to every program it starts. We call them ==environment variables==. By old habit they are written in capital letters.

```sh
export API_KEY="put-your-key-here"
echo $API_KEY
python app.py
```

A Python program can read this with `os.environ["API_KEY"]`. This is the usual way to give a program a password or a key without writing it in the code, where it might end up on the internet by accident.

An important one is `PATH`. It is a list of folders, and when you type a command, the shell looks for a program of that name in each of these folders. If you get "command not found" for something that you have installed, its folder is probably missing from `PATH`. What you write in the file `~/.bashrc` is run each time a shell starts, so that is the place for settings you always want.

If you find that you type the same five commands every day, put them in a file, with one command on each line, and call it something like `run.sh`. Then `bash run.sh` does all of them. Such a file is called a shell script.

## Working on a computer far away

To open a shell on another machine, you use ==SSH==, which stands for secure shell. Everything you type is sent over the network in a form that nobody in between can read.

```sh
ssh leima@gpu1.example.com
```

The part before the @ sign is your name on that machine, and the part after it is the address of the machine. From then on, what you type is carried out over there, until you type `exit`.

You could log in with a password, but nearly everybody uses a pair of keys. You make them once with `ssh-keygen`, and you get two files. It helps to think of the public key as a padlock and of the private key as the only key that opens it. You can give copies of the padlock to anyone, and you put one on every machine that you want to enter. The private key stays on your own computer, and you never send it to anybody. When you connect, the other machine asks you to open the padlock, and only you can do that. The command `ssh-copy-id leima@gpu1.example.com` puts the padlock in the right place for you.

To copy files between the two machines, use `scp` for one file and `rsync` for whole folders. The second one only sends what has changed, and it can carry on after the connection was lost.

```sh
scp train.py leima@gpu1.example.com:project/
rsync -av data/ leima@gpu1.example.com:project/data/
```

There is one more thing that you will use often. Some tools, like Jupyter notebooks, show themselves as a web page, but the page is only visible on the machine where they run. SSH can dig a tunnel, so that a door on your laptop leads to a door on the far machine.

```sh
ssh -L 8888:localhost:8888 leima@gpu1.example.com
```

::: fig tunnel
The browser on the laptop thinks that the notebook is running next door. SSH carries every request to the far machine and brings the answer back.
:::

After this, you can open `http://localhost:8888` in the browser on your own laptop, and you will see the notebook that is running on the machine with the GPU.

::: quiz
Q. A program can't find `data/marks.csv`, although the file exists. What should you check first?
+ Which folder you are in, with `pwd` | Yes. The path has no slash at the front, so it is read from the folder where the program was started.
- Whether the file is too big to open | A big file would be found. You would only have trouble reading all of it.
- Whether you should run it with `sudo` | More rights will not help the program look in the right folder.
Q. What does `cat names.txt | sort > sorted.txt` do?
+ It writes the lines of `names.txt` in order into `sorted.txt` | Yes. The pipe hands the text to `sort`, and the arrow sends the result into a file.
- It sorts the lines inside `names.txt` itself | `names.txt` is only read. The result goes into a new file.
- It shows the sorted lines on the screen | It would without the last part. The `>` sends them into the file, so you see nothing.
Q. Which file may you give to other people?
+ The public key | Yes. It is like an open padlock, and nobody can do anything with it except lock something that only you can open.
- The private key | Anybody who has it can log in as you. It should never leave your computer.
- Both of them, since they only work as a pair | They do work as a pair, but the whole safety of it depends on the private one staying with you.
Q. You want a training run on a far machine to continue after you close your laptop. What helps?
+ Starting it inside `tmux` | Yes. The shell in tmux lives on the far machine and does not end when your connection does.
- Starting it with `sudo` | It would still be stopped when the terminal closes.
- Sending its output into a file with `>` | This keeps the output, but the program itself is still stopped when the connection ends.
:::
