---
needs: data-parallel, terminal
---
A thousand graphics cards don't stand under somebody's desk. They are in a hall, in racks with hundreds of computers, together with a cooling system that is louder than a train. Such an installation is called a ==cluster==, and many people want to use it at the same time. In this chapter you will learn how you get your share of it, and what to do about the fact that in such a large machine something is always broken.

## Standing in line with Slurm

In most clusters at universities and in many companies, a program called ==Slurm== decides who gets which computers and when. You don't log in to a computer and start your program there. You write down what you need, hand it in, and wait until it is your turn, like at a counter in an office.

Your request is a small shell script. The lines that begin with `#SBATCH` say what you need.

```sh name:train.sh
#!/bin/bash
#SBATCH --job-name=little-gpt
#SBATCH --nodes=4                  # four computers
#SBATCH --ntasks-per-node=1        # one starter on each of them
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --time=24:00:00            # at most one day
#SBATCH --output=logs/%j.out       # %j is the number of the job

export MASTER=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
srun torchrun --nnodes=4 --nproc_per_node=8 \
     --rdzv_backend=c10d --rdzv_endpoint="$MASTER:29500" \
     train.py
```

With `sbatch train.sh` you hand it in, and you get a number. With `squeue --me` you see whether the job is waiting or running, and with `scancel` and the number you stop it. For quick tests, `srun --gpus=1 --pty bash` gives you a shell on a computer with one card.

The command `srun` starts `torchrun` once on each of the four computers. These four find each other through the address of the first one, and each starts eight processes. So there are 32 processes in total, and your `train.py` from the chapter on data parallel training runs without any change.

Ask only for the time that you really need. Slurm fills gaps with short jobs, so a job for two hours often starts at once, while one for three days waits until Monday. If your job goes over its time, it is stopped without mercy.

Other clusters are managed with Kubernetes, which you know from [[kubernetes]]. The questions stay the same.

## The large and the small storage

A cluster has a common file system that all the computers can see. It is large, but when a thousand processes open a million small photos at the same moment, it breaks down, and all the other users will be angry with you. So pack small files into a few large ones, and copy the data to the fast disk inside each computer before the training begins.

Do the slow preparation of the data before you ask for the expensive cards. It is embarrassing, and very common, to reserve 32 cards that wait for two hours while one single processor is unpacking photos.

## Something is always broken

A single graphics card runs for years without any trouble. But if you have 16,000 of them, a card will fail every few hours, and in addition there are cables, power supplies and software. When Meta trained its largest Llama 3 model on 16,000 cards, the training was interrupted 419 times in 54 days without having been planned. That is about eight times every day.

Remember that in data parallel training all the cards wait for each other. If one of them fails, everything stops. So you need a way to go on from where you were.

## Saving the state

At regular intervals, the training writes its complete state to the disk. This is called a ==checkpoint==. It must contain everything that is needed to go on as if nothing had happened.

- The weights and the averages of the optimiser.
- The number of the step, and with it the learning rate.
- The place in the data, so that nothing is read twice or left out.
- The state of the random numbers.

People often forget the third point. They only notice it when the loss makes a strange jump after a restart.

How often should you save? If you do it too rarely, you lose many hours with each failure. If you do it too often, you spend your time with writing. There is a well-known rule of thumb by John Young from 1974. If saving takes $C$ minutes, and there is a failure every $M$ minutes on average, the best interval is about

$$\sqrt{2\,C\,M}$$

::: fig fail
How much time is lost with different intervals. Change the number of cards, and see how the best interval moves.
:::

Let us check the rule with a simulation. We take a training run that needs 1,000 hours of work, and let failures happen at random moments.

```py run
import math
import random

def simulate(interval, save=0.05, between=8.0, need=1000.0, restart=0.2):
    """All times are in hours. Returns how long the training takes."""
    random.seed(1)
    clock = done = 0.0
    failure = random.expovariate(1 / between)
    while done < need:
        step = min(interval, need - done)
        if clock + step + save <= failure:      # it went well
            clock += step + save
            done += step
        else:                                   # back to the last checkpoint
            clock = failure + restart
            failure = clock + random.expovariate(1 / between)
    return clock

best = math.sqrt(2 * 0.05 * 8)
for interval in (0.1, 0.3, best, 3, 8):
    print(f"every {interval:4.1f} hours: {simulate(interval):6.0f} hours")
```

The interval of the rule is the third one, and it is close to the best that is possible. You can also see that a small mistake in either direction doesn't matter much.

A checkpoint of a large model has several terabytes. To write it quickly, each card writes its own part, all at the same time. And the training doesn't have to wait until the disk has finished. The state is first copied into the memory of the computer, which takes a few seconds, and then written in the background. PyTorch has functions for this in `torch.distributed.checkpoint`.

## Living with failures

A few habits make life easier. Before a large job, run a short test on each computer that checks the cards, their speed and the connections, and leave out the ones that are weak. Let a small program watch whether the number of the step is growing. If it isn't, something hangs, and the job should be started again automatically. Keep the last three checkpoints and not only the last one, because the last one may be damaged or may already contain a `nan`. And test the restart on the first day. A checkpoint that you have never loaded is only a hope.

Now and then a card doesn't fail but calculates wrongly, without any message. Large companies run test calculations regularly to find such cards.

::: try
You train on 512 cards. A single card fails once in five years on average, and everything else in the computer about equally often. Saving a checkpoint takes 2 minutes. How often does your training fail, and how often should you save?
---
```py run
hours = 5 * 365 * 24
between = hours / (512 * 2)               # cards and the rest
interval = math.sqrt(2 * (2 / 60) * between)
print(f"a failure every {between:.0f} hours,",
      f"save every {interval:.1f} hours")
```

You will have about one failure in two days. If you save every one or two hours, you lose less than an hour with each failure, and the writing takes less than 3% of the time.
:::

::: quiz
Q. What do the lines with `#SBATCH` in a Slurm script do?
+ They say how many computers, cards and how much time you need | Yes. Slurm reads them before the job starts.
- They are comments for other people | They look like comments, but Slurm reads them.
- They start the training | This is done by the commands below them.
Q. Why does a training run with 16,000 cards fail several times a day?
+ Each part fails very rarely, but there are so many parts, and one failure stops everything | Yes. It is only a question of numbers.
- Cards in clusters have a lower quality | They are the best cards that you can buy.
- The programs contain more mistakes | They may, but most of the failures come from the hardware.
Q. What belongs in a checkpoint besides the weights?
+ The state of the optimiser, the number of the step and the place in the data | Yes. Without them, the training doesn't go on as before.
- All the training data | It is already on the disk. Only the place in it is needed.
- Nothing | The averages of Adam would start from zero, and the loss would jump.
Q. Saving takes longer than you thought. What happens to the best interval between two checkpoints?
+ It gets longer | Yes. If saving is expensive, you do it less often.
- It gets shorter | Then even more time would be spent on writing.
- It stays the same | It depends on both the time for saving and the time between failures.
:::
