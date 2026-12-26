---
needs: terminal, projects-and-tests, web-services
---
Your program runs perfectly on your laptop. You send it to a colleague, and it doesn't start. She has another version of Python, a library is missing, and her system is Windows. You look for the problem for two hours. Then you put the same program on a server, and the whole thing begins again.

The sentence "It works on my machine" is one of the oldest jokes among programmers. In 2013 a tool called ==Docker== appeared, and somebody answered: "Then we will ship your machine." This is not far from the truth. You pack your program together with everything it needs into one closed package, and this package runs in the same way everywhere.

## Images and containers

A shipping container is a good picture for this. Before there were containers, each piece of cargo was loaded by hand, and each ship was packed differently. Today every container has the same size and the same corners, and no crane has to know whether there are bananas or bicycles inside.

In Docker there are two words that people often mix up. An ==image== is the finished package. It is a file that contains a small Linux system, Python, your libraries, and your program. It never changes. A ==container== is a running copy of an image. You can start ten containers from the same image, just as you can bake ten cakes from one recipe, and what happens in one of them doesn't touch the others.

A container isn't a complete computer inside your computer. It uses the kernel of the system on which it runs, and it only has its own files, its own network and its own list of programs. That is why it starts in less than a second.

## The recipe

The recipe for an image is a text file with the name `Dockerfile`. Each line is one step.

```docker name:Dockerfile
FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py model.joblib ./

RUN useradd worker
USER worker

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

The first line says on which finished image we build. Here it is a small Linux with Python 3.13. Then we choose a folder, copy the list of the libraries, and install them. After that we copy our own files. The two lines with `worker` make sure that the program doesn't run as the all-powerful user root. The last line says what happens when a container starts.

With two commands you build the image and start a container.

```sh
docker build -t predictor:1.0 .
docker run -p 8000:8000 predictor:1.0
```

The part `-p 8000:8000` opens a door. A request that arrives at port 8000 of your computer is passed on to port 8000 inside the container. Without it, nobody could reach the server.

## The order of the lines

Why do we copy the file `requirements.txt` first and our program later? It would be shorter to copy everything at once.

Each line of the recipe makes a ==layer==, and Docker remembers the layers. When you build the image again, it goes through the lines from the top. As long as nothing has changed, it takes the stored layer, which costs no time. At the first line where something is different, it starts to work, and from there on every line has to be done again.

::: fig layers
Two recipes for the same program. Change a file and see which layers have to be built again.
:::

You change your own program twenty times a day, and the libraries perhaps once a month. So the slow steps that rarely change belong at the top, and the things that change all the time belong at the bottom. This small rule can save you several minutes with every build.

## Keeping it small

An image with PyTorch and the software for graphics cards can easily have ten gigabytes. Each server has to load it before it can start, so size costs time and money. Some habits help.

Begin with a small base image, such as the ones that end in `slim`. Install only what the program really needs. Write a file `.dockerignore` with the names of everything that shouldn't be copied, such as the data, the folder `.git` and your virtual environment. And if you need a compiler to build a library, use a build in two stages. In the first stage you build, and into the second one you copy only the result.

```docker
FROM python:3.13 AS builder
COPY requirements.txt .
RUN pip wheel --wheel-dir /wheels -r requirements.txt

FROM python:3.13-slim
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir /wheels/*
```

What should happen with the weights of your model? If they are small, you can copy them into the image. If they have several gigabytes, it is better to load them from a file storage when the container starts, or to connect a folder that lies outside.

## What a container forgets

When a container is deleted, all the files that were written inside it are gone. This is intended. It should be possible to throw away a container at any moment and to start a new one. Everything that has to last belongs outside, in a database or in a ==volume==, which is a folder of the real computer that you connect with the container.

```sh
docker run -p 8000:8000 \
  -v "$PWD/models:/app/models" \
  -e API_KEY="$API_KEY" \
  --gpus all \
  predictor:1.0
```

The option `-v` connects the folder. The option `-e` hands over an environment variable. Passwords and keys always come in this way, and never as a part of the image, because everybody who gets the image could read them. The option `--gpus all` lets the container use the graphics cards. For this, the driver must be installed on the computer, together with a small helper called the NVIDIA Container Toolkit. The rest of the CUDA software can be inside the image.

## Several containers together

A real system has a server, a database, and perhaps a cache. You can describe them all in one file and start them together with `docker compose up`.

```yaml name:compose.yaml
services:
  api:
    build: .
    ports: ["8000:8000"]
    environment:
      DATABASE_URL: postgresql://app:secret@db:5432/app
    depends_on:
      db:
        condition: service_healthy
  db:
    image: postgres:17
    environment:
      POSTGRES_USER: app
      POSTGRES_PASSWORD: secret
    volumes: ["data:/var/lib/postgresql/data"]
    healthcheck:
      test: ["CMD", "pg_isready", "-U", "app"]
volumes:
  data:
```

The containers find each other by name. For the server, the address of the database is simply `db`. A new colleague can now start the whole system with a single command, and this is a real pleasure when you have seen the alternative.

To share an image, you push it to a ==registry==, which is for images what GitHub is for code. From there, any server in the world can fetch it. Give each version a number of its own. If you always use the name `latest`, you never know what is really running.

::: try
A friend has written this recipe. The image has 9 GB, each build takes six minutes, and the key of a paid service is in it. Find the mistakes.

```docker
FROM python:3.13
COPY . .
ENV API_KEY=sk-12345
RUN pip install torch fastapi uvicorn pandas jupyter
CMD ["python", "train_and_serve.py"]
```
---
The line `COPY . .` comes before the installation, so every little change in the code makes Docker install all the libraries again. It also copies everything, including the data and the folder `.git`, because there is no `.dockerignore`.

The key is written into the image, and everybody who gets the image can read it. It should be handed over with `-e` when the container is started. And after such a mistake, the key has to be replaced.

Jupyter isn't needed on a server, the versions of the libraries aren't fixed, and the base image is the large one. Finally, the program trains and serves at the same time, so each new container would first train for hours. Training and serving should be two different programs.
:::

::: quiz
Q. What is the difference between an image and a container?
+ The image is the package, and a container is a running copy of it | Yes. You can start many containers from one image.
- An image is for pictures and a container is for programs | The word image has nothing to do with pictures here.
- They are two words for the same thing | People mix them up, but an image doesn't run.
Q. You have changed one line in your program. Which layers are built again?
+ The one that copies the program, and all the ones after it | Yes. That is why the program should be copied late.
- All of them | The layers above the change are taken from the store.
- Only the one that copies the program | The later layers build on it, so they have to be done again too.
Q. A container writes its results into a file inside its own system. Then it is deleted. Where is the file?
+ It is gone | Yes. What should last belongs in a volume or a database.
- In the image | An image never changes.
- In the folder in which you typed the command | Only if you have connected this folder with `-v`.
Q. How does a password get into a container?
+ As an environment variable or a secret when it is started | Yes. Then it isn't a part of the image.
- It is written into the Dockerfile | Everybody with the image could read it.
- It is stored in the program | Then it would also be in Git, which is even worse.
:::
