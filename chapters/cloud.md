---
needs: docker, networks
---
A good graphics card for training costs as much as a car, and you may need eight of them for three days and then none for two months. It would be silly to buy them. So you rent them by the hour from somebody who owns hundreds of thousands. This is what people call the ==cloud==. There is nothing mysterious about it. It is a very large number of computers in halls all over the world, and you can start and stop them with a few commands.

The three largest providers are Amazon with AWS, Microsoft with Azure, and Google with its Google Cloud. This chapter uses AWS for the examples, because it is mentioned in most job descriptions. The others have the same building blocks with other names, and there is a table for translating them below.

## The five building blocks

AWS has more than two hundred services, and nobody knows them all. You can do nearly everything with five kinds.

::: fig blocks
What do you need? Tap on a need to see the service that people usually take for it.
:::

==EC2== rents computers. You choose the size, for example 8 processor cores and 32 GB of memory, or a machine with eight graphics cards. After a minute you can log in with `ssh`, as you learned in [[networks]]. You pay for each second until you switch it off.

==S3== stores files. It has no limit, it is cheap, and it hardly ever loses anything. Data, models and backups belong here. The files lie in large boxes called buckets, and each file has a name such as `s3://my-company-models/digits/v3.pt`.

For databases there is RDS, which runs Postgres for you, makes backups, and replaces broken machines.

For containers there are several services. The simplest ones take your image and do the rest. The large one is EKS, which is a ready-made Kubernetes.

And for models there are SageMaker, which helps with the whole way from the training to the server, and Bedrock, where you can use finished language models of several companies.

## Regions

The halls of the computers are in about forty places, which are called ==regions==, for example Mumbai, Singapore or Frankfurt. Each region has several separate buildings, so that a fire in one of them doesn't stop everything.

Choose a region that is close to your users, since the distance costs time, as you saw in [[networks]]. Sometimes the law also says that the data must stay in the country. Prices differ a little, and not every region has the newest graphics cards. If you put your data in one region and your computers in another, everything gets slow, and you also pay for the transport.

## Who may do what?

In the cloud, every action is a request, and for each request the cloud asks: "May this person do this?" The rules for it are managed by a service called ==IAM==. This is the part that beginners find most annoying, and it is also the most important one.

The rule is that everybody gets only the rights that they really need. A server that reads models from one bucket needs exactly this right, and not the right to delete databases.

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": ["s3:GetObject"],
    "Resource": "arn:aws:s3:::my-company-models/*"
  }]
}
```

People have users with a password and a second factor. Programs should have no password at all. You give the server a ==role==, and the cloud hands it a key that changes every few hours. Then there is nothing in your code that could be stolen.

Never put a secret key into a Git repository. There are programs that search GitHub for such keys all day long, and they find a new one within minutes. Then somebody starts a hundred expensive machines with your account. If it has happened, delete the key in the cloud at once. It isn't enough to remove it from the file, because it is still in the history.

## Using it from Python

The library for AWS is called `boto3`.

```py
import boto3

s3 = boto3.client("s3", region_name="ap-south-1")
s3.upload_file("digits.pt", "my-company-models", "digits/v3.pt")
s3.download_file("my-company-models", "digits/v3.pt", "digits.pt")

for item in s3.list_objects_v2(Bucket="my-company-models",
                               Prefix="digits/").get("Contents", []):
    print(item["Key"], item["Size"])
```

You find the same functions in the program `aws` for the terminal, for example `aws s3 cp digits.pt s3://my-company-models/digits/v3.pt`. For anything that should exist for longer than an afternoon, use Terraform from the last chapter and don't click it together by hand.

## What it costs

The cloud is cheap at the beginning and can become frighteningly expensive. Nearly every team has a story about a machine that somebody forgot to switch off over the holidays.

There are three ways to pay for a machine. With the normal price you can stop at any moment. If you promise to use a machine for one or three years, you pay much less, often about half. And machines that are free at the moment are sold as ==spot instances== for a fraction of the price. The catch is that they can be taken away from you with a warning of two minutes.

For training, spot machines are attractive. You save the state of the training to S3 every half an hour, and if the machine disappears, you go on from there with the next one. How to do this well is explained in [[clusters]]. For a server that has to answer users at any time, they are too risky.

::: fig pay
What does a model cost if you use a service that asks for money per request, and what does it cost on your own machine? The prices are examples that you can change.
:::

The figure shows a question that comes up in every project. If you have few requests, a service that you pay by use is cheaper, because your own machine would be bored most of the time. If you have many, your own machine wins. Don't forget to count your own time, because somebody has to look after the machine.

Do these three things on the first day. Set a budget with a warning, so that you get an email when the costs go above a certain sum. Give every machine a label with the name of the project and the person. And let the machines for experiments switch themselves off in the evening.

Pay attention to the traffic as well. Bringing data into the cloud is usually free. Taking it out costs money for each gigabyte, and for large amounts of data this can be the largest item on the bill.

## The same things with other names

| | AWS | Google Cloud | Azure |
|---|---|---|---|
| computers | EC2 | Compute Engine | Virtual Machines |
| files | S3 | Cloud Storage | Blob Storage |
| containers without your own cluster | ECS Express Mode | Cloud Run | Container Apps |
| Kubernetes | EKS | GKE | AKS |
| Postgres | RDS | Cloud SQL | Azure Database |
| training and serving models | SageMaker | Agent Platform | Azure Machine Learning |
| ready-made language models | Bedrock | Agent Platform | Microsoft Foundry |
| rights | IAM | IAM | Entra ID |

These names change now and then. What Google now calls the Gemini Enterprise Agent Platform had the name Vertex AI until April 2026, and many job descriptions still use the old one. So look the names up before you write them into an application. There are also smaller providers that only rent out graphics cards, such as Lambda, RunPod and CoreWeave. They are often much cheaper, and for learning and for training runs they are a good choice.

::: try
You want to train a model for 40 hours on a machine that costs 20 dollars per hour, or 7 dollars per hour as a spot instance. The spot machine is taken away once every 10 hours on average, and each time you lose the work since the last saved state, and 10 minutes until a new machine is running. How much do you pay in both cases, if you save the state every 30 minutes?
---
The normal machine costs $40 \cdot 20 = 800$ dollars.

With the spot machine you are interrupted about four times. Each time you lose 15 minutes on average, because the interruption comes somewhere between two saved states, and 10 minutes for the new start. Together this is about 1.7 hours. You pay for 41 hours, since you don't pay while you have no machine, and this makes about 290 dollars. The training is finished less than two hours later and costs about a third.
:::

::: quiz
Q. Your program on a server has to read files from S3. How does it get the permission?
+ The server gets a role with exactly this right | Yes. There is no key that could be stolen or forgotten.
- You write your own secret key into the program | It would sooner or later end up in Git.
- You make the bucket public | Then the whole world could read your files.
Q. For which task are spot instances a good choice?
+ A training run that saves its state regularly | Yes. If the machine disappears, you go on with another one.
- The only server of a hospital | It could disappear at any moment.
- A database | It must not lose anything, and it should always be there.
Q. You have 200 requests a day to a language model. What is probably cheaper?
+ A service that you pay per request | Yes. Your own machine with a graphics card would do nothing for most of the day.
- Your own machine | It costs the same whether it has 200 requests or 200,000.
- Both cost the same | With so few requests the difference is very large.
Q. A secret key was in a public repository for ten minutes. What do you do first?
+ Delete the key in the cloud and create a new one | Yes. You must assume that somebody has it already.
- Remove the line and make a new commit | The key is still in the history of the repository.
- Nothing, because ten minutes are very short | Programs find such keys within minutes.
:::
