---
needs: git, docker, evals
---
In many companies, a new version used to be a small festival of fear. Once a month, on a Friday evening, somebody copied files to the server by hand, following a list with forty steps. Something was always forgotten. After that, nobody dared to change anything for another month.

The better way sounds strange at first. Release more often, perhaps ten times a day, but in tiny steps, and let a machine do every step. A small change is easy to understand and easy to take back. In this chapter you will see how this works for programs, and then how even the servers themselves can be described in files.

## The assembly line

Each time somebody sends code to GitHub, a computer can go through a list of tasks. It takes the new code, checks it, builds it, and puts it on the server if everything is fine. This is called ==CI/CD==. The first half, continuous integration, means that every change is tested at once together with the work of all the others. The second half, continuous delivery, means that a change that has passed can be released at any time.

::: fig line
A change on its way to the users. Choose what is wrong with it, and see where it is stopped.
:::

The idea behind the order is simple. The quick checks come first, because then you know within a minute if you have made a silly mistake. The slow and expensive ones come later.

With GitHub, you describe the tasks in a file in the folder `.github/workflows`.

```yaml name:.github/workflows/release.yaml
name: release
on:
  push:
    branches: [main]
  pull_request:

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with: {python-version: "3.13", cache: pip}
      - run: pip install -r requirements.txt
      - run: ruff check .
      - run: pytest
      - run: python evals/quick.py --at-least 0.85

  release:
    needs: test
    if: github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - run: docker build -t registry.example.org/predictor:${{ github.sha }} .
      - run: ./push-and-deploy.sh ${{ github.sha }}
        env:
          DEPLOY_KEY: ${{ secrets.DEPLOY_KEY }}
```

The first job runs for every change, even for one that is only a proposal. The second one runs only after the first has succeeded, and only on the main branch. The image gets the number of the commit as its name. So for every running container you can say exactly from which code it was made. The key isn't in the file. It is stored by GitHub in a safe place and is only handed over at the moment when it is needed.

## Models are different

For ordinary programs, the tests say whether everything is right. For a model there is more to check. The code may be perfect, and the model can still be worse than the old one, because the data has changed.

So the assembly line for a model has additional stations. Does the new data have the expected form, as in [[data-pipelines]]? Is the new model at least as good as the old one on the same test set, and for small groups of users as well? Is it fast enough, and does it fit into the memory? Only if all the answers are yes may it go on. For applications with language models, the evals from [[evals]] belong here.

## Letting it out carefully

Even after all these tests, you don't want to give the new version to all users at once. There are three common ways to be careful.

With a ==canary release==, only 1% of the users get the new version at first. You watch the errors and the waiting times. If everything looks good after an hour, you go to 10%, then to 50%, and finally to all. The name comes from the birds that miners took with them into the mine. If the bird fell silent, the air was bad, and everybody ran.

With a blue-green release, you have two complete systems. The blue one is in use, and the green one gets the new version. When it is ready, you turn a switch, and all requests go to green. If something is wrong, you turn the switch back within seconds.

With a shadow release, the new model gets a copy of all the real requests, but its answers are only stored and never shown to anybody. This is very useful for models, because you can compare the old and the new answers without any risk.

In all three cases, the way back has to be easy. Try it before you need it.

## Servers written in files

Your service needs a server, a database, a network, a file storage and some rights. You could click all this together on the website of a cloud provider. After half a year, nobody knows any more what was clicked and why, and nobody could build it a second time.

So people describe the servers in files as well, and this is called infrastructure as code. The best-known tool for it is ==Terraform==. There is also a free version of it with the name OpenTofu, which works in nearly the same way.

```hcl name:main.tf
provider "aws" {
  region = "ap-south-1"            # Mumbai
}

variable "size" {
  default = "t3.medium"
}

resource "aws_s3_bucket" "models" {
  bucket = "my-company-models"
}

resource "aws_instance" "api" {
  ami           = "ami-0123456789abcdef0"
  instance_type = var.size
  tags          = { Name = "predictor" }
}
```

The file says what should exist. It is the same thought as in [[kubernetes]]. You describe the wish, and the tool finds out what has to be done. Two commands are important.

```sh
terraform plan      # what would you change?
terraform apply     # do it
```

::: fig plan
On the left is the file, and on the right is what really exists in the cloud. Change the file and look at the plan.
:::

Always read the plan before you say yes. Some changes can be made to a running server, but for others it has to be destroyed and built again. If this server is your database, one careless "yes" can cost you all your data. In the plan, you recognise this by the words "must be replaced".

To know what it has built before, Terraform keeps a file that is called the state. It must not get lost, and two people must not write to it at the same moment. So it is stored in a common place in the cloud with a lock, and never on somebody's laptop.

Now the servers have all the advantages of code. The files are in Git, so you can see who has changed what. A colleague looks at the plan before it is carried out. And if you need the same system in another country, or for a test, you apply the same files with other values.

::: try
A team has this order in its assembly line: build the image (6 minutes), run the full evals (20 minutes), run the unit tests (30 seconds), check the style of the code (5 seconds). Most changes fail because of a small mistake in the code. What would you change?
---
The order should be turned around. First the style check, then the unit tests, then the image, and the evals at the end. Now most of the bad changes are found after 35 seconds and not after 26 minutes.

You could also run the first two at the same time, and take a small set of evals for every change, while the full set runs once every night. And the evals only have to run if a prompt, a model or the code around them has changed. A new sentence in the documentation doesn't need them.
:::

::: quiz
Q. Why do the quick checks come first?
+ Most mistakes are then found within a minute | Yes. And no expensive machine is busy with a change that is broken anyway.
- They are more important than the slow ones | The slow ones may be more important, but they cost more.
- The slow ones need their results | This may be so in some cases, but it isn't the reason.
Q. What is a canary release?
+ Only a small part of the users get the new version at first | Yes. If something goes wrong, only a few people notice.
- All users get the new version at night | If it is bad, all of them have a problem in the morning.
- The new version is only tested by colleagues | This is useful too, but it has another name.
Q. What does `terraform plan` do?
+ It shows what would be changed, without changing anything | Yes. Read it carefully before you go on.
- It carries out the changes | This is done by `apply`.
- It calculates the price of the servers | There are other tools for this.
Q. Why should the image have the number of the commit in its name?
+ So that you can say for every running container from which code it was made | Yes. With the name `latest` you would never know.
- Images need a long name | They work with any name.
- It makes the image smaller | The name has no influence on the size.
:::
