---
needs: async-and-profiling
---
Hardly any program lives alone today. Your phone asks a server for the weather, a training program sends numbers from one graphics card to another, and a chat window talks to a language model on the other side of the world. All of this happens over networks. You don't need to know how cables work, but you should have a clear picture of what happens when one computer sends something to another. When something doesn't work, that picture tells you where to look.

## Letters and addresses

The network works a lot like the post. If you want to send something, you need the address of the receiver, you put your message into an envelope, and you hand it over to somebody who knows the way.

Every computer on the internet has an address, which is called its ==IP address==. It looks like `142.250.66.78`. People are bad at remembering such numbers, so we use names like `www.example.com`. There is a service that works like a phone book and tells your computer which number belongs to a name. It is called ==DNS==, the domain name system.

One computer runs many programs, so the address of the machine isn't enough. You also have to say which program the message is for. This is done with a ==port==, which is a number between 0 and 65535. You can think of the machine as a large house and of the port as the number of the flat. By agreement, websites listen on port 443, SSH listens on port 22, and the database Postgres listens on port 5432. When you write `localhost:8888`, you are talking to a program on your own machine that listens on port 8888. The name `localhost` always means "this computer".

## Cutting the message into pieces

A long message isn't sent in one piece. It is cut into small ==packets== of about 1500 bytes. Each packet carries the address of the receiver, and each may take a different way through the network. Some arrive late, some arrive in the wrong order, and a few get lost.

Somebody has to deal with that, and there are two sets of rules for it. With ==TCP==, the receiver confirms what has arrived, the sender repeats what got lost, and everything is put back into the right order. You get exactly what was sent, but it takes a little more time. With ==UDP==, the packets are sent and nobody checks. It is used for video calls and games, where a lost piece of sound doesn't matter and waiting for it would be worse. Nearly everything that you will build uses TCP.

## What happens when you open a page

This is a favourite question in interviews. Somebody asks what happens after you type an address into the browser and press Enter. Step through it once, and you will be able to answer.

::: fig request
From pressing Enter to seeing the page. Every arrow has to travel all the way to the other machine.
:::

The language that browsers and servers speak with each other is called ==HTTP==. A request says what you want, and a response brings it. Both are mostly plain text, so you can read them.

```text
GET /weather?city=Imphal HTTP/1.1
Host: api.example.com
Accept: application/json
```

```text
HTTP/1.1 200 OK
Content-Type: application/json

{"city": "Imphal", "temperature": 19}
```

The number 200 is a status code, and it means that everything went well. You surely know 404, which means that there is nothing at this address. We will go through them in [[web-services]], where you build a service of your own.

If you add an S and write HTTPS, everything is encrypted first. People on the way can see which server you are talking to, but they can't read what you say or change it. The server also has to prove who it is, with a certificate that was signed by a company that browsers trust.

## Two kinds of slow

When people say that a connection is slow, they may mean two different things, and it is worth keeping them apart. ==Latency== is the time that passes until the first piece arrives. ==Bandwidth== is the amount of data that can come through per second.

Imagine that you send a truck full of hard disks from one city to another. The bandwidth is enormous, because the truck carries a huge amount of data. The latency is terrible, because you wait a day until the first byte arrives. A phone call is the opposite. You are heard at once, but only a little information gets through.

$$\text{time} \approx \text{latency} + \frac{\text{size}}{\text{bandwidth}}$$

::: fig pipe
The time for one message. For small messages the latency decides, and for large ones the bandwidth.
:::

You can buy more bandwidth. Latency has a limit that nobody can buy away, because nothing travels faster than light. From Hong Kong to New York and back is about 26,000 kilometres, and light in a glass fibre needs roughly 130 milliseconds for that. In practice it is more than 200.

There is a practical lesson in this. If a program sends a thousand small questions, one after another, to a server that is 200 milliseconds away, it will spend 200 seconds waiting. If it puts all of them into one message, it needs a fraction of a second. Send few large messages in place of many small ones. You will see the same rule again in [[gpus-talking]], where the computers are only a metre apart, and it is just as true there.

## When it doesn't work

Here are the messages that you will meet most often, and what they usually mean.

| Message | What it tells you |
|---|---|
| could not resolve host | the name is unknown, so check the spelling or the DNS |
| connection refused | the machine is there, but no program is listening on this port |
| connection timed out | nobody answers at all, and often a firewall is in the way |
| certificate error | the server could not prove who it is, or your clock is wrong |
| 404 not found | you reached the server, but this path doesn't exist |
| 500 internal server error | your request arrived, and then the program on the server broke |

A ==firewall== is a guard that decides which connections may pass. In a company or in the cloud, all ports are normally closed, and somebody has to open the ones that are needed. If your service works on the machine itself but nobody can reach it from outside, the firewall is the first thing to check.

The second thing to check is the address your program listens on. A program that listens on `127.0.0.1` can only be reached from the same machine. To be reachable from outside, it has to listen on `0.0.0.0`, which means "all addresses of this machine". Everybody who works with containers runs into this one day.

From the terminal you can test the way step by step. `ping example.com` asks whether the machine answers, `nslookup example.com` asks the phone book, and `curl -v https://example.com` makes a request and shows you everything that is said.

This is the end of the first part. You can write programs, keep them in order, test them, and judge how fast they are, and you know roughly what the machine and the network are doing. The next part is about the maths that you need before we can teach a machine anything.

::: quiz
Q. What is a port for?
+ It says which program on the machine the message is meant for | Yes. The IP address finds the machine, and the port finds the program.
- It is the place where the network cable is plugged in | The word is used for that as well, but here it is a number between 0 and 65535.
- It is a second address for the case that the first one fails | The port and the address belong together, and you always need both.
Q. You get "connection refused". What is the most likely reason?
+ The program on the other side isn't running, or it listens on another port | Yes. The machine answered, but nobody was at that port.
- The name of the machine is spelled wrong | Then the name could not be found, and the message would say that it could not resolve the host.
- The answer was too large to send | You never got as far as an answer.
Q. A server is far away and has a very high bandwidth. Which job suffers most?
+ Sending a thousand small messages, one after another | Yes. Each one has to wait for the long way there and back, and the bandwidth is of no help.
- Sending one very large file | The latency is paid only once here, and the high bandwidth does the rest.
- Sending a thousand small messages in one packet | This is the cure for the problem, because you pay for the long way only once.
Q. What does TCP do that UDP doesn't?
+ It makes sure that everything arrives, and in the right order | Yes. Lost packets are sent again.
- It encrypts the message | Encryption is added on top, for example by HTTPS. TCP alone doesn't hide anything.
- It finds the address that belongs to a name | That is the job of DNS.
:::
