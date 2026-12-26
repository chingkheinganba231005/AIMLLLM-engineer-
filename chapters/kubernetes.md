---
needs: docker
---
With Docker you can start a container on one computer. But what do you do when one computer isn't enough? You need twenty copies of your server on six machines. When a machine breaks down in the night, its containers must be started again somewhere else. When you have a new version, it should replace the old one without a single user noticing. You could do all this by hand if you never slept.

==Kubernetes== does it for you. It was built at Google and has been free since 2014. The name is Greek and means the person who steers a ship, which fits well to all the containers. People often write K8s, because there are eight letters between the K and the s.

## Say what you want, not what to do

The most important idea is easy to understand if you think of the heating in a room. You don't tell it "now heat for ten minutes". You set it to 21 degrees. The heating compares again and again how warm it is and how warm it should be, and it does something only when the two are different.

Kubernetes works in the same way. You write into a file what the world should look like, for example "there should be three copies of this server". A program compares this with what is really running, all the time. If only two are running, it starts a third one. If there are four, it stops one. This is called the ==desired state==.

::: fig cluster
Three machines and a wish. Tap on a pod to destroy it, or on a machine to switch it off, and watch what happens.
:::

## The most important words

A group of machines that is managed by Kubernetes is called a ==cluster==, and each of the machines is a node.

A ==pod== is the smallest thing that can be started. It usually contains one container. Pods come and go. They can be destroyed at any time, and each new one gets a new address. So you never rely on a single pod.

A ==deployment== is the wish from above. It says which image should run, in how many copies, and how a new version replaces the old one.

A ==service== is a fixed name with a fixed address in front of all these changing pods. It sends each request to one of the pods that are healthy at the moment. The other programs only have to know the name of the service.

An ingress, or gateway, is the front door through which requests from the internet come in. It looks at the address and decides which service should get the request.

You describe these things in files in the format YAML.

```yaml name:predictor.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: predictor
spec:
  replicas: 3
  selector:
    matchLabels: {app: predictor}
  template:
    metadata:
      labels: {app: predictor}
    spec:
      containers:
        - name: api
          image: registry.example.org/predictor:1.0
          ports: [{containerPort: 8000}]
          resources:
            requests: {cpu: 500m, memory: 1Gi}
            limits: {memory: 2Gi}
          readinessProbe:
            httpGet: {path: /health, port: 8000}
---
apiVersion: v1
kind: Service
metadata:
  name: predictor
spec:
  selector: {app: predictor}
  ports: [{port: 80, targetPort: 8000}]
```

It looks long, but you now know most of the words. The labels connect the parts. The service sends requests to all pods that carry the label `app: predictor`. With one command you hand the file over, and with a few others you look at what is happening.

```sh
kubectl apply -f predictor.yaml      # this is what I want
kubectl get pods                     # what is running?
kubectl describe pod predictor-7d9c  # why doesn't this one start?
kubectl logs -f predictor-7d9c       # what does it print?
```

## How much space does it need?

Kubernetes has to decide on which machine a pod should run. To do this, it must know how much the pod needs. This is written under `requests`. The value `500m` means 500 thousandths of a processor core, so half a core. Kubernetes looks for a machine that has so much left.

Under `limits` you write the most that a pod may use. If it uses more memory than this, it is stopped at once. In the list of the pods you then see the word `OOMKilled`, which means that it was out of memory. It is one of the most common problems with models, because people forget how much memory the model takes.

For a graphics card you write `nvidia.com/gpu: 1` under the limits. A card is normally given to one pod only, and it is the most expensive thing in the cluster, so check whether it is really busy.

## Is it alive, and is it ready?

A container can be running and still be useless, for example because it is loading a model with 20 GB. So Kubernetes asks each pod regularly how it is. These questions are called ==probes==.

The readiness probe asks: "Can you take requests now?" As long as the answer is no, the service sends nothing to this pod. The liveness probe asks: "Are you still alive?" If the answer is no several times in a row, the pod is restarted. For a server that needs minutes to load its model, there is also a startup probe, which gives it enough time in the beginning. If you forget this one, Kubernetes may kill your pod again and again before it has finished loading.

## A new version without a break

When you change the image from 1.0 to 1.1 and apply the file again, Kubernetes starts a pod with the new version, waits until it is ready, and only then stops an old one. Then comes the next. This is called a ==rolling update==. If the new version never gets ready, the update stops, and the old pods go on working. And if you notice an hour later that the new version is bad, one command brings back the old one.

```sh
kubectl set image deployment/predictor api=registry.example.org/predictor:1.1
kubectl rollout status deployment/predictor
kubectl rollout undo deployment/predictor
```

## More pods when they are needed

In the evening ten times as many people may use your service as in the morning. A ==horizontal pod autoscaler== watches a number, such as how busy the processors are, and changes the number of copies between a lower and an upper limit. For models on graphics cards, the load of the processor says little. There you take the number of requests that are waiting.

Adding a pod is quick, but if no machine has any space left, a new machine has to be started, and this takes minutes. Loading a large model takes some more. So don't let the number go down to the absolute minimum when you know that many people will come at eight o'clock.

## Do you need it?

Kubernetes is a large tool, and running a cluster is a job for several people. It makes sense when you have many services, many machines, or a company that already uses it. For a single model, a simpler service from a cloud provider is often enough. You give it your image, and it does the rest. We look at such services in [[cloud]].

But you should understand the ideas, because you will meet them everywhere. Many companies run their models on Kubernetes, and tools such as Kubeflow, Ray and KServe build on it.

::: try
A pod of your new service is restarted every 90 seconds, and it never becomes ready. The log shows only "loading model ...". What are the two most likely reasons, and how do you find out which one it is?
---
The first possibility is a liveness probe without a startup probe. The model needs longer to load than Kubernetes is willing to wait, so the pod is killed in the middle and starts again.

The second one is the memory. While loading, the program goes over its limit and is stopped.

The command `kubectl describe pod` tells you which one it is. In the first case you find the message "Liveness probe failed", and in the second one the reason `OOMKilled`. The remedy for the first is a startup probe with enough time, and for the second a higher limit or a smaller model.
:::

::: quiz
Q. You have asked for three copies, and one machine breaks down with one of them. What happens?
+ Kubernetes starts a new copy on another machine | Yes. It sees that there are only two, and the wish says three.
- You get a message and have to start it yourself | This is just what you don't have to do any more.
- The other two copies stop as well | They go on working and take over the requests.
Q. Why do we need a service in front of the pods?
+ Pods come and go and change their addresses, but the name of the service stays the same | Yes. It also spreads the requests over the healthy pods.
- It makes the pods faster | It only passes the requests on.
- It stores the data of the pods | Data belongs into volumes or databases.
Q. A pod shows the status `OOMKilled`. What does it mean?
+ It used more memory than its limit allows | Yes. OOM stands for "out of memory".
- The image couldn't be found | This would be shown as `ImagePullBackOff`.
- Somebody has stopped it by hand | Then you wouldn't see this word.
Q. What does the readiness probe decide?
+ Whether the pod gets any requests | Yes. A pod that is still loading its model gets none.
- Whether the pod is restarted | This is decided by the liveness probe.
- On which machine the pod runs | This depends on how much space it asks for.
:::
