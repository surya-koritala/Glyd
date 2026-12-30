# A cluster in Docker

`glyd cluster`, one model over the GPUs of several machines, also starts from the [published image](install.md#docker). It is an experiment, for
trying out and not for serving users yet; what it does is in [Several GPUs and Starlings](multi-gpu.md). This page is for Linux machines with
NVIDIA GPUs, Docker and the NVIDIA Container Toolkit, on one local network. Name the same release on every machine
(`ghcr.io/surya-koritala/glyd:X.Y.Z`): a cluster runs one.

The commands on this page have been run between two containers on one computer, each with a Docker and a network of its own, with a small test
model and an image made from the source. They have not been run on two computers yet, nor with the published image.

## Start it

On the first machine:

```bash
docker run -it --rm --init --name glyd-cluster --gpus all --network host -v glyd-cache:/home/glyd/.cache \
  ghcr.io/surya-koritala/glyd:X.Y.Z cluster --state-dir /home/glyd/.cache/cluster up --model MODEL --machines 2
```

On the second:

```bash
docker run -it --rm --init --name glyd-cluster --gpus all --network host -v glyd-cache:/home/glyd/.cache \
  ghcr.io/surya-koritala/glyd:X.Y.Z cluster --state-dir /home/glyd/.cache/cluster join
```

`MODEL` is one that none of the machines' GPUs holds alone; for any other, `up` says that `glyd serve` runs it. `join` finds the first machine: press
Enter to ask it to let this one in. Both screens then show the same four check words. Say yes on both only where they are the same. The second machine then uses its own copy of the
model, or asks to take the first one's. The first machine says READY once every part is loaded.

What each part of the command is for:

- `-it`: both ask questions, so both need a terminal.
- `--network host`: the machines reach each other at their own addresses and find each other by multicast. In Docker's own network the
  container has an address that no other machine reaches, and publishing ports (`-p`) does not change what it tells the others.
- `-v glyd-cache:/home/glyd/.cache`: the volume. It holds the models and, with the next one, the cluster.
- `--state-dir /home/glyd/.cache/cluster`: where the machine's keys, the plan and the approvals are. Without it they are in the container and go
  with it, and the machine has to be let in again.
- `--init`: passes the signal on that stops the container, and ends what a program leaves behind.

## Ports

With `--network host` nothing is published, and the machine's firewall has to let the other machines in. For two machines with up to 16 requests
at once:

| Port | On | From |
|---|---|---|
| UDP 5353 (multicast) and TCP 9743 | the first machine, while it waits for others | the machines that join |
| TCP 9741-9742 | the first machine | every other machine |
| TCP 9841-9856 | the first machine | the last machine |
| TCP 9770 and 9857-9872 | the second machine | the first machine |

`up` and `join` print the ports of the machines at hand, for three and more too, and `up` tries every path before it says READY. Where multicast
does not pass, `join --at ADDRESS` needs none; `ADDRESS` is on the first machine's screen. The ports of further models are in
[A cluster's API](cluster.md#more-models-on-the-same-machines).

## Use it

The page and the API listen on the machine's own 127.0.0.1, which with `--network host` is the computer's and not the container's: open the link
that `up` prints, or ask the API there. Its key is in a file on the first machine's volume:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:9750/v1
export OPENAI_API_KEY=$(docker exec glyd-cluster cat /home/glyd/.cache/cluster/coordinator/api-key)
curl $OPENAI_BASE_URL/chat/completions -H "Authorization: Bearer $OPENAI_API_KEY" -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Name three rivers."}]}'
```

Every machine of the cluster answers so at its own address, with the same key. The file is on the first machine alone, so on another one set
`OPENAI_API_KEY` to that key yourself. The other commands of [A cluster's API](cluster.md) run in the
container, with the same `--state-dir`:

```bash
docker exec glyd-cluster glyd cluster --state-dir /home/glyd/.cache/cluster status
```

## Stop it and start it again

Ctrl-C, or `docker stop -t 30 glyd-cluster`, ends the machine's part. The same command on each machine starts the same cluster again from the
volume: it asks once whether to, and nobody is let in anew. A machine may have another address by then
([what happens](multi-gpu.md#starlings-one-model-across-machines)).

The volume holds the machine's private keys, so treat it as you treat any private key. `docker volume rm glyd-cache` removes them, and the models
with them; before that, `glyd cluster leave` in the container of a machine that joined takes it out of the cluster.
