# A standby coordinator

The machine that runs `up` coordinates the cluster: it holds the members, the plan, the API and the web
UI. `up --standby K` names machine K (2 to N, of a cluster of three machines or more) to go on in its
place where it is lost.

```sh
starlings up --model M --machines 3 --standby 2
```

Nothing else changes in setting the cluster up: machine K joins as any other, and its `join` says
`STANDING BY to coordinate the cluster, at ADDRESS`. `cluster nodes` (`glyd cluster ls`) says each
machine's `duty`: `coordinator`, `standby`, or none.

## What the standby holds

The coordinator gives a copy of itself to the machine the operator named and to no other, over the
cluster's authenticated channel, with a heartbeat's answer and only when the copy has changed:

- the cluster's certificate authority with its private key, and the coordinator's own identity;
- the members and revoked machines, what each may do, and the hashes of the API's tokens;
- the epoch and each machine's boot, the plan, and the record `up` keeps of the machines.

Open invitations are not copied: a machine that was invited but not approved is invited again.

The standby therefore holds the cluster's secrets, as the first machine does. Name a machine you trust
as much as the first one. The copy is in a file only its account can read, in the state directory of its
`join`. A standby cannot be changed later: a cluster with another one is set up again with a new
`--state-dir`.

## When it goes on

Every machine asks the coordinator every 2 to 3 seconds. One that gets no answer asks the standby next,
which counts it. The standby goes on as the coordinator once more than half of the cluster's machines
have asked it, and not the coordinator, for 10 seconds. So:

- a standby that cannot reach most machines never goes on, whatever it sees itself;
- a coordinator that has a standby places work only while most machines ask it. One that lost them
  says `HOLDING` and answers new requests 503 until they are back;
- both halves of a split network cannot hold more than half of the machines, so at most one of the two
  places work.

It goes on under an epoch far above any the coordinator before it can reach by starting again. A machine
that has heard it refuses every lower epoch from then on, so nothing the old coordinator sends is taken.

The standby then plans the cluster again over the machines that answer it, as
[a lost machine](daemon-pipeline.md#a-machine-lost-and-one-that-is-back) is planned without, and serves
the API on its own `127.0.0.1:9750` with the same tokens. The web UI has a new link. The machines need
not be started again.

On three machines with one 24 GB GPU each, the standby coordinated 13.5 seconds after the first machine
was killed. The model was planned over the two machines left and loaded again after 141 seconds, and gave
the same text for the same prompt ([the record](../benchmarks/2026-12-21-standby-takeover/README.md)).

## Any machine takes a request

Each machine of a cluster over several machines answers the API at its own
`127.0.0.1:9750`, whether it coordinates or not: `join` says so. One that does not coordinate passes
the request to the one that does, over the cluster's authenticated channel, and the answer back as it
is made. A client therefore asks its own machine, with the cluster's token, and changes nothing where
another machine goes on in the first one's place. While none coordinates it is told 503 with
`Retry-After`.

The machine asked decides nothing: the coordinator checks the token, as for its own clients. The web
UI is on the coordinator alone.

## An answer whose coordinator is lost

The machine asked keeps the request and the tokens its client has. Where the coordinator is lost before
the answer's end, the client's connection stays open and says `: waiting` every 10 seconds, and the
answer goes on, after those tokens, at the machine that coordinates next: the standby, or the first one
where only its process ended and `up` started it again. The client gets one answer, with one id, each
piece once and one usage. An answer of which the client has nothing yet, and one that does not stream,
is asked for again from its start.

It waits up to 300 seconds, and a request is asked for again twice at most: one that itself stops a
coordinator would stop each it reaches. After that the stream ends with an error, or, where the client
has nothing yet, with 503.

## What ends

What ends with the first machine: the answers to clients that asked it directly, at its own address,
since their connections were to it. A client asks again, at any machine that is left.

## When the first machine is back

Its `up`, started again with the same `--state-dir`, starts as the coordinator it was. The machines do
not ask it, or refuse its epoch, so it places nothing. It finds the one that went on, follows it as the
other machines do, and becomes its standby. It is planned with again under the same rule as any machine
that is back. Where the machine that went on is lost in its turn, it coordinates again.

Each machine keeps which of the two it is, so after a stop of the whole cluster each is started with the
command it was started with first.

## Limits

- One standby; it is not consensus among many. Where the coordinator and the standby are both lost, the
  cluster waits for one of them.
- A cluster of two machines has none: with one lost, neither side is more than half.
- A machine with root access to either of the two can act as the cluster's authority, as before.
