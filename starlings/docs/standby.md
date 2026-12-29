# A standby coordinator

The machine that runs `up` coordinates the cluster: it holds the members, the plan, the API and the web
UI. `up --standby` names the machines that go on in its place where it is lost, of a cluster of three
machines or more: one by its number (2 to N), several with commas between them, or `any`.

```sh
starlings up --model M --machines 3 --standby 2
starlings up --model M --machines 5 --standby 2,4
starlings up --model M --machines 5 --standby any
```

Nothing else changes in setting the cluster up: a standby joins as any other machine, and its `join`
says `STANDING BY to coordinate the cluster, at ADDRESS`. `cluster nodes` (`glyd cluster ls`) says each
machine's `duty`: `coordinator`, `standby`, or none.

One of them coordinates at a time. Where that one is lost too, the next goes on, as long as more than
half of the cluster's machines are left:

| machines | may be lost one after the other |
|---|---|
| 3 or 4 | 1 |
| 5 or 6 | 2 |
| 7 or 8 | 3 |

## What a standby holds

The coordinator gives a copy of itself to the machines the operator named and to no other, over the
cluster's authenticated channel, with a heartbeat's answer and only when the copy has changed:

- the cluster's certificate authority with its private key, and the coordinator's own identity;
- the members and revoked machines, what each may do, and the hashes of the API's tokens;
- the epoch and each machine's boot, the plan, and the record `up` keeps of the machines.

Open invitations are not copied: a machine that was invited but not approved is invited again.

A standby therefore holds the cluster's secrets, as the first machine does. Name only machines you trust
as much as the first one, and `any` only where that is true of all of them. The copy is in a file only
its account can read, in the state directory of its `join`.

More standbys may be named later: start `up` again with all of them. None can be left out again, since it
has the keys, and keeps them where the operator revokes it: a cluster without it is set up again with a
new `--state-dir`.

## When it goes on

Every machine asks the coordinator every 2 to 3 seconds. One that gets no answer asks the standbys, and
after 10 seconds without the coordinator it gives its word to one of them. A standby that has the word of
more than half of the cluster's machines goes on as the coordinator. So:

- a standby that cannot reach most machines never goes on, whatever it sees itself;
- a machine goes to the standby that has the most words, and to the first of those that have as many.
  Machines that chose differently, because one of them had not reached a standby yet, meet there;
- a machine's word is with one standby at a time. Another gets it only once the first has said that it
  no longer counts it, or can no longer do so. One that does not go on in 30 to 45 seconds, another time
  on each machine, is passed over for the next;
- a coordinator that has a standby places work only while most machines ask it. One that lost them
  says `HOLDING` and answers new requests 503 until they are back;
- two parts of a split network cannot each hold more than half of the machines, so at most one of them
  has a coordinator that places work.

It goes on under an epoch that no other standby ever uses, far above any the coordinator before it can
reach by starting again. A machine keeps the number it gave its word to on its disk and tells it to the
next standby, which has to go above it. The number also says which standby it is of: a machine whose
program starts again gives no other its word before that one can no longer count it. A machine that has
heard the new coordinator refuses every lower epoch from then on, so nothing the old one sends is taken.

A number comes with a proof that a machine with the cluster's keys gave it out, and counts for nothing
without one. So no other machine can raise the numbers, or stop a coordinator by naming a later one;
and it may carry a real one to a standby once in 30 seconds.

The machines may be back at the old coordinator by the time a standby goes on. It therefore plans nothing
before most of them follow it. Where they do not (within 30 seconds with one standby, 15 more for each
one past that), it stands by again, and the layers stay where they are.

The coordinator numbers what it gives its standbys, and tells every machine the newest that one of them
has confirmed. A standby with an older copy is given no word by a machine that knows of a newer one. A
machine that was revoked therefore does not come back with a takeover.

A machine that was revoked is told so when it asks a coordinator or a standby, and nothing else that it
says is read. A standby knows of it from the copy that has it: until that has arrived, the machine is
heard there as before.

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
answer goes on, after those tokens, at the machine that coordinates next: a standby, or the first one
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
other machines do, and becomes one of its standbys. It is planned with again under the same rule as any
machine that is back. Where the machine that went on is lost in its turn, it may coordinate again. The
machine that coordinates stays the one while most machines follow it: one that is back takes nothing
over.

Each machine keeps what it is, so after a stop of the whole cluster each is started with the
command it was started with first.

## Limits

- More than half of the machines must be left, however many of them stand by. Where they are not, or
  where every machine that holds a copy is lost, the cluster waits for one to come back.
- A cluster of two machines has no standby: with one lost, neither side is more than half.
- Where a standby is lost together with the coordinator, a word that a machine had given it just before
  cannot be asked back, and that machine is for another only once the word has ended with its time: a
  takeover may then take 40 seconds in a cluster of five.
- What the operator changes in the last seconds before the coordinator is lost may not have reached a
  standby yet. `cluster nodes` on the new one says what holds.
- Whoever has root access to the first machine or to a standby can act as the cluster's authority.
