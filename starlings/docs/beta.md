# Starlings beta

Starlings runs one model across two GPUs: two cards in one machine, or two machines on one LAN.
Each GPU holds a contiguous range of the model's layers. A request's tokens cross between them
once per step. The answers are the same tokens the whole model gives on one card.

This beta runs Glyd's Qwen3.5-family models (for example `glyd/Qwen3.8-27B-linnet`, 18.7 GB) on
NVIDIA GPUs under Linux.

## What you need

- Linux x86_64 with glibc 2.28 or newer (Ubuntu 20.04 or newer, Debian 11, RHEL 8) and an NVIDIA
  driver for CUDA 13 (driver 580 or newer; `nvidia-smi` must work).
- For two machines: both on one LAN with private addresses (10.x, 172.16-31.x, 192.168.x), and room
  for the model on both disks. The first machine takes TCP 9741-9743 and one port a session from
  9841 from the second; the second takes 9770 and one a session from 9857 from the first (`up` prints
  them; with `--sessions 1` or `2` they are 9761-9762 and 9771-9772).
- About half the model's size free on each GPU (the 27B: about 10 GB each), plus 1 GiB.

## Install

    tar xzf starlings-VERSION-linux-x86_64-cuda13.tar.gz
    starlings-VERSION-linux-x86_64-cuda13/install.sh

No root is needed. The command goes in `~/.local/bin/starlings`, and its files go in
`~/.local/lib/starlings`. `install.sh --uninstall` removes both; your state and downloaded models
stay.

## One machine

    starlings up --model glyd/Qwen3.8-27B-linnet

The model downloads into the Hugging Face cache the first time; `up` asks before it downloads. It
then:
1. shows the engine, the model and where each half goes, and asks you to confirm;
2. starts everything;
3. prints a link to the web UI and the API's address.

With two GPUs, each takes a half. With one GPU, both halves go on it. That proves the setup, but
it is slower than running the model whole. Ctrl-C stops everything.

## Two machines

On the first machine:

    starlings up --model glyd/Qwen3.8-27B-linnet --machines 2

It says to start `join` on the second machine:

    starlings join

1. The second machine looks for the first one on its networks and lists what it finds: press Enter
   to ask it (or type the number of one of several). Where the network passes no multicast, start
   it with `--at` and the address the first machine shows.
2. Both screens show the same four **check words**. Compare them, then answer y on both. Other
   words mean that something stands between the two machines: answer n.
3. The second machine uses its own copy of the model where the Hugging Face cache has the same
   files, else it asks whether to take them from the first machine (`--model` names a copy). It
   shows which layers it will take; answer y.
4. Both machines load their halves and print READY. Open the link the first machine printed.

The first machine is announced only while it waits for others, with the cluster's name (its own
name, or `--cluster NAME`), its release and its address; `--no-announce` announces nothing. It
hears those that ask on TCP 9743, and closes that once all are there.

## Two machines, with codes carried by hand

On a network that lets the two machines reach each other on the ports below but not find each
other, or where nothing is to be announced, press Enter on the first machine: it prints a **join
code** and a **cluster check**. A join code is good for five minutes from then. A machine given
`--model` reads its files first (minutes for a large release): make the code once it asks. A
machine started again with the same files and state directory reads only the files that changed.

How a file is known unchanged without reading it: each machine keeps, in its private state
directory, every file's digest with its device, inode, length and modification and change times
in nanoseconds, read from the open file, and only on a local Linux filesystem known to keep fine
change times (ext4, XFS, Btrfs, ZFS, F2FS; not tmpfs) and for a file nobody else can write (owned
by this account or root, not writable by group or others, in a directory of which the same holds). A write sets the change time to the clock's,
and no user tool sets it back, so a file written since is read again, even with its modification
time put back. Files that their group or others may write (an Ubuntu login's umask 002 makes every
file it writes so) are read in full at every check; `up` and `join` say so once, naming the folder,
what each start reads again for them, and a `chmod g-w,o-w --` naming exactly the files and
folders that may be written (at most six, each quoted), which lets them be read once. No command is
given where a path cannot be named safely: the root folder, a home folder, a folder holding the
model's, one not this account's, or a path with a newline.
Glyd's own downloads take the group's and others' write away from the files and folders they make
(no right is added: a umask of 077 or 027 stays as it was); the modes of other files are never
changed. A file changed less than two seconds before it was read is not kept; on any other
filesystem, on macOS and on Windows every file is read every time. After a stage's engine has
loaded, the same open files' stamps are compared again, and any difference reads every file.
What this does not prove: that nobody with control of that machine's disk or clock (root, or the
disk itself) changed a file and its change time; nor that a program of the same account that holds
a file mapped for writing while the cluster starts did not change it unseen (such a program could
change the engine itself too, so it is outside what this check is for). `--verify-files` on `up` or `join` reads every
file in full at every check.

1. Paste the join code on the second machine, where `join` asks. That machine shows the cluster
   check; it must be the same as the first machine's. It shows which layers it will take; answer
   y.
2. It prints an **approval code** and an **approval check**. Paste the code on the first
   machine, then type the check there when it asks.
3. Both machines load their halves and print READY. Open the link the first machine printed.

The check words and the checks are how you know the two machines are talking to each other and not
to something in between. Don't approve one you didn't read off the other machine's screen.

If either machine has more than one network address, add `--host LAN_ADDRESS`. To start again
later with the same setup, run the same command; it verifies the checkpoint files, asks once
and reuses the enrollment and split. Changed model files, workload or selected GPU count
require a new `--state-dir`. Older saved setups without file identities also need a new state
directory. Cached Hub revisions are reused without a new fetch.

## Using it

- **Web UI:** the cluster (which GPU has which layers, memory, state), chat, and the last 50
  requests. Under each answer it shows the tokens, tok/s, the time to first text, each GPU's
  engine time, and the time spent between them.
- **API:** `http://127.0.0.1:9750/v1/chat/completions` on the first machine, OpenAI-style chat
  completions (stream or not). Send `temperature`, `top_p` and `seed`. The bearer token is in the
  file `up` prints and lasts one hour; the UI has its own.

Both listen on loopback only. To use them from another machine, tunnel with
`ssh -L 9751:127.0.0.1:9751`.

## What it measured

Qwen3.8-27B linnet on two RTX 4090s (24 GB) in one data center (0.5 ms apart), 256 tokens, greedy:

| | tok/s |
| --- | --- |
| whole model on one 4090 | 46.0 |
| two machines | 43.5 |
| two machines, drafting on (the default) | 52-54 |
| two requests at once (`--sessions 2`) | about 50 each |

Each answer was the whole model's, word for word. From empty state to READY took 25 s with the
model already on disk. On a home LAN or Wi-Fi each token waits one round trip between the
machines, so a slower link means fewer tok/s; drafting hides part of it.
That startup measurement predates checkpoint-content verification; current startup cost
still needs to be measured.

## Limits

- **Hardware:** two GPUs, two machines at most, NVIDIA only, Linux only, the Qwen3.5 family only.
- **Context:** 4096 tokens by default (`--ctx`), and at most 1024 tokens in an answer.
- **Concurrency:** as many requests at once as fit on the GPUs, up to 8, or as `--sessions` says
  (1 to 16). The first machine decides; the second takes the number from the plan.
- **Network:** fixed ports (9741-9743, 9750-9751, 9760, 9770, and one a session from 9841 and from
  9857), and private addresses only. Machines on
  public addresses need a private network (a VPN) first.
- **Failures:** if a stage's engine dies, `up` and `join` restart that stage; a request in
  flight then fails. If a machine goes away, its requests fail within a minute.
- **Shared machines:** another user on the same machine can hold all 4 local API connections.
- **Integrity:** the download has checksums but is not signed yet. Checkpoint contents, including
  weights, configuration and tokenizer, are verified at approval and stage load. Startup must
  read those files; its cost on large checkpoints remains to be measured.

## Reporting a problem

Send what you ran, what it printed, and:

    starlings cluster diagnostics --state-dir ~/.local/state/starlings/coordinator > diagnostics.json

On the second machine, use `--state-dir ~/.local/state/starlings/stage`. The bundle is redacted
and has no prompts or keys. Each daemon's log is `daemon.log` in its state directory. The first
machine's coordinator log holds the UI's secret link, so don't send that file.
