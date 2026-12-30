#!/usr/bin/env python3
"""A cluster of two or more machines on this one computer, each `glyd cluster` a process of its own on its own port of the loopback, for a check to talk to; ended with the
check. It needs Python alone. `glyd` is built with the cluster's test ports (`cargo build --features engine,starlings-cli/test-backend`); the stages are `--engine PROGRAM`: the
development stand-in (`starlings` built with `test-backend`), which needs no GPU, or, left out, glyd's own, all on this computer's one GPU: each machine then says it has so
little of the GPU free that the planner puts a part of the model on each.

    glyd-engine logitsmodel qwen35 MODEL --servable
    python3 tests/clients/cluster_up.py --glyd GLYD --engine STARLINGS --model MODEL [--machines 2] -- \\
        python3 tests/clients/cluster_check.py --key-file {key} --letters {letters} {urls}

`{key}`, `{urls}`, `{url1}` (the first machine's), `{url2}`..., `{letters}`, `{states}` (each machine's directory), `{pages}` (the address of each machine's page) and `{glyd}`
in the command are filled in. `--fault forget` plants one: each run that goes on with a reply has lost the reply's last token; `--fault key-ends` another: the API's key, good
for half a minute at a time here, is not renewed. `--lose` ends the last machine once the command is done, and runs it again with `--lost`. The command's exit status is this
program's; 97 where that is 0 and a run was lost although every machine was there.
"""
import argparse
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

p = argparse.ArgumentParser()
p.add_argument("--glyd", required=True)
p.add_argument("--engine", help="the program of the stages; glyd's own where it is left out")
p.add_argument("--model", required=True, help="a directory `logitsmodel ... --servable` made")
p.add_argument("--machines", type=int, default=2)
p.add_argument("--ctx", type=int, default=4096)
p.add_argument("--drafts", type=int, default=0)
p.add_argument("--sessions", type=int, help="the requests the cluster runs at once; its own choice where it is left out")
p.add_argument("--fault", choices=["forget", "key-ends"])
p.add_argument("--lose", action="store_true")
p.add_argument("--wait", type=int, default=180, help="the seconds until the cluster must serve")
p.add_argument("command", nargs="+")
args = p.parse_args()
FIRST, COUNT = 0, 0
NAMED = "tiny/model" if args.engine else "tiny/model:penguin"


def ports():
    """A base whose ports nobody listens on, as far as a cluster of so many machines goes past it (a machine's 16 for the rows of its requests are from 100 on). It is
    below those the system gives to connections that ask for none, which could take one of them at any time."""
    span = 100 + 16 * args.machines
    for base in range(20011 + os.getpid() % 40 * 240, 32000, 240):
        held = []
        try:
            for n in range(span):
                s = socket.socket()
                held.append(s)
                s.bind(("127.0.0.1", base + n))
            return base
        except OSError:
            continue
        finally:
            for s in held:
                s.close()
    sys.exit("no ports")


def letters(model):
    """The ids of a run of small letters in the model's tokenizer, a character each."""
    with open(os.path.join(model, "tokenizer.json")) as f:
        vocab = json.load(f)["model"]["vocab"]
    first = vocab["a"]
    count = next(n for n in range(1, 27) if n == 26 or vocab.get(chr(ord("a") + n)) != first + n)
    return first, count


def cut(model, machines):
    """The free memory (MiB) each machine says it has, at which the engine's planner cuts the model in as many parts."""
    def plan(frees):
        gpu = {"name": "NVIDIA L4", "vendor": "nvidia", "cc": [8, 9], "total_gib": 24.0, "cublas": True}
        with open(os.path.join(root, "machine.json"), "w") as f:
            json.dump({"name": "search", "peer": False, "ram_free_gib": 16.0, "gpus": [{**gpu, "free_gib": free / 1024} for free in frees]}, f)
        r = subprocess.run(
            [args.glyd, "fit", f"{model}:penguin", "--machine", f.name, "--json", "--context", str(args.ctx), "--users", "1"],
            capture_output=True, env={**os.environ, "GLYD_NO_PROBE": "1"}, check=False,
        )
        return json.loads(r.stdout) if r.returncode == 0 else None

    def staged(frees):
        spread = (plan(frees) or {}).get("spread") or {}
        cuts = spread.get("cuts") or []
        return spread.get("devices") == list(range(machines)) and len(cuts) == machines - 1 and 0 < cuts[0] and cuts == sorted(set(cuts))

    low, whole = 256, 65536
    while whole - low > 1:
        middle = (low + whole) // 2
        low, whole = (low, middle) if plan([middle]) else (middle, whole)
    for less in range(1, 256):
        for frees in ([whole - 2 * less] * machines, [whole - 2 * less] * (machines - 1) + [whole - 1]):
            if staged(frees):
                return frees
    sys.exit("no sizes at which the engine puts a part of this model on each machine")


root = tempfile.mkdtemp(prefix="glyd-cluster-")
os.chmod(root, 0o700)
name = "models--tiny--model"
revision = "a" * 40
snapshot = os.path.join(root, "hub", name, "snapshots", revision)
shutil.copytree(args.model, snapshot)
os.makedirs(os.path.join(root, "hub", name, "refs"))
with open(os.path.join(root, "hub", name, "refs", "main"), "w") as f:
    f.write(revision)
# (the account's secret, by which the API proves whose it is, is made here and not in the account of who runs this)
state = {"XDG_STATE_HOME": os.path.join(root, "state")}
env = {**os.environ, **state, "HF_HUB_CACHE": os.path.join(root, "hub"), "HF_HUB_OFFLINE": "1"}
if args.engine:
    FIRST, COUNT = letters(args.model)
    with open(os.path.join(snapshot, "fixture-letters"), "w") as f:
        f.write(f"{FIRST} {COUNT}\n")
frees = [16384] * args.machines if args.engine else cut(args.model, args.machines)
for k, free in enumerate(frees):
    # (what each machine reads of its GPU, in the place of the driver's own program)
    os.mkdir(os.path.join(root, f"gpu{k + 1}"))
    driver = os.path.join(root, f"gpu{k + 1}", "nvidia-smi")
    with open(driver, "w") as f:
        f.write(
            f"#!/bin/sh\ncase \"$1\" in\n  *utilization.gpu*) echo 'NVIDIA L4, 24576, {free}, {30 + k}, 41, 22.70';;\n"
            f"  *) echo 'NVIDIA L4, 8.9, 24576, {free}, 580.0';;\nesac\n"
        )
    os.chmod(driver, 0o755)
# (a key that is good for half a minute at a time: every check that lasts longer needs it renewed)
env["STARLINGS_TEST_KEY_SECONDS"] = "30"
if args.fault == "forget":
    env["STARLINGS_TEST_FORGETS"] = "1"
if args.fault == "key-ends":
    env["STARLINGS_TEST_KEY_ENDS"] = "1"
base = ports()
env["STARLINGS_TEST_PORT_BASE"] = str(base)
# (the command's own environment, in which `glyd cluster status` finds this cluster's ports)
told = {**os.environ, **state, "STARLINGS_TEST_PORT_BASE": str(base)}
running = []


def start(k, words, front=None):
    who = f"machine{k}"
    own = {**env, "STARLINGS_TEST_NAME": who, "PATH": os.path.join(root, f"gpu{k}") + os.pathsep + env["PATH"], **({"STARLINGS_TEST_FRONT_PORT": str(front)} if front else {})}
    log = os.path.join(root, f"{who}.log")
    engine = ["--engine", args.engine] if args.engine else []
    with open(log, "w") as out:
        c = subprocess.Popen(
            [args.glyd, "cluster", "--state-dir", os.path.join(root, who), *words, *engine, "--host", "127.0.0.1", "--responses-store", "64", "--yes"],
            stdin=subprocess.PIPE, stdout=out, stderr=out, env=own, text=True,
        )
    running.append(c)
    return c, log


def read(path):
    with open(path) as f:
        return f.read()


def until(what, look, seconds=args.wait):
    end = time.time() + seconds
    while time.time() < end:
        found = look()
        if found:
            return found
        dead = [c for c in running if c.poll() is not None]
        if dead:
            break
        time.sleep(0.1)
    raise RuntimeError(f"{what}: not within {seconds} s, or a machine ended")


def lost():
    """The runs whose machines did not get a connection to each other. A machine's API asks again for a run that was lost, so its client sees no more than a pause."""
    found = [os.path.join(where, f) for where, _, files in os.walk(root) for f in files if f.endswith(".log")]
    return sum(read(path).count("PIPELINE_STEP_FAILED step=connect") for path in found)


def logs():
    for where, _, files in sorted(os.walk(root)):
        for f in sorted(files):
            if f.endswith(".log"):
                text = read(os.path.join(where, f))
                print(f"== {os.path.relpath(os.path.join(where, f), root)}\n{text[-6000:]}", file=sys.stderr)


status = 99
sessions = ["--sessions", str(args.sessions)] if args.sessions else []
try:
    # (not announced: a cluster of a check is not to be seen on the network, and a machine of it asks at this address alone)
    first, first_log = start(1, ["up", "--model", NAMED, "--machines", str(args.machines), "--ctx", str(args.ctx), "--drafts", str(args.drafts), "--no-announce", *sessions])
    until("the first machine hears others", lambda: "this machine hears those that ask" in read(first_log))
    fronts = {}
    for k in reversed(range(1, args.machines)):  # (each is given the last free place)
        fronts[k] = base + 9 + 2 * k  # (its page is at the next port)
        # (the last machine to come names no model, and takes the files from the first one)
        named = ["--model", NAMED] if k > 1 or args.machines == 2 else ["--from-first"]
        c, log = start(k + 1, ["join", "--at", f"127.0.0.1:{base + 2}", *named], fronts[k])
        words = lambda path: re.findall(r"check words: (.+)", read(path))[-1:]
        until("the same check words on both screens", lambda: words(log) and words(log) == words(first_log))
        time.sleep(1.5)  # (a yes sooner than a person can have read the question is not taken)
        for screen in (first, c):
            screen.stdin.write("y\n")
            screen.stdin.flush()
        until("the machine's place", lambda: f"is machine {k + 1} of {args.machines}." in read(first_log))
    urls = [f"http://127.0.0.1:{base + 9}"] + [f"http://127.0.0.1:{fronts[k]}" for k in range(1, args.machines)]
    until("the cluster", lambda: "READY: open " in read(first_log))
    for k in range(1, args.machines):
        until("a machine's API", lambda: "The cluster's API is " in read(os.path.join(root, f"machine{k + 1}.log")), 30)
    pages = [re.search(r"http://\S+/#k=[0-9a-f]+", read(os.path.join(root, f"machine{k + 1}.log")))[0] for k in range(args.machines)]
    fill = {"key": [os.path.join(root, "machine1", "coordinator", "api-key")], "urls": urls, "letters": [str(FIRST), str(COUNT)], "glyd": [args.glyd]}
    fill.update(states=[os.path.join(root, f"machine{k + 1}") for k in range(args.machines)], pages=pages)
    fill.update({f"url{i + 1}": [u] for i, u in enumerate(urls)})
    command = [w for word in args.command for w in (fill.get(word[1:-1], [word]) if word[:1] == "{" else [word])]
    status = subprocess.run(command, env=told).returncode
    dead = [c for c in running if c.poll() is not None]
    if dead:
        print("a machine of the cluster ended under the check", file=sys.stderr)
        status = status or 98
    elif lost():
        print(f"FAIL no_run_is_lost_while_every_machine_is_there: {lost()} runs got no connection from one machine to the next, and were asked for again")
        status = status or 97
    if args.lose and not status:
        last = running.pop(1)  # (they came in the order of their places from the end)
        last.send_signal(signal.SIGINT)
        last.wait(60)
        status = subprocess.run([*command, "--lost"], env=told).returncode
except Exception as e:
    print(e, file=sys.stderr)
finally:
    for c in reversed(running):
        c.send_signal(signal.SIGINT)
    for c in reversed(running):
        try:
            c.wait(30)
        except subprocess.TimeoutExpired:
            c.kill()
            c.wait()
    if status:
        logs()
    shutil.rmtree(root, ignore_errors=True)
sys.exit(status)
