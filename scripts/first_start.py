#!/usr/bin/env python3
"""`glyd` with nothing after it, as a newcomer has it: the first start of a computer with no model, in a terminal of its own (scripts/as_a_person.py).

    python scripts/first_start.py GLYD MODEL_DIR [--within SECONDS] [--context N]

MODEL_DIR is a small model with a chat template (`glyd-engine logitsmodel qwen35 DIR --servable`). A stand-in for the Hugging Face Hub on this computer gives
it under two names of a catalog of its own, so nothing is asked of the network. Checked: without a terminal the list of commands and nothing else; at one a
question with the model's size within --within seconds, no line wider than the terminal; the larger model is offered where the graphics card runs it, and the
smaller one where the processor does, as every model is slow there; a no downloads nothing; `m` lists the others, and the one that is taken is downloaded and
opened as a chat, where Ctrl-C stops an answer and not the chat; the next `glyd` opens it again and says how to choose another; `glyd ls --all` says of each
its size and how it runs here. Exit code 1 where one of them is not so. Only the standard library is used.
"""
import argparse
import datetime
import hashlib
import http.server
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import threading
import time

import as_a_person

COMMIT = "c" * 40
NAMES = {"stand/Larger": ("larger", 2_000_000_000), "stand/Smaller": ("smaller", 1_000_000_000)}


class Hub(http.server.BaseHTTPRequestHandler):
    """The Hub's answers that Glyd reads: a repo's files with their sizes, and the files."""

    protocol_version = "HTTP/1.1"
    files, asked, listing = {}, [], []
    # (each answer takes a round trip, as over a person's line: a question that comes soon only where nothing is asked twice)
    trip = 0.1

    def log_message(self, *_):
        pass

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = self.path.split("?")[0]
        Hub.asked.append(path)
        time.sleep(Hub.trip)
        body, status, more = None, 200, {}
        for repo in NAMES:
            if path.startswith(f"/api/models/{repo}") and path[len(f"/api/models/{repo}") :] in ("", "/revision/main", f"/revision/{COMMIT}"):
                body = json.dumps({"id": repo, "sha": COMMIT, "gated": False, "siblings": Hub.listing}).encode()
            elif path.startswith(f"/{repo}/resolve/"):
                body = Hub.files.get(path[len(f"/{repo}/resolve/") :].split("/", 1)[1])
                more = {"X-Repo-Commit": COMMIT}
        if body is None:
            body, status = b"", 404
        elif (asked := self.headers.get("Range")) and status == 200:
            first, _, last = asked.removeprefix("bytes=").partition("-")
            first, whole = int(first), len(body)
            last = min(int(last) if last else whole - 1, whole - 1)
            more["Content-Range"] = f"bytes {first}-{last}/{whole}"
            body, status = body[first : last + 1], 206
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        for k, v in more.items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # (a command that ends closes what it had open)
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


def listed(files):
    """The files as the Hub's listing has them."""
    out = []
    for name, data in files.items():
        one = {"rfilename": name, "size": len(data), "blobId": hashlib.sha1(data).hexdigest()}
        if name.endswith(".safetensors"):
            one["lfs"] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
        out.append(one)
    return out


class Computer:
    """A computer that Glyd was just installed on: a home of its own, and the stand-in's catalog."""

    def __init__(self, glyd, port):
        self.glyd, self.home = glyd, pathlib.Path(tempfile.mkdtemp(prefix="glyd-first-start-"))
        (self.home / "models.json").write_text(json.dumps(CATALOG))
        kept = {k: v for k, v in os.environ.items() if not k.startswith(("GLYD_", "HF_"))}
        self.env = {
            **kept,
            "HOME": str(self.home),
            "USERPROFILE": str(self.home),
            "XDG_CONFIG_HOME": str(self.home / "config"),
            "XDG_STATE_HOME": str(self.home / "state"),
            "HF_HOME": str(self.home / "hf"),
            "HF_ENDPOINT": f"http://127.0.0.1:{port}",
            "GLYD_CACHE": str(self.home / "cache"),
            "GLYD_MODELS": str(self.home / "models.json"),
            "GLYD_NO_UPDATE_CHECK": "1",
            # (nobody's browser is opened)
            "SSH_CONNECTION": "a test",
        }

    def alone(self, *words):
        """In a script: no terminal on any side."""
        r = subprocess.run([self.glyd, *words], env=self.env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
        return r.returncode, r.stdout, r.stderr

    def person(self, said, size="64x40"):
        self.times = []
        code, shown, missing = as_a_person.run([self.glyd], said, size=size, seconds=300, env=self.env, times=self.times)
        # (a line that is drawn again and again in its place is as many lines, each as wide as it is)
        self.lines = [as_a_person.plain(line) for line in re.split(rb"[\r\n]+", shown)]
        return code, as_a_person.plain(shown), missing

    def downloaded(self):
        return sorted(str(p.relative_to(self.home)) for p in (self.home / "hf").rglob("*.safetensors"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("glyd")
    ap.add_argument("model", type=pathlib.Path)
    ap.add_argument("--within", type=float, default=3.0)
    ap.add_argument("--context", type=int, default=32768, help="the longest context that the stand-in's model says it reads")
    a = ap.parse_args()
    glyd, failed = os.path.abspath(a.glyd), []

    def check(what, ok, more=""):
        print(("ok   " if ok else "FAIL ") + what, flush=True)
        if not ok:
            failed.append(what)
            print("\n".join("     | " + line for line in str(more).splitlines()[-40:]), flush=True)

    Hub.files = {p.name: p.read_bytes() for p in sorted(a.model.iterdir()) if p.is_file()}
    config = json.loads(Hub.files["config.json"])
    config["max_position_embeddings"] = a.context
    Hub.files["config.json"] = json.dumps(config).encode()
    Hub.listing = listed(Hub.files)
    server = Server(("127.0.0.1", 0), Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    computer = lambda: Computer(glyd, server.server_port)

    new = computer()
    code, out, err = new.alone()
    check("without a terminal `glyd` lists its commands, asks nothing and ends well", code == 0 and not out and "glyd help --all" in err and not Hub.asked, err)

    question = "Download it and chat? [Y/n, or m for more models]"
    code, shown, missing = new.person([("--see", question), ("--type", "\\x03")])
    took = new.times[0] if new.times else None
    listings = [p for p in Hub.asked if p.endswith("/revision/main")]
    check(f"the question comes within {a.within:g} seconds ({took and round(took, 1)}; {len(listings)} listings asked of the Hub)", missing is None and took <= a.within, shown)
    # (what the first question offers: on a graphics card the larger one, and on the processor, where each is slow, the smaller)
    slow = "on this computer's processor, which is slow" in " ".join(shown.split())
    (first, first_bytes), (other_one, _) = sorted(NAMES.values(), key=lambda one: one[1], reverse=not slow)
    check(
        f"it says the model, its size and that it runs here ({'the processor' if slow else 'a graphics card'}: {first} first)",
        any(line.startswith(f"{first}:1b ") for line in new.lines) and all(w in shown for w in ("on this computer", "It is a download of")),
        shown,
    )
    wide = [line for line in new.lines if len(line) > 64]
    check("no line is wider than the terminal", not wide, "\n".join(wide))

    code, shown, missing = new.person([("--see", question), ("--type", "n\\r")])
    check("a no downloads nothing, and says how to go on", missing is None and code != 0 and "glyd help" in shown and not new.downloaded(), shown)

    # (a model of random numbers writes until its reply is full, which is minutes on a busy processor: Ctrl-C stops it once it has begun, and the chat goes on)
    leave = [("--see", "/bye leaves"), ("--see", "> "), ("--type", "hello\\r"), ("--see", "Thinking..."), ("--type", "\\x03")]
    leave += [("--see", "stopped"), ("--see", "> "), ("--type", "/bye\\r")]
    code, shown, missing = new.person([("--see", question), ("--type", "m\\r"), ("--see", "Which one is downloaded?"), ("--type", "2\\r"), *leave])
    check("`m` lists the others", all(f"{name}:1b" in shown.split("Which one")[0] for name in (first, other_one)), shown)
    here = new.downloaded()
    check("the one that is taken is downloaded and opened as a chat", missing is None and code == 0 and here and all(other_one.title() in p for p in here), f"{shown}\n{here}")

    code, shown, missing = new.person(leave)
    said = " ".join(shown.split())
    check("the next `glyd` opens it again, and says how to choose another", missing is None and code == 0 and f"{other_one}:1b is opened" in said and "another one: glyd run NAME" in said, shown)

    other = computer()
    code, shown, missing = other.person([("--see", question), ("--type", "\\r"), *leave])
    here = other.downloaded()
    check("Enter downloads the first pick and opens it", missing is None and code == 0 and here and all(first.title() in p for p in here), f"{shown}\n{here}")

    Hub.asked.clear()
    code, out, err = new.alone("fit", f"{first}:1b", "--json")
    times = Hub.asked.count(f"/api/models/stand/{first.title()}/revision/main")
    check(f"`glyd fit` asks for a model's listing once ({times})", code == 0 and times == 1, "\n".join(Hub.asked) + err)

    code, out, err = new.alone("ls", "--all")
    lines = {line.split()[0]: line for line in out.splitlines() if line.strip()}
    line = lines.get(f"{first}:1b", "")
    check("`glyd ls --all` says the size of a download and how it runs here", code == 0 and f"{first_bytes / 1e9:.1f} GB" in line and ("tokens/s" in line or "runs" in line), out + err)
    code, out, err = new.alone("ls", "--all", "--json")
    models = {m["name"]: m for m in json.loads(out)["models"]}
    one = models.get(f"{first}:1b", {})
    check("and for a program", one.get("download_bytes") == first_bytes and (one.get("runs_here") or {}).get("fits") is True, out + err)
    print(f"{len(failed)} failed" if failed else "all as a newcomer should have it")
    return 1 if failed else 0


CATALOG = {
    "version": 1,
    "updated": "2099-01-01",
    "families": [
        {
            "name": name,
            "models": [
                {
                    "size": "1b",
                    "repo": repo,
                    "default": True,
                    "released": datetime.date.today().isoformat(),
                    "bytes": size,
                    "parameters": size // 2,
                    "license": "apache-2.0",
                    "gated": False,
                    "measured": None,
                }
            ],
        }
        for repo, (name, size) in NAMES.items()
    ],
}

if __name__ == "__main__":
    sys.exit(main())
