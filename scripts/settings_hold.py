#!/usr/bin/env python3
"""What a person sets for a model on Glyd's settings screen is what the model's server runs with after it has loaded again.

    python scripts/settings_hold.py GLYD MODEL_DIR READY_MADE_DIR

MODEL_DIR is a small model with a chat template (`glyd-engine logitsmodel qwen35 DIR --servable`), READY_MADE_DIR the same one packed at the wren level
(`glyd-engine pack MODEL_DIR READY_MADE_DIR --level wren`). They are put into a Hub cache of their own as a release and as a ready-made download of it, which is
loaded by another name than the one that a person and the settings file have for it. Nothing is asked of the network.

Each of the model's own settings that the screen lists is given another value in the way the screen does it, one after the other. After each the model is loaded, and all that
were set until then are compared with what its server says of itself (/v1/glyd/info), with the words it was started with where it says nothing, and with what the service says
of how long it stays. That is done for the release and for the ready-made download, loaded while its settings change and not loaded, in the background service and in the one that
`glyd code` starts; then a setting for all models is changed, and the service started again. Exit code 1 where a setting does not hold, or where the screen lists one that this
file has no other value for. Only the standard library is used.
"""
import argparse
import datetime
import hashlib
import hmac
import http.client
import json
import os
import pathlib
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

import as_a_person

COMMIT = "c" * 40
RELEASE, READY_MADE, LEVEL = "stand/One", "glyd/One-wren", "wren"
SETTINGS = "/v1/glyd/settings"
# another value than the default for each of a model's own settings, by its key, as a person types it
OTHER = {
    "level": LEVEL,
    "context": "4096",
    "no_think": "true",
    "temperature": "0.3",
    "no_draft": "true",
    "users": "3",
    "kv": "lossless",
    "keep_alive": "2h",
    "pin": "true",
    "load_on_startup": "true",
}
# what the server says of itself of a setting: where in /v1/glyd/info, and what it says of the value above
SAYS = {
    "level": ("level", "effective", LEVEL),
    "context": ("limits", "context_tokens", 4096),
    "users": ("limits", "concurrency", 3),
    "no_think": ("defaults", "thinking", False),
    "temperature": ("defaults", "temperature", 0.3),
}
# (it says nothing of these: the flag that it was started with)
FLAGS = {"no_draft": "--no-draft", "kv": "--kv"}


class Computer:
    """A computer with one model in its Hub cache, and a service of Glyd's on it."""

    def __init__(self, glyd, files, ready_made, agent, settings=""):
        self.glyd, self.agent, self.saved = glyd, agent, False
        self.home = pathlib.Path(tempfile.mkdtemp(prefix="glyd-settings-hold-"))
        self.name = f"{RELEASE}:{LEVEL}" if ready_made else RELEASE
        repo = self.home / "hf" / "hub" / ("models--" + (READY_MADE if ready_made else RELEASE).replace("/", "--"))
        (repo / "refs").mkdir(parents=True)
        (repo / "refs" / "main").write_text(COMMIT)
        shutil.copytree(files, repo / "snapshots" / COMMIT)
        if ready_made:
            # (a published one says which release it was packed from; this one was packed from a folder)
            about = repo / "snapshots" / COMMIT / "glyd.json"
            text = json.loads(about.read_text())
            about.write_text(json.dumps({**text, "source": {"repo": RELEASE, "revision": COMMIT}}))
        self.file = self.home / "config" / "glyd" / "config.toml"
        self.file.parent.mkdir(parents=True)
        self.file.write_text(settings)
        kept = {k: v for k, v in os.environ.items() if not k.startswith(("GLYD_", "HF_"))}
        self.env = {
            **kept,
            "HOME": str(self.home),
            "USERPROFILE": str(self.home),
            "XDG_CONFIG_HOME": str(self.home / "config"),
            "XDG_STATE_HOME": str(self.home / "state"),
            "APPDATA": str(self.home / "config"),
            "HF_HOME": str(self.home / "hf"),
            "HF_HUB_OFFLINE": "1",
            "GLYD_CACHE": str(self.home / "cache"),
            "GLYD_NO_UPDATE_CHECK": "1",
            "SSH_CONNECTION": "a test",
        }
        self.start()

    def start(self):
        self.port, self.log = None, open(self.home / "log", "ab")
        if self.agent:
            # (Glyd Code's own program is not needed: a stand-in says that it is one, lists the model of its settings, and stays open until it is told)
            (self.home / "open").write_text("")
            program = self.home / "glyd-code"
            program.write_text(
                '#!/bin/sh\ncase " $* " in *" models "*) echo glyd/model ;; *--version*) echo Glyd Code 9.9.9 ;; '
                f'*) while [ -e "{self.home / "open"}" ]; do sleep 0.2; done ;; esac\n'
            )
            program.chmod(0o755)
            env, words = {**self.env, "GLYD_CODE_PROGRAM": str(program)}, [self.glyd, "code", self.name]
            # (its window keeps the settings file as it knows it: what was saved beside it here is another program's change, which it asks about at its next start)
            asked = [("--see", "[keep/back]"), ("--type", "keep\\r")] if self.saved else []
            self.window = threading.Thread(target=lambda: self.log.write(as_a_person.run(words, asked, size="200x40", seconds=600, env=env)[1]), daemon=True)
            self.window.start()
        else:
            with socket.socket() as one:
                one.bind(("127.0.0.1", 0))
                port = one.getsockname()[1]
            words = [self.glyd, "service", "--port", str(port)]
            self.service = subprocess.Popen(words, env=self.env, stdin=subprocess.DEVNULL, stdout=self.log, stderr=self.log)
        end = time.monotonic() + 120
        while time.monotonic() < end:
            try:
                self.port = int((self.home / "state" / "glyd" / "code.port").read_text()) if self.agent else port
                code, _ = self.ask("GET", "/v1/models")
                if code == 200 and (not self.agent or self.loaded()):
                    return
            except (OSError, ValueError, http.client.HTTPException):
                pass
            time.sleep(0.1)
        self.end()
        raise SystemExit("Glyd did not start:\n" + (self.home / "log").read_text(errors="replace")[-3000:])

    def end(self):
        if self.agent:
            (self.home / "open").unlink(missing_ok=True)
            self.window.join(60)
        else:
            self.service.send_signal(signal.SIGTERM if os.name != "nt" else signal.SIGBREAK)
            try:
                self.service.wait(30)
            except subprocess.TimeoutExpired:
                self.service.kill()
                self.service.wait()
        self.log.close()

    def gone(self):
        self.end()
        shutil.rmtree(self.home, ignore_errors=True)

    def ask(self, method, path, body=None):
        """As the commands of this account ask it, with the proof that they give."""
        body, at = json.dumps(body) if body is not None else "", int(time.time())
        secret = (self.home / "state" / "glyd" / "service.secret").read_text().strip()
        said = f"glyd-control\0{self.port}\0{method}\0{path}\0{at}\0{hashlib.sha256(body.encode()).hexdigest()}"
        proof = hmac.new(secret.encode(), said.encode(), hashlib.sha256).hexdigest()
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=300)
        c.request(method, path, body or None, {"Content-Type": "application/json", "X-Glyd-Auth": f"{at}.{proof}"})
        r = c.getresponse()
        text = r.read().decode("utf-8", "replace")
        c.close()
        return r.status, json.loads(text) if text.startswith("{") else text

    def settings(self, do, **more):
        self.saved = self.saved or do == "save"
        return self.ask("POST", SETTINGS, {"do": do, "model": self.name, **more})

    def rows(self):
        """The settings of the model itself that the screen has, and that can be changed there."""
        code, shown = self.settings("show")
        assert code == 200, shown
        rows = [r for part in shown["parts"] for r in part["rows"]]
        return [r for r in rows if r["part"].endswith(".own") and not r["held"]]

    def loaded(self):
        """What the service says of the model where it is loaded."""
        code, said = self.ask("GET", "/api/ps")
        return next(iter(said["models"]), None) if code == 200 else None

    def load(self):
        code, said = self.settings("load")
        assert code == 200, said

    def words(self):
        """What the model's server was started with. None: this system does not say it in a word that is read here."""
        if os.name == "nt":
            return None
        lines = subprocess.run(["ps", "-ww", "-eo", "pid=,ppid=,args="], capture_output=True, text=True).stdout.splitlines()
        all_of_them = [line.split(None, 2) for line in lines if len(line.split(None, 2)) == 3]
        # (this test's own children and theirs: another service of the same program may run beside it)
        ours, more = {str(os.getpid())}, True
        while more:
            more = {pid for pid, parent, _ in all_of_them if parent in ours} - ours
            ours |= more
        servers = [args.split() for pid, _, args in all_of_them if pid in ours and args.startswith(self.glyd + " serve ")]
        assert len(servers) == 1, f"one server of the model was looked for, and there are {len(servers)}: {servers}"
        return servers[0]

    def stays_for(self, said):
        """The seconds until the service unloads the model that nobody asks."""
        at = datetime.datetime.fromisoformat(re.sub(r"(?:\.\d+)?Z$", "+00:00", said.get("expires_at") or "1970-01-01T00:00:00Z"))
        return (at - datetime.datetime.now(datetime.timezone.utc)).total_seconds()

    def lost(self, keys):
        """Of the settings `keys`, which were all given their other value, those that the running model does not have, each with what it has."""
        code, info = self.ask("GET", f"/v1/glyd/info?model={self.name}")
        assert code == 200, info
        out, words, stays = [], self.words(), self.loaded() or {}
        for key in keys:
            if key in SAYS:
                group, word, want = SAYS[key]
                has = (info.get(group) or {}).get(word)
                if has != want:
                    out.append(f"{key} = {OTHER[key]}: the server says {group}.{word} {has}")
            elif key in FLAGS and words is not None and FLAGS[key] not in words:
                out.append(f"{key} = {OTHER[key]}: the server was started without {FLAGS[key]}: {' '.join(words)}")
            elif key == "pin" and stays.get("pinned") is not True:
                out.append(f"pin = true: the service says pinned {stays.get('pinned')}")
            elif key == "keep_alive" and "pin" not in keys and not 7000 < self.stays_for(stays) <= 7200:
                out.append(f"keep_alive = {OTHER[key]}: the service unloads it at {stays.get('expires_at')}")
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("glyd")
    ap.add_argument("model", type=pathlib.Path)
    ap.add_argument("ready_made", type=pathlib.Path)
    a = ap.parse_args()
    glyd, failed = os.path.abspath(a.glyd), []

    def check(what, lost):
        print(("ok   " if not lost else "FAIL ") + what, flush=True)
        if lost:
            failed.append(what)
            print("\n".join("     | " + line for line in lost), flush=True)

    # (as_a_person's terminal and `glyd code`'s stand-in are a system's with a shell)
    for agent in (False, True) if os.name != "nt" else (False,):
        for ready_made in (True, False):
            for loaded in (True, False) if not agent else (True,):
                whose = "glyd code's service" if agent else "the background service"
                case = f"{whose}, {'a ready-made download' if ready_made else 'a release'}, {'loaded' if loaded else 'not loaded'} as they change"
                one = Computer(glyd, a.ready_made if ready_made else a.model, ready_made, agent)
                try:
                    if loaded:
                        one.load()
                    rows, done, not_here = one.rows(), [], []
                    unknown = [r["key"] for r in rows if r["key"] not in OTHER]
                    check(f"{case}: this file has another value for each of the {len(rows)} settings", [f"{k}: put it into OTHER, and into SAYS or FLAGS" for k in unknown])
                    for r in sorted((r for r in rows if r["key"] in OTHER), key=lambda r: list(OTHER).index(r["key"])):
                        code, said = one.settings("save", key=r["key"], part=r["part"], value=OTHER[r["key"]])
                        if code == 422:
                            not_here.append(f"{r['key']} ({said['error']['message']})")
                            continue
                        assert code == 200, (r["key"], said)
                        done.append(r["key"])
                        if loaded:
                            one.load()
                            check(f"{case}: {r['key']}, and those before it", one.lost(done))
                    if not_here:
                        print("     not on this computer: " + "; ".join(not_here))
                    check(f"{case}: at least the chat length, the thinking and the people at once were set", [k for k in ("context", "no_think", "users") if k not in done])
                    one.load()
                    check(f"{case}: all of them", one.lost(done))
                    code, said = one.ask("POST", SETTINGS, {"do": "save", "model": "", "part": "memory", "key": "max_loaded", "value": "3"})
                    assert code == 200, said
                    check(f"{case}: all of them after one for all models was changed", one.lost(done))
                    one.settings("save", key="temperature", part="answers.own", value="0.5")
                    one.settings("save", key="temperature", part="answers.own", value=OTHER["temperature"])
                    one.load()
                    check(f"{case}: and once it is loaded again", one.lost(done))
                    one.end()
                    one.start()
                    if not agent:
                        # (`load_on_startup`: nobody asks for it)
                        end = time.monotonic() + 60
                        while one.loaded() is None and time.monotonic() < end:
                            time.sleep(0.1)
                        check(f"{case}: Glyd started again loads it by itself", [] if one.loaded() else ["it is not loaded"])
                    one.load()
                    check(f"{case}: all of them after Glyd was started again", one.lost(done))
                finally:
                    one.gone()

    # a file as Glyd 0.48.0 wrote it, before there was more than the model's name to go by
    text = f'[model."{RELEASE}:{LEVEL}"]\ncontext = 4096\nusers = 3\nno_think = true\npin = true\n'
    one = Computer(glyd, a.ready_made, True, False, text)
    try:
        one.load()
        check("a file that 0.48.0 wrote for a ready-made download", one.lost(["context", "users", "no_think", "pin"]))
        code, said = one.settings("save", key="temperature", part="answers.own", value=OTHER["temperature"])
        assert code == 200, said
        one.load()
        check("and with one more setting", one.lost(["context", "users", "no_think", "pin", "temperature"]))
        check("in the same section", [] if one.file.read_text().count("[model.") == 1 else one.file.read_text().splitlines())
    finally:
        one.gone()
    print(f"{len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
