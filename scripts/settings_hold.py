#!/usr/bin/env python3
"""What a person sets for a model on Glyd's settings screen is what the model's server runs with after it has loaded again.

    python scripts/settings_hold.py GLYD MODEL_DIR READY_MADE_DIR

MODEL_DIR is a small model with a chat template (`glyd-engine logitsmodel qwen35 DIR --servable`), READY_MADE_DIR the same one packed at the wren level
(`glyd-engine pack MODEL_DIR READY_MADE_DIR --level wren`). They are put into a Hub cache of their own as a release and as a ready-made download of it, which is
loaded by another name than the one that a person and the settings file have for it. Nothing is asked of the network.

Each of the model's own settings that the screen lists is given another value in the way the screen does it, one after the other. After each the model is loaded, and all that
were set until then are compared with what its server says of itself (/v1/glyd/info), with the words it was started with where it says nothing, and with what the service says
of how long it stays. That is done for the release and for the ready-made download, loaded while its settings change and not loaded, in the background service and in the one that
`glyd code` starts; then a setting for all models is changed, and the service started again.

Then every other row of the screen, in both services: each is given another value, Glyd is started again, and the value is looked for in what runs: in the words that the model's
server was started with, or in what the service then does. One that cannot be seen here stands in NOT_SEEN with its reason. Exit code 1 where a setting does not hold, or where the
screen has a row that this file does not know. Only the standard library is used.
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
# The settings for all models, by their keys: another value than the default for each, as a person types it. FILE, FOLDER and PORT stand for one of the test's own.
FILE, FOLDER, PORT = "a file", "a folder", "a port"
FOR_ALL = {
    "reply_room": "1500", "reasoning_budget": "512", "reasoning_budget_message": "Enough now.", "exact_replies": "true", "top_p": "0.9", "top_k": "40", "min_p": "0.05",
    "repetition_penalty": "1.1", "frequency_penalty": "0.2", "presence_penalty": "0.3", "samplers": "llama.cpp", "tool_strict": "all", "chat_template": FILE,
    "chat_template_kwargs": '{"a": 1}', "reasoning_effort_map": '{"xhigh": "high"}',
    "keep_alive": "2h", "max_loaded": "1", "goal": "latency", "host_memory": "2", "host_margin": "1", "kv_host_memory": "1", "sleep_memory": "1", "sleep_idle_seconds": "7200",
    "sleep_level": "1", "load_mode": "mmap", "kv_file_dir": FOLDER,
    "admission_order": "lpm", "scheduling_policy": "priority", "admission_aging": "20", "priority_scheduling_preemption_threshold": "5", "wait_cap": "60",
    "long_prefill_token_threshold": "4096", "max_long_partial_prefills": "2", "long_prefill_token_threshold_adaptive": "true", "prefill_schedule_interval": "2",
    "batch_wait_timeout_ms": "5", "max_num_active_seqs": "2", "first_token_target": "300", "max_queued_requests": "500", "max_queued_tokens": "1000000",
    "max_concurrent_requests": "600", "max_in_flight": "700", "kv_free_floor": "0.01", "waiting_timeout": "600", "running_timeout": "900",
    "limit_mm_per_prompt": '{"image": 4}', "allowed_media_domains": "example.org", "media_allow_private_urls": "true", "image_fetch_timeout": "20",
    "max_image_fetch_size": "1000000", "media_memory": "100000000",
    "port": PORT, "allowed_origins": "http://localhost:3999", "allowed_hosts": "glyd.home", "allow_unsigned_local": "true", "allow_pull": "true", "metrics_no_auth": "true",
    "offline": "true", "max_connections_per_address": "77", "max_body_bytes_per_address": "300000000", "max_body_bytes": "20000000", "ipv6_share_prefix": "56",
    "access_log": "true", "enable_log_requests": "true", "enable_log_outputs": "true", "max_log_len": "20",
    "default_model": RELEASE, "ollama_port": PORT, "no_models_autoload": "true", "stream_interval": "2", "sse_keep_alive_interval": "5", "enable_force_include_usage": "true",
    "max_logprobs": "5", "return_tokens_as_token_ids": "true", "responses_store": "5", "responses_store_bytes": "1000000", "responses_store_ttl": "10m",
    "max_client_batch_size": "100", "max_client_batch_tokens": "10000", "max_client_answer_bytes": "1000000", "embed_batch_wait": "5", "rerank_answer": "sglang",
    "served_model_name": "my-model",
}  # fmt: skip
# The rows that are not seen in what runs here, each with why.
NOT_SEEN = {
    "devices": "it takes a graphics card",
    "kv": "it takes an NVIDIA card",
    "models_memory_margin": "it is of a graphics card's memory",
    "model_folders": "what a folder adds to the list has tests of its own (src/own_folder.rs)",
    "max_queue": "it shows where many wait for one load: src/service.rs tries it with a load that is held up",
    "busy_timeout": "it shows where a model hangs: src/service.rs tries it with one that does",
    "allow_remote_manage": "it takes a second computer",
    "tls_cert": "it takes a certificate: src/server/tls.rs and src/service.rs try the four together",
    "tls_key": "with tls_cert",
    "tls_client_ca": "with tls_cert",
    "tls_client_auth": "with tls_cert",
    "update_check": "it asks the network, once a day",
}


class Computer:
    """A computer with one model in its Hub cache, and a service of Glyd's on it."""

    def __init__(self, glyd, files, ready_made, agent, settings="", key=None, first=False):
        # (`first`: the settings are somebody's that Glyd Code sees for the first time, which it asks about)
        self.glyd, self.agent, self.saved, self.key, self.first = glyd, agent, False, key, first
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
            **({"GLYD_API_KEY": key} if key else {}),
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
            asked = [("--see", "[keep/quit]" if self.first else "[keep/back]"), ("--type", "keep\\r")] if self.saved or self.first else []
            self.window = threading.Thread(target=lambda: self.log.write(as_a_person.run(words, asked, size="200x40", seconds=600, env=env)[1]), daemon=True)
            self.window.start()
        else:
            # (where the file says the port it is the file's)
            port = re.search(r"^port = (\d+)$", self.file.read_text(), re.M)
            words = [self.glyd, "service"] + ([] if port else ["--port", str(port := free_port())])
            port = port if isinstance(port, int) else int(port[1])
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
        key = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        code, _, text = self.plainly(method, path, body, {"X-Glyd-Auth": f"{at}.{proof}", **key})
        # (a download answers a line at a time)
        return code, json.loads(text) if text.startswith("{") and "\n{" not in text else text

    def plainly(self, method, path, body=None, headers=None, port=None):
        """As any program asks it: the status, the headers and the text."""
        c = http.client.HTTPConnection("127.0.0.1", port or self.port, timeout=300)
        c.request(method, path, body or None, {"Content-Type": "application/json", **(headers or {})})
        r = c.getresponse()
        text = r.read().decode("utf-8", "replace")
        c.close()
        return r.status, dict(r.getheaders()), text

    def settings(self, do, **more):
        self.saved = self.saved or do == "save"
        return self.ask("POST", SETTINGS, {"do": do, "model": self.name, **more})

    def rows(self):
        """The settings of the model itself that the screen has, and that can be changed there."""
        return [r for r in self.all_rows() if r["part"].endswith(".own") and not r["held"]]

    def all_rows(self):
        code, shown = self.settings("show")
        assert code == 200, shown
        return [r for part in shown["parts"] for r in part["rows"]]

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
        # (a service starts it by the program's own path, which is another than the one given here where a folder of it is a link)
        names = {self.glyd, os.path.realpath(self.glyd)}
        servers = [args.split() for pid, _, args in all_of_them if pid in ours and any(args.startswith(name + " serve ") for name in names)]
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


def free_port():
    with socket.socket() as one:
        one.bind(("127.0.0.1", 0))
        return one.getsockname()[1]


def follows(words, flag, value):
    """Whether `words` have `flag`, and `value` after it where it is no switch that is on."""
    if flag not in words:
        return f"without {flag}"
    if value == "true":
        return None
    has = " ".join(words[words.index(flag) + 1 :]).split(" --")[0]
    same = has == value or (value[0] in "{[" and json.loads(has) == json.loads(value))
    return None if same else f"with {flag} {has}"


def every_row(glyd, model, agent, check):
    """Every row of the screen that is for all models: another value, Glyd started again, and the value in what runs."""
    whose = "glyd code's service" if agent else "the background service"
    one = Computer(glyd, model, False, agent, "" if agent else f"[global]\nport = {free_port()}\n", key="a-key-of-the-test")
    try:
        rows = [r for r in one.all_rows() if not r["part"].endswith(".own")]
        known = lambda r: r["key"] in FOR_ALL or r["key"] in NOT_SEEN
        check(f"{whose}: this file knows each of the {len(rows)} settings for all models", [f"{r['key']}: put it into FOR_ALL, or into NOT_SEEN with why" for r in rows if not known(r)])
        (one.home / "folder").mkdir()
        template = json.loads((model / "tokenizer_config.json").read_text())["chat_template"]
        (one.home / "template.jinja").write_text(template)
        own = {FILE: lambda: str(one.home / "template.jinja"), FOLDER: lambda: str(one.home / "folder"), PORT: lambda: str(free_port())}
        given, flags, refused, not_here = {}, {}, [], []
        for r in (r for r in rows if r["key"] in FOR_ALL):
            value = FOR_ALL[r["key"]]
            value = own[value]() if value in own else value
            code, said = one.ask("POST", SETTINGS, {"do": "save", "model": one.name, "key": r["key"], "part": r["part"], "value": value})
            if code == 422 and re.search(r"processor|graphics card", said["error"]["message"]):
                not_here.append(f"{r['key']} ({said['error']['message']})")
                continue
            if code != 200:
                refused.append(f"{r['key']} = {value}: {said}")
                continue
            given[r["key"]], flags[r["key"]] = value, r["flag"]
        one.saved = True
        if not_here:
            print("     not on this computer: " + "; ".join(not_here))
        check(f"{whose}: each takes its value", refused)
        one.end()
        one.start()
        # (where a request loads no model, the command to load it does)
        code, said = one.settings("load")
        check(f"{whose}: the model loads with all of them", [] if code == 200 else [str(said)])
        if code != 200:
            return
        question = {"messages": [{"role": "user", "content": "abcdefghijklmnopqrstuvwxyz"}], "max_tokens": 1}
        code, answer = one.ask("POST", "/v1/chat/completions", question)
        status, words = one.ask("GET", "/v1/glyd/service")[1], one.words()
        log = (one.home / "log").read_text(errors="replace")
        if agent:
            log = "".join(p.read_text(errors="replace") for p in (one.home / "state" / "glyd" / "logs").glob("code-*"))
        theirs = "".join(p.read_text(errors="replace") for p in (one.home / "state" / "glyd" / "logs").glob("service-*"))
        listed = one.ask("GET", "/v1/models")[1]["data"][0]
        key = {"Authorization": f"Bearer {one.key}"}
        allowed = one.plainly("GET", "/v1/models", headers={**key, "Origin": "http://localhost:3999"})[1]
        # what the service itself does with those that are its own: whether it is so, and what is there instead
        seen = {
            "reply_room": lambda v: (str(listed.get("reply_room")) == v, listed),
            "keep_alive": lambda v: (status["keep_alive_secs"] == 7200, status["keep_alive_secs"]),
            "max_loaded": lambda v: (status["max_loaded"] == 1, status["max_loaded"]),
            "sleep_memory": lambda v: (status["sleep_memory_bytes"] == 1 << 30, status["sleep_memory_bytes"]),
            "port": lambda v: (str(one.port) == v and status["port"] == one.port, status["port"]),
            "allowed_origins": lambda v: (allowed.get("Access-Control-Allow-Origin") == v, allowed),
            "allowed_hosts": lambda v: ((got := one.plainly("GET", "/v1/models", headers={**key, "Host": f"{v}:{one.port}"}))[0] == 200, got),
            "allow_unsigned_local": lambda v: ((got := one.plainly("DELETE", "/api/delete", '{"model": "no/such"}', key))[0] == 404, got),
            "allow_pull": lambda v: ("over HTTP is off" not in str(got := one.ask("POST", "/v1/glyd/pull", {"model": "no/such"})), got),
            "offline": lambda v: ("offline" in str(got := one.ask("POST", "/v1/glyd/pull", {"model": "no/such"})), got),
            "metrics_no_auth": lambda v: ((got := one.plainly("GET", "/metrics"))[0] == 200 and one.plainly("GET", "/v1/models")[0] == 401, got[0]),
            "max_connections_per_address": lambda v: (f"{v} from one address" in log, log[-1500:]),
            "ipv6_share_prefix": lambda v: (f"an IPv6 /{v} one address" in log, log[-1500:]),
            "default_model": lambda v: (code == 200, answer),
            "ollama_port": lambda v: ((got := one.plainly("GET", "/api/tags", headers=key, port=int(v)))[0] == 200, got),
        }  # fmt: skip
        lost = []
        for name, value in given.items():
            if name == "no_models_autoload":
                continue
            if name in seen:
                try:
                    right, there = seen[name](value)
                except OSError as e:
                    right, there = False, e
                lost += [] if right else [f"{name} = {value}: {there}"]
            elif words is not None and (why := follows(words, flags[name], value)):
                lost.append(f"{name} = {value}: the model's server was started {why}")
        check(f"{whose}: each is what runs after Glyd was started again", lost)
        lost = []
        if not re.search(r'glyd: access 127\.0\.0\.1 "GET /v1/models" 200 ', log):
            lost.append(f"no line for a request that the service answered itself: {log[-1500:]}")
        if not re.search(r'glyd: access 127\.0\.0\.1 "POST /v1/chat/completions" 200 ', theirs):
            lost.append(f"no line for one that the model answered: {theirs[-1500:]}")
        if not re.search(r'glyd: request id=svc-\w+ "POST /v1/chat/completions" body: ', theirs):
            lost.append(f"no question in the record of the model's server: {theirs[-1500:]}")
        if "abcdefghij" in theirs or one.key in theirs + log:
            lost.append("more of it than was asked for, or the key")
        if "/health" in theirs:
            lost.append("what the service asks for itself is in the record too")
        check(f"{whose}: what is written down of the requests, and no more", lost)
        one.ask("POST", "/v1/glyd/unload", {"all": True})
        got = one.ask("POST", "/v1/chat/completions", {**question, "model": one.name})
        check(f"{whose}: a request loads no model where that was turned off", [] if got[0] != 200 else [str(got)])
    finally:
        one.gone()


# What no screen takes here any more, or what was right when it was saved: written into the file as an earlier Glyd, or a computer that had more, would have left it there
REFUSED = {
    "exact_replies": "true",
    "chat_template": '"/no/such/template.jinja"',
    "devices": '"7"',
    "host_memory": "100000",
    "context": "99999999",
    "kv_file_dir": '"/no/such/folder"',
    "model_folders": '["/no/such/models"]',
    "default_model": '"no/such"',
    "ollama_port": "1",
}


def whatever_is_saved(glyd, model, check):
    """Glyd Code opens with whatever stands in the settings file, each alone and all together, and says what it leaves out."""
    for keys in [[k] for k in REFUSED] + [list(REFUSED)]:
        what = "all of them together" if len(keys) > 1 else f"{keys[0]} = {REFUSED[keys[0]]}"
        text = "[global]\n" + "".join(f"{k} = {REFUSED[k]}\n" for k in keys)
        try:
            one = Computer(glyd, model, False, True, text, first=True)
        except SystemExit as why:
            check(f"glyd code opens with a saved {what}", [str(why)[-1500:]])
            continue
        try:
            code, answer = one.ask("POST", "/v1/chat/completions", {"model": one.name, "messages": [{"role": "user", "content": "a"}], "max_tokens": 1})
            words = " ".join(one.words())
            one.end()
            said = as_a_person.plain((one.home / "log").read_bytes())
            # (a server that runs without one of them says so to the person, by the name that the screen has)
            flags = {k: f"--{k.replace('_', '-')}" for k in ("exact_replies", "chat_template", "devices", "host_memory")}
            silent = [k for k in keys if k in flags and flags[k] not in words and f"({k} in your settings) isn't in use" not in re.sub(r"\s+", " ", said)]
            check(f"glyd code opens with a saved {what}", ([] if code == 200 else [str(answer)]) + [f"{k} is left out, and nothing says so: {said[-1200:]}" for k in silent])
        finally:
            shutil.rmtree(one.home, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("glyd")
    ap.add_argument("model", type=pathlib.Path)
    ap.add_argument("ready_made", type=pathlib.Path)
    ap.add_argument("--all-models", action="store_true", help="only the settings for all models")
    a = ap.parse_args()
    glyd, failed = os.path.abspath(a.glyd), []

    def check(what, lost):
        print(("ok   " if not lost else "FAIL ") + what, flush=True)
        if lost:
            failed.append(what)
            print("\n".join("     | " + line for line in lost), flush=True)

    # (as_a_person's terminal and `glyd code`'s stand-in are a system's with a shell)
    for agent in () if a.all_models else (False, True) if os.name != "nt" else (False,):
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
    for agent in (False, True) if os.name != "nt" else (False,):
        every_row(glyd, a.model, agent, check)
    if os.name != "nt":
        whatever_is_saved(glyd, a.model, check)
    print(f"{len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
