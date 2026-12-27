#!/usr/bin/env python3
"""CI's checks on a graphics card (.github/workflows/gpu-tests.yml), run by hand on any machine with one, Windows included (there under Git's bash).

    python scripts/card_checks.py --engine PATH/glyd-engine[.exe] --part 1|2 [--out DIR] [--only TEXT] [--skip TEXT]... [--list]

The steps are read out of the workflow's file, so there is one list of them: every step after the wait for the GPU, whose `if` takes the part, in its order and
with its own shell lines (`bash -eo pipefail`, as GitHub runs them). CI stops at the first red step; this goes on to the end, so one run says all of it. The engine
is the development build (`cargo build --release -p glyd-engine`): the program a release ships has none of these commands.

A line for every step (its result, its seconds, its name), each step's words in DIR, and a last line, `card checks, part N: P of T passed`; the exit code is 0
only where all passed. A step that --skip names is said and counted as not run, never as passed. Only the standard library is used.
"""
import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
FLOW = ROOT / ".github/workflows/gpu-tests.yml"
AFTER = "Wait for the GPU"


def inputs(text):
    """The workflow's inputs and their defaults."""
    head = text[text.index("    inputs:\n") : text.index("\npermissions:")]
    out = {}
    for block in re.split(r"\n(?=      [a-z_]+:\n)", head):
        name = re.search(r"^      ([a-z_]+):$", block, re.M)
        if name:
            value = re.search(r"^        default: (.*)$", block, re.M)
            out[name.group(1)] = value.group(1).strip().strip('"') if value else ""
    return out


def steps(text):
    """(name, if, env, run) of every step with a `run`, in the file's order."""
    out = []
    for block in re.split(r"\n(?=      - )", text[text.index("    steps:\n") :])[1:]:
        lines = block.split("\n")
        name = re.match(r"      - name: (.*)", lines[0])
        found = {"if": "", "run": None, "env": {}}
        i = 1
        while i < len(lines):
            key = re.match(r"        ([a-z-]+): ?(.*)$", lines[i])
            i += 1
            if not key:
                continue
            body = []
            while i < len(lines) and (not lines[i].strip() or lines[i].startswith(" " * 10)):
                body.append(lines[i][10:])
                i += 1
            if key.group(1) == "if":
                found["if"] = key.group(2)
            elif key.group(1) == "env":
                found["env"] = dict(re.findall(r"^([A-Z_0-9]+): (.*?)(?:  +#.*)?$", "\n".join(body), re.M))
            elif key.group(1) == "run":
                found["run"] = "\n".join(body) if key.group(2) == "|" else key.group(2)
        if name and found["run"] is not None:
            out.append((name.group(1).strip('"'), found["if"], found["env"], found["run"]))
    return out


def taken(cond, part):
    """Whether a step's `if` takes this part in a whole run (`scope` all, `logits` on). A condition this does not know is an error, not a guess."""
    left = cond
    for known in ["inputs.scope == 'all'", "inputs.logits", "&&"]:
        left = left.replace(known, "")
    left = left.strip()
    if left == "":
        return True
    m = re.fullmatch(r"matrix\.part == (\d)", left)
    if not m:
        sys.exit(f"card_checks: a step's condition is not one this reads: {cond}")
    return int(m.group(1)) == part


def filled(text, given):
    """`${{ inputs.NAME }}` as its value; another expression is an error."""
    text = re.sub(r"\$\{\{ inputs\.([a-z_]+) \}\}", lambda m: given[m.group(1)], text)
    if "${{" in text:
        sys.exit(f"card_checks: an expression this does not read: {text[text.index('${{') :][:80]}")
    return text


def bash():
    """Git's bash on Windows (the one on the PATH there may be WSL's, another system), else the PATH's."""
    if os.name == "nt":
        git = shutil.which("git")
        for up in pathlib.Path(git).resolve().parents if git else []:
            if (up / "bin/bash.exe").exists():
                return str(up / "bin/bash.exe")
        sys.exit("card_checks: Git for Windows is needed (its bash runs the checks)")
    return shutil.which("bash") or sys.exit("card_checks: no bash")


PYTHON = """#!/bin/bash
"{python}" "$@" || exit $?
if [ "$1 $2" = "-m venv" ]; then
  d=$(cygpath -m "${@: -1}"); mkdir -p "$d/bin"
  for p in python pip; do printf '#!/bin/bash\\nexec "%s/Scripts/%s.exe" "$@"\\n' "$d" $p > "$d/bin/$p"; done
fi
"""


def python_by_its_name(tmp):
    """Windows: a folder with `python3`, which the steps call (the system's own opens the Store); a venv it makes has its programs under bin/ too, as elsewhere."""
    at = pathlib.Path(tmp) / "bin"
    at.mkdir()
    (at / "python3").write_text(PYTHON.replace("{python}", pathlib.Path(sys.executable).as_posix()), encoding="utf-8", newline="\n")
    return str(at)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--engine", help="the development build of glyd-engine")
    ap.add_argument("--library", help="the GPU library that some steps compare with (Linux)")
    ap.add_argument("--part", type=int, choices=[1, 2], required=True)
    ap.add_argument("--out", default="card-checks")
    ap.add_argument("--only", help="the steps whose name holds this text")
    ap.add_argument("--skip", action="append", default=[], help="leave out the steps whose name holds this text (they are said as not run)")
    ap.add_argument("--list", action="store_true", help="say the steps and run none")
    a = ap.parse_args()
    text = FLOW.read_text(encoding="utf-8")
    given = inputs(text)
    every = steps(text)
    first = next((i for i, s in enumerate(every) if s[0].startswith(AFTER)), None)
    if first is None:
        sys.exit(f"card_checks: {FLOW.name} has no step {AFTER!r}")
    mine = [(filled(n, given), e, filled(r, given)) for n, c, e, r in every[first + 1 :] if c != "always()" and taken(c, a.part)]
    mine = [s for s in mine if not a.only or a.only in s[0]]
    if not mine:
        sys.exit("card_checks: no step has that in its name")
    if a.list:
        for n, _, _ in mine:
            print(n)
        print(f"card checks, part {a.part}: {len(mine)} steps")
        return 0
    if not a.engine or not pathlib.Path(a.engine).is_file():
        sys.exit("card_checks: --engine names no file")
    out = pathlib.Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    shell = bash()
    passed = 0
    skipped = 0
    with tempfile.TemporaryDirectory(prefix="card-checks-") as tmp:
        env = dict(os.environ)
        env.update(E=pathlib.Path(a.engine).resolve().as_posix(), RUNNER_TEMP=pathlib.Path(tmp).as_posix(), GITHUB_ENV=(pathlib.Path(tmp) / "env").as_posix())
        env.setdefault("PYTHONUTF8", "1")
        if os.name == "nt":
            env["PATH"] = python_by_its_name(tmp) + os.pathsep + env["PATH"]
        if a.library:
            env["GLYD_GPU_LIB_BUILT"] = pathlib.Path(a.library).resolve().as_posix()
        for i, (name, more, run) in enumerate(mine, 1):
            if any(s in name for s in a.skip):
                skipped += 1
                print(f"NOT RUN            {name[:150]}", flush=True)
                continue
            script = pathlib.Path(tmp) / "step.sh"
            script.write_text(run + "\n", encoding="utf-8", newline="\n")
            log = out / f"part{a.part}-{i:02}.txt"
            began = time.monotonic()
            with open(log, "w", encoding="utf-8") as f:
                f.write(name + "\n")
                f.flush()
                got = subprocess.run([shell, "--noprofile", "--norc", "-eo", "pipefail", script.as_posix()], cwd=ROOT, env={**env, **more}, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
                f.write(f"\nexit {got.returncode}\n")
            passed += got.returncode == 0
            print(f"{'PASS' if got.returncode == 0 else 'FAIL'} {time.monotonic() - began:7.1f} s     {name[:150]}  ({log.name})", flush=True)
            # (what a step hands to the later ones, as on GitHub)
            kept = pathlib.Path(tmp) / "env"
            if kept.exists():
                env.update(dict(line.split("=", 1) for line in kept.read_text(encoding="utf-8").splitlines() if "=" in line))
    print(f"card checks, part {a.part}: {passed} of {len(mine)} passed" + (f", {skipped} not run" if skipped else ""))
    return 0 if passed == len(mine) else 1


if __name__ == "__main__":
    sys.exit(main())
