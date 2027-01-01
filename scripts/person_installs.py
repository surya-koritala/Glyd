#!/usr/bin/env python3
"""The one-line install as a person has it, in a terminal of its own (scripts/as_a_person.py): installed, found by a new terminal, installed again over itself, taken out.

    python scripts/person_installs.py VERSION [--says SEMVER] [--files FOLDER] [--ref REF]

VERSION is the release as its files name it (0.43.0, 0.44.0rc1); --says: as `glyd --version` does (0.44.0-rc.1), where that is another. --files: the release's files are in FOLDER, not on the release's page yet; --ref: the branch
or tag whose run signed them (refs/heads/BRANCH). For a machine made for it, as a workflow's runner is: it writes this account's PATH or its shell's startup file and installs into its home folder.
Each check is a line; the last one counts them, and the exit code is 1 where one failed. Only the standard library is used.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys

import as_a_person

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOWS = os.name == "nt"
checks, failed = 0, 0
# (a person who sits at it: no runner's variables, and the install may go on)
ASKED = ("CI", "GITHUB_ACTIONS", "GLYD_NO_START")


def check(ok, what, words=""):
    global checks, failed
    checks += 1
    failed += not ok
    print(f"  {'ok  ' if ok else 'FAIL'}  {what}", flush=True)
    if not ok and words:
        print("\n".join("        | " + line for line in words.splitlines()[-60:]), flush=True)


def terminal(command, env, seconds=600):
    """What `command` said in a terminal, and its exit code."""
    code, shown, _ = as_a_person.run(command, size="120x40", seconds=seconds, env=env)
    return code, as_a_person.plain(shown).strip()


def said_well(name, code, words, version):
    # (what a shell says of a script that broke, whatever its exit code)
    broke = [w for w in ("is not recognized", "FullyQualifiedErrorId", "Exception", "command not found", "syntax error", "Traceback") if w in words]
    check(code == 0 and not broke and f"Glyd {version} is installed" in words and re.search(r"[Tt]ype \S*glyd to start\.", " ".join(words.split())), f"{name}: installed, and its last words say what to type", words)


def asked_to_start(name, command, env):
    """An install over the last one by somebody at the terminal, who says no to starting now."""
    mine = {k: v for k, v in env.items() if k not in ASKED}
    said = [("--see", "Start now? [Y/n]"), ("--type", "n\\r")]
    code, shown, missing = as_a_person.run(command, said, size="120x40", seconds=600, env=mine)
    words = " ".join(as_a_person.plain(shown).split())
    after = words.split("Start now?", 1)[-1]
    check(code == 0 and missing is None and re.search(r"[Tt]ype \S*glyd to start\.", after), f"{name}: a person is asked whether to start now, and a no ends the install", words)


# ---- Windows: the user's PATH in the registry


def path_of_user():
    import winreg

    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
        try:
            return winreg.QueryValueEx(k, "Path")
        except FileNotFoundError:
            return None


def set_path_of_user(value):
    import winreg

    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
        winreg.SetValueEx(k, "Path", 0, winreg.REG_EXPAND_SZ, value)


def on_windows(version, says, env):
    home = os.path.join(os.environ["LOCALAPPDATA"], "Glyd")
    clean = {k: v for k, v in env.items() if k.lower() != "psmodulepath"}
    seven = subprocess.run(["pwsh", "-NoProfile", "-Command", "$env:PSModulePath"], capture_output=True, text=True, env=clean).stdout.strip()
    # (irm | iex runs the text: no script file, so no execution policy)
    text = "Get-Content -Raw '" + os.path.join(HERE, "install.ps1").replace("'", "''") + "' | Invoke-Expression; if (Get-Command glyd) { 'typing glyd reaches ' + (Get-Command glyd).Source }"
    new = "$env:Path = [Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [Environment]::GetEnvironmentVariable('Path','User'); glyd --version"
    first = path_of_user()
    for name, shell, modules, path in [
        ("Windows PowerShell", "powershell", None, None),
        # (as a program of PowerShell 7's starts it: with that one's folders of modules)
        ("Windows PowerShell started from PowerShell 7", "powershell", seven, r"%USERPROFILE%\one;C:\two;"),
        ("PowerShell 7", "pwsh", None, r"%USERPROFILE%\one;;C:\two"),
    ]:
        mine = clean if modules is None else {**clean, "PSModulePath": modules}
        if path is not None:
            set_path_of_user(path)
        before = path_of_user()
        for again in ("", ", again over itself"):
            code, words = terminal([shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", text], mine)
            said_well(name + again, code, words, version)
            check("typing glyd reaches " + home in words.replace("\n", ""), f"{name}{again}: this window finds glyd", words)
            now = path_of_user()
            want = before and (before[0] + home + ";" if before[0].endswith(";") else before[0] + ";" + home)
            check(now is not None and (before is None or now == (want, before[1])), f"{name}{again}: the PATH has one entry more and is as it was besides", f"{before}\n{now}")
        asked_to_start(name, [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", text.split(";")[0]], mine)
        code, words = terminal([shell, "-NoProfile", "-Command", new], mine, 120)
        check(code == 0 and f"glyd {says}" in words, f"{name}: a new window finds glyd {says}", words)
        code, words = terminal([shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", os.path.join(HERE, "install.ps1"), "-Uninstall"], mine, 300)
        check(code == 0 and path_of_user() == before, f"{name}: -Uninstall gives the PATH back as it was", f"{words}\n{before}\n{path_of_user()}")
        check(not os.path.exists(home), f"{name}: -Uninstall leaves nothing in {home}", words)
        if first is not None:
            set_path_of_user(first[0])


# ---- Linux and macOS: the shell's startup file


def on_unix(version, says, env):
    home, mac = os.path.expanduser("~"), sys.platform == "darwin"
    script = os.path.join(HERE, "install.sh")
    files = {"zsh": ".zshrc", "bash": ".bash_profile" if mac else ".bashrc"}
    # (a runner's PATH may hold the folder already, and then nothing is added: a new computer's does not)
    ours = os.path.join(home, ".local", "bin")
    env = {**env, "PATH": ":".join(d for d in env["PATH"].split(":") if d.rstrip("/") != ours)}
    for shell in ("zsh", "bash"):
        where = shutil.which(shell)
        if not where:
            print(f"  (no {shell} here)", flush=True)
            continue
        rc, mine = os.path.join(home, files[shell]), {**env, "SHELL": where}
        with open(rc, "ab") as f:
            # (zsh's file ends without a newline here: the installer gives it one first, and it stays)
            f.write(b"\nexport GLYD_WAS_HERE=1" + (b"" if shell == "zsh" else b"\n"))
        with open(rc, "rb") as f:
            before = f.read()
        before += b"" if before.endswith(b"\n") else b"\n"
        for again in ("", ", again over itself"):
            code, words = terminal(["sh", "-c", 'cat "$0" | sh', script], mine)
            said_well(shell + again, code, words, version)
        asked_to_start(shell, ["sh", "-c", 'cat "$0" | sh', script], mine)
        with open(rc, "rb") as f:
            now = f.read()
        added = now[len(before) :]
        check(now.startswith(before) and added.count(b"\n") == 1 and b"Glyd's installer" in added, f"{shell}: one line more in {rc}", now[-600:].decode())
        code, words = terminal([where, "-lic" if mac and shell == "bash" else "-ic", "glyd --version"], {**mine, "PATH": "/usr/bin:/bin"}, 120)
        check(code == 0 and f"glyd {says}" in words, f"{shell}: a new terminal finds glyd {says}", words)
        code, words = terminal(["sh", script, "--uninstall"], mine, 300)
        with open(rc, "rb") as f:
            check(code == 0 and f.read() == before, f"{shell}: --uninstall gives {rc} back as it was", words)
        left = [d for d in ("bin/glyd", "bin/glyd-engine", "bin/glyd-store", "share/glyd/cli") if os.path.lexists(os.path.join(home, ".local", d))]
        check(not left, f"{shell}: --uninstall leaves nothing of its own", f"{left}\n{words}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("version")
    ap.add_argument("--says")
    ap.add_argument("--files")
    ap.add_argument("--ref")
    a = ap.parse_args()
    if not os.environ.get("GITHUB_ACTIONS"):
        sys.exit("person_installs: this writes the account's PATH and installs into its home folder; it runs on a workflow's runner (GITHUB_ACTIONS=1 says that a machine is as good as one)")
    env = dict(os.environ)
    env["GLYD_VERSION"] = a.version
    # (the install ends on the command to type: what a chat needs is not here)
    env["GLYD_NO_START"] = "1"
    if a.files:
        folder = os.path.abspath(a.files)
        env["GLYD_RELEASE_URL"] = folder if WINDOWS else "file://" + folder
    if a.ref:
        env["GLYD_VERIFY_REF"] = a.ref
    (on_windows if WINDOWS else on_unix)(a.version, a.says or a.version, env)
    print(f"a person installs: {checks - failed} of {checks} as wanted")
    return 1 if failed or not checks else 0


if __name__ == "__main__":
    sys.exit(main())
