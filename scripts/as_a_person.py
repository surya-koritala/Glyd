#!/usr/bin/env python3
"""A command run as a person at a terminal has it: in a terminal of its own (a pseudo console on Windows, a pty elsewhere), with keys typed as its words appear.

    python scripts/as_a_person.py [--see TEXT --type KEYS]... [--size 100x30] [--seconds 600] [--out FILE] -- COMMAND...

A program that asks whether its output is a terminal is told yes, which a pipe or a job's log is not. Each --see waits until TEXT has been shown since the one
before it, then --type sends KEYS (\\r is Enter). What the screen was sent is written to FILE as it came, and to the output with the control codes taken out.
The exit code is the command's; 124 where the seconds ran out, 125 where a TEXT was never shown. Only the standard library is used.
"""
import argparse
import os
import re
import sys
import threading
import time


def plain(raw):
    """The words of what a terminal was sent."""
    text = raw.decode("utf-8", "replace")
    text = re.sub(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)", "", text)
    # (a pseudo console moves the cursor where a program wrote spaces or a new line)
    text = re.sub(r"\x1b\[\d*C", " ", text)
    text = re.sub(r"\x1b\[\d*(?:;\d*)?H", "\n", text)
    return re.sub(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|[@-Z\\-_])", "", text).replace("\r", "")


class Unix:
    def __init__(self, command, cols, rows):
        import fcntl
        import pty
        import struct
        import termios

        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            try:
                os.execvp(command[0], command)
            except OSError as e:
                os.write(2, f"{command[0]}: {e}\n".encode())
            os._exit(127)
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    def read(self):
        try:
            return os.read(self.fd, 65536)
        except OSError:
            return b""

    def write(self, data):
        os.write(self.fd, data)

    def wait(self, seconds):
        """The exit code, or None where it still runs after so long."""
        end = time.monotonic() + seconds
        while True:
            pid, status = os.waitpid(self.pid, os.WNOHANG)
            if pid:
                return os.waitstatus_to_exitcode(status) if hasattr(os, "waitstatus_to_exitcode") else status >> 8
            if time.monotonic() >= end:
                return None
            time.sleep(0.05)

    def stop(self):
        import signal

        os.killpg(self.pid, signal.SIGKILL)

    def close(self):
        pass


class Windows:
    def __init__(self, command, cols, rows):
        import ctypes as c
        import subprocess
        from ctypes import wintypes as w

        self.c, self.w = c, w
        k = self.k = c.WinDLL("kernel32", use_last_error=True)
        k.CreatePseudoConsole.argtypes = [w.DWORD, w.HANDLE, w.HANDLE, w.DWORD, c.POINTER(c.c_void_p)]
        k.CreatePseudoConsole.restype = c.c_long
        k.ClosePseudoConsole.argtypes = [c.c_void_p]
        k.ClosePseudoConsole.restype = None
        k.CreatePipe.argtypes = [c.POINTER(w.HANDLE), c.POINTER(w.HANDLE), c.c_void_p, w.DWORD]
        k.InitializeProcThreadAttributeList.argtypes = [c.c_void_p, w.DWORD, w.DWORD, c.POINTER(c.c_size_t)]
        k.UpdateProcThreadAttribute.argtypes = [c.c_void_p, w.DWORD, c.c_size_t, c.c_void_p, c.c_size_t, c.c_void_p, c.c_void_p]
        k.ReadFile.argtypes = [w.HANDLE, c.c_void_p, w.DWORD, c.POINTER(w.DWORD), c.c_void_p]
        k.WriteFile.argtypes = [w.HANDLE, c.c_void_p, w.DWORD, c.POINTER(w.DWORD), c.c_void_p]
        k.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
        k.GetExitCodeProcess.argtypes = [w.HANDLE, c.POINTER(w.DWORD)]
        k.TerminateProcess.argtypes = [w.HANDLE, w.UINT]
        k.CloseHandle.argtypes = [w.HANDLE]

        class Startup(c.Structure):
            _fields_ = [("cb", w.DWORD), ("reserved", w.LPWSTR), ("desktop", w.LPWSTR), ("title", w.LPWSTR)]
            _fields_ += [(n, w.DWORD) for n in ("x", "y", "xs", "ys", "xc", "yc", "fill", "flags")]
            _fields_ += [("show", w.WORD), ("cb2", w.WORD), ("reserved2", c.c_void_p), ("stdin", w.HANDLE), ("stdout", w.HANDLE), ("stderr", w.HANDLE), ("attributes", c.c_void_p)]

        class Process(c.Structure):
            _fields_ = [("process", w.HANDLE), ("thread", w.HANDLE), ("pid", w.DWORD), ("tid", w.DWORD)]

        def ok(done):
            if not done:
                raise c.WinError(c.get_last_error())

        there_in, self.input, self.output, there_out = w.HANDLE(), w.HANDLE(), w.HANDLE(), w.HANDLE()
        ok(k.CreatePipe(c.byref(there_in), c.byref(self.input), None, 0))
        ok(k.CreatePipe(c.byref(self.output), c.byref(there_out), None, 0))
        self.console = c.c_void_p()
        got = k.CreatePseudoConsole(rows << 16 | cols, there_in, there_out, 0, c.byref(self.console))
        if got != 0:
            raise OSError(f"CreatePseudoConsole: {got & 0xFFFFFFFF:#x}")
        size = c.c_size_t()
        k.InitializeProcThreadAttributeList(None, 1, 0, c.byref(size))
        self.attributes = c.create_string_buffer(size.value)
        ok(k.InitializeProcThreadAttributeList(self.attributes, 1, 0, c.byref(size)))
        # (PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE)
        ok(k.UpdateProcThreadAttribute(self.attributes, 0, 0x00020016, self.console, c.sizeof(c.c_void_p), None, None))
        start = Startup()
        start.cb = c.sizeof(Startup)
        # (STARTF_USESTDHANDLES with none: else the command takes this program's own, which a job has sent to a pipe)
        start.flags = 0x100
        start.attributes = c.cast(self.attributes, c.c_void_p)
        self.made = Process()
        line = c.create_unicode_buffer(subprocess.list2cmdline(command))
        k.CreateProcessW.argtypes = [w.LPCWSTR, w.LPWSTR, c.c_void_p, c.c_void_p, w.BOOL, w.DWORD, c.c_void_p, w.LPCWSTR, c.c_void_p, c.c_void_p]
        # (EXTENDED_STARTUPINFO_PRESENT)
        ok(k.CreateProcessW(None, line, None, None, False, 0x00080000, None, None, c.byref(start), c.byref(self.made)))
        k.CloseHandle(there_in)
        k.CloseHandle(there_out)

    def read(self):
        buf, n = self.c.create_string_buffer(65536), self.w.DWORD()
        return buf.raw[: n.value] if self.k.ReadFile(self.output, buf, 65536, self.c.byref(n), None) else b""

    def write(self, data):
        self.k.WriteFile(self.input, data, len(data), self.c.byref(self.w.DWORD()), None)

    def wait(self, seconds):
        if self.k.WaitForSingleObject(self.made.process, int(seconds * 1000)) != 0:
            return None
        code = self.w.DWORD()
        self.k.GetExitCodeProcess(self.made.process, self.c.byref(code))
        return code.value

    def stop(self):
        self.k.TerminateProcess(self.made.process, 1)

    def close(self):
        # (what is still on its way to the screen is sent, then the pipe ends)
        self.k.ClosePseudoConsole(self.console)


class Next(argparse.Action):
    """--see and --type in the order they are given."""

    def __call__(self, parser, namespace, values, option=None):
        said = (getattr(namespace, "said", None) or []) + [(option, values)]
        namespace.said = said


def run(command, said=(), size="100x30", seconds=600.0, env=None, times=None):
    """`command` in a terminal of its own, with `said` as (--see or --type, text) in their order: its exit code (None where the seconds ran out), what it was sent,
    and the text that was never shown, if one was not.
    `times`: a list, which gets the seconds from the start to each --see as it was shown.
    """
    cols, rows = (int(n) for n in size.split("x"))
    began = time.monotonic()
    kept = dict(os.environ)
    if env is not None:
        os.environ.clear()
        os.environ.update(env)
    try:
        term = (Windows if os.name == "nt" else Unix)(command, cols, rows)
    finally:
        os.environ.clear()
        os.environ.update(kept)
    shown, new = bytearray(), threading.Condition()
    ended = []

    def reads():
        while True:
            data = term.read()
            with new:
                if not data:
                    ended.append(True)
                    new.notify_all()
                    return
                shown.extend(data)
                new.notify_all()
            # (a console's questions to the terminal: where the cursor is, and what it is)
            if b"\x1b[6n" in data:
                term.write(b"\x1b[1;1R")
            if b"\x1b[c" in data or b"\x1b[0c" in data:
                term.write(b"\x1b[?61c")

    reader = threading.Thread(target=reads, daemon=True)
    reader.start()
    end = time.monotonic() + seconds
    seen, missing = 0, None
    for option, value in said:
        if option == "--type":
            term.write(value.encode().decode("unicode_escape").encode("latin-1"))
            continue
        with new:
            while True:
                # (compared without the spaces: a console may break a line, or move the cursor in place of them)
                bare = re.sub(r"\s", "", plain(bytes(shown)))
                at = bare.find(re.sub(r"\s", "", value), seen)
                if at >= 0:
                    seen = at + len(re.sub(r"\s", "", value))
                    if times is not None:
                        times.append(time.monotonic() - began)
                    break
                left = end - time.monotonic()
                if ended or left <= 0 or (term.wait(0) is not None and not new.wait(2)):
                    missing = value
                    break
                new.wait(min(left, 0.5))
        if missing is not None:
            break
    code = term.wait(0 if missing is not None else max(0, end - time.monotonic()))
    if code is None:
        term.stop()
        term.wait(10)
    term.close()
    reader.join(10)
    return code, bytes(shown), missing


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        sys.exit("as_a_person: -- COMMAND... is missing")
    cut = argv.index("--")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--see", action=Next, metavar="TEXT")
    ap.add_argument("--type", action=Next, metavar="KEYS")
    ap.add_argument("--size", default="100x30")
    ap.add_argument("--seconds", type=float, default=600)
    ap.add_argument("--out")
    a = ap.parse_args(argv[:cut])
    command = argv[cut + 1 :]
    if not command:
        sys.exit("as_a_person: no command after --")
    code, shown, missing = run(command, getattr(a, "said", None) or [], a.size, a.seconds)
    if a.out:
        with open(a.out, "wb") as f:
            f.write(shown)
    sys.stdout.buffer.write((plain(shown).rstrip("\n") + "\n").encode())
    sys.stdout.flush()
    if missing is not None:
        print(f"as_a_person: never shown: {missing}", file=sys.stderr)
        return 125
    if code is None:
        print(f"as_a_person: still running after {a.seconds:g} seconds, stopped", file=sys.stderr)
        return 124
    return code


if __name__ == "__main__":
    sys.exit(main())
