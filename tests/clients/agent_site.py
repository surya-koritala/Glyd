"""Read by every start of the container's Python (as its sitecustomize): a run of the project's tests is noted in /w/python.log, by whatever shell the agent starts it."""
import sys

if "unittest" in sys.orig_argv or any("unittest" in a or "pytest" in a for a in sys.orig_argv[1:3]):
    with open("/w/python.log", "a") as f:
        f.write(" ".join(sys.orig_argv) + "\n")
