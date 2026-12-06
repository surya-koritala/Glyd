#!/bin/bash
# A script of scripts/ run in the work directory's out/ by Python 3.12 with the numpy of the CI cache's llama.cpp conversion environment (read only; nothing
# installed). usage: py.sh SCRIPT ARGS...
W=${W:?the work directory on the machine}
docker run --rm --memory=24g -v glyd-ci-cache:/cache:ro -v $W:/w -w /w/out -e PYTHONPATH=/cache/llama.cpp-build/convert-venv/lib/python3.12/site-packages python:3.12-slim python /w/scripts/"$@" 2>&1
