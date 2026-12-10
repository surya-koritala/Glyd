#!/bin/bash
# One seed of seeds40.sh: tiny_check.py's forced checks at seed $1 against $URL; prints "seed N: PASS name ... FAIL name ...".
r=$("$V/venv/bin/python" "$V/Glyd/tests/clients/tiny_check.py" "$URL" --seed "$1" --only forced 2>&1)
echo "seed $1: $(echo "$r" | grep -E '^(PASS|FAIL) ' | tr '\n' ' ')"
