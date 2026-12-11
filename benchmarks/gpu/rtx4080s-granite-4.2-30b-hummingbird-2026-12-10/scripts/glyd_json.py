#!/usr/bin/env python3
"""The hummingbird directory's glyd.json, rebuilt from its parts in glyd-json/ (kept in parts so that no data file of the record nears the tree's
64 KB): manifest.json (the record less its coded matrices and its files), the matrices a file each 16 decoder layers (mats-layers-*.json, in
order) and files.json. Writes it to the standard output, byte for byte the file the pack wrote.
usage: glyd_json.py [RECORD_DIR] > glyd.json"""
import glob
import json
import os
import sys

parts = os.path.join(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), "glyd-json")
record = json.load(open(os.path.join(parts, "manifest.json")))
record["dense"]["mats"] = [m for f in sorted(glob.glob(os.path.join(parts, "mats-layers-*.json"))) for m in json.load(open(f))]
record["dense"]["files"] = json.load(open(os.path.join(parts, "files.json")))
sys.stdout.write(json.dumps(record) + "\n")
