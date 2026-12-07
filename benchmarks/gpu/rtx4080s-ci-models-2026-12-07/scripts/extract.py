#!/usr/bin/python3 -I
"""The `run:` bodies of named steps of a workflow file, as the job would run them: expressions of the forms
${{ inputs.X }}, ${{ inputs.X || 'D' }} and ${{ vars.X || 'D' }} replaced by the file's own default for the input (or D), one script a step,
and the job's env as an env file. usage: extract.py WORKFLOW OUTDIR JOB-or-- NAME-SUBSTRING..."""
import re, sys, os, yaml

wf, out, *names = sys.argv[1:]
d = yaml.safe_load(open(wf))
on = d.get(True) or d.get("on") or {}
defaults = {}
for k in ("workflow_call", "workflow_dispatch"):
    for n, v in ((on.get(k) or {}).get("inputs") or {}).items():
        if "default" in v:
            defaults[n] = str(v["default"])

def ev(m):
    e = m.group(1).strip()
    q = re.fullmatch(r"(inputs|vars)\.(\w+)\s*\|\|\s*'([^']*)'", e)
    if q:
        return defaults.get(q.group(2), q.group(3)) if q.group(1) == "inputs" else q.group(3)
    q = re.fullmatch(r"inputs\.(\w+)", e)
    if q:
        return defaults[q.group(1)]
    q = re.fullmatch(r"vars\.(\w+)\s*\|\|\s*'([^']*)'", e)
    if q:
        return q.group(2)
    raise SystemExit(f"expression not handled: {e}")

sub = lambda s: re.sub(r"\$\{\{(.*?)\}\}", ev, str(s))
job = next(iter(d["jobs"].values()))
shell = (d.get("defaults") or {}).get("run", {}).get("shell") or (job.get("defaults") or {}).get("run", {}).get("shell")
os.makedirs(out, exist_ok=True)
env = {k: sub(v) for k, v in (job.get("env") or {}).items()}
if "inputs.archs" in open(wf).read():
    env = {k: v.replace("${{ inputs.archs }}", "89") for k, v in env.items()}
with open(os.path.join(out, "job.env"), "w") as f:
    for k, v in env.items():
        f.write(f"{k}={v}\n")
for i, n in enumerate(names):
    st = [s for s in job["steps"] if n in str(s.get("name", ""))]
    assert len(st) == 1, (n, [s.get("name") for s in st])
    s = st[0]
    body = sub(s["run"]).replace("${{ inputs.archs }}", "89")
    sh = s.get("shell") or shell or "bash-e"
    with open(os.path.join(out, f"{i:02d}.sh"), "w") as f:
        f.write(body)
    with open(os.path.join(out, f"{i:02d}.name"), "w") as f:
        f.write(f"{sub(s['name'])} [{'bash -eo pipefail' if sh == 'bash' else 'bash -e'}]\n")
    with open(os.path.join(out, f"{i:02d}.shell"), "w") as f:
        f.write("pipefail" if sh == "bash" else "plain")
