#!/usr/bin/env python3
"""The table of the loads' records (load-modes/*.jsonl, a file a round): for each load mode and state of the page cache before the load, the load times, the time a
token and what the load left. usage: lm_summary.py FILE..."""
import json
import statistics
import sys

rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
gib = lambda b: f"{b / 2**30:.2f}"


def span(xs, digits=2):
    xs = sorted(xs)
    return f"median {statistics.median(xs):.{digits}f}, {xs[0]:.{digits}f} to {xs[-1]:.{digits}f}, n={len(xs)}"


for mode in ("auto", "mmap", "lock", "direct"):
    for state in ("cold", "warm"):
        rs = [r for r in rows if r["mode"] == mode and r["page_cache_before_load"] == state]
        if not rs:
            continue
        kb = lambda k: [int(r["proc_status"][k].split()[0]) / 1024 for r in rs]
        print(f"{mode}, page cache {state} before the load ({len(rs)} loads; load average {min(r.get('load_average', 0) for r in rs):.1f} to {max(r.get('load_average', 0) for r in rs):.1f}):")
        print(f"  ready in, s: {span([r['load_s'] for r in rs])}  [{' '.join(f'{x:.2f}' for x in sorted(r['load_s'] for r in rs))}]")
        print(f"  ms a token (two replies of 128 tokens a load): {span([x for r in rs for x in r['ms_per_token']], 3)}")
        print(f"  the files' bytes in the page cache, GiB: before {gib(min(r['before']['files'][1] for r in rs))} to {gib(max(r['before']['files'][1] for r in rs))}, "
              f"after the load {gib(min(r['after']['files'][1] for r in rs))} to {gib(max(r['after']['files'][1] for r in rs))}, "
              f"after the stop {gib(min(r['after_stop']['files'][1] for r in rs))} to {gib(max(r['after_stop']['files'][1] for r in rs))} (of {gib(rs[0]['before']['files'][0])})")
        print(f"  the server's memory, MiB: VmRSS {span(kb('VmRSS'), 0)}; RssFile {span(kb('RssFile'), 0)}; VmLck {span(kb('VmLck'), 0)}")
        print(f"  the container's file pages (memory.stat file), GiB: {gib(min(r['container_memory_stat']['file'] for r in rs))} to {gib(max(r['container_memory_stat']['file'] for r in rs))}")
        print(f"  /v1/glyd/info load: {json.dumps({k: sorted({json.dumps(r['info_load'][k]) for r in rs}) for k in ('uncached', 'lock', 'locked_bytes', 'lock_refused_bytes', 'pinned_bytes', 'warnings')})}")
