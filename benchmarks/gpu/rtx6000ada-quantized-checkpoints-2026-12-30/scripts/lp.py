# lp.py OUT : the texts' logprobs through a server on 8011
import json,sys,urllib.request,glob
src="".join(open(f,errors="ignore").read()[:9000] for f in ["docs/serve-api.md","docs/bench.md","glyd-engine/src/eight.rs","README.md"])
T=[src[i:i+n] for i,n in ((0,9000),(9000,9000),(18000,5000),(23000,1200),(24500,400),(26000,120))]
out=[]
for t in T:
    r=urllib.request.Request("http://127.0.0.1:8011/v1/completions",json.dumps(dict(model="m",prompt=t,max_tokens=1,temperature=0,prompt_logprobs=5)).encode(),{"content-type":"application/json"})
    d=json.load(urllib.request.urlopen(r,timeout=300))
    out.append(d["choices"][0].get("prompt_logprobs") or d.get("prompt_logprobs"))
json.dump(out,open(sys.argv[1],"w"))
print([len(o) for o in out])
