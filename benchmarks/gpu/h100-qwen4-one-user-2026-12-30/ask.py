# One user, streamed chat, the same prompts for every server. ask.py URL NAME OUT.json [KIND,...]
# Kinds: edit (a file given back with an edit), fresh (a story, nothing to copy), short, code, long. Four rounds, every round's texts its own, so that no server has seen one before: round 0 warms, rounds 1 to 3 count.
# Tokens a second after the first piece by the server's own count of the reply's tokens. An edit's answer is checked line by line against its file with the edit asked for. The replies are kept in OUT.json.
import json,re,sys,time,urllib.request
url,name,out=sys.argv[1],sys.argv[2],sys.argv[3]
kinds=sys.argv[4].split(",") if len(sys.argv)>4 else ["edit","fresh","short","code","long"]
model=json.load(urllib.request.urlopen(url+"/v1/models"))["data"][0]["id"]
words=["harbour bridge tunnel canal ferry signal depot yard","order invoice customer parcel ticket meter visit crew","sensor reading station battery alarm repair field probe","patient ward doctor sample dose shift report room"]
verbs=["get","read","load","fetch"]
def file(rnd):
  v=verbs[rnd]
  return "\n\n".join(f"def {v}_{w}(path, limit={k*7+3+rnd}):\n    \"\"\"Reads the {w} records of a file, {k*7+3+rnd} at the most.\"\"\"\n    rows = []\n    with open(path) as f:\n        for n, line in enumerate(f):\n            if n >= limit:\n                break\n            rows.append(line.rstrip().split(','))\n    total = sum(len(r) for r in rows)\n    log.info('{w}: %d rows, %d fields', len(rows), total)\n    return rows" for k,w in enumerate(words[rnd].split()))
def names(rnd): return f"{verbs[rnd]}_{words[rnd].split()[4]}",f"open_{words[rnd].split()[4]}",4*7+3+rnd
stories=["a baker who loses her sense of smell","a lighthouse keeper who finds a letter","a clockmaker asked to stop a clock","two sisters who inherit a railway station"]
shorts=["Write a detailed explanation of how tides work, for a curious teenager.","Write a detailed explanation of how a bicycle stays upright, for a curious teenager.","Write a detailed explanation of how bread rises, for a curious teenager.","Write a detailed explanation of how noise-cancelling headphones work, for a curious teenager."]
codes=["a trie with insert, search, delete and a prefix listing","an LRU cache with get, put, delete and a time-to-live","a token bucket rate limiter with acquire, try_acquire and a refill clock that can be replaced","a priority queue with push, pop, change of priority and removal"]
def log(rnd): return " ".join([f"Entry {i}: the keeper of tower {i*7%97} noted wind force {i%9} and {i*13%41} passing ships.",f"Line {i}: pump {i*11%89} ran at {i%7} bar and moved {i*17%43} barrels.",f"Record {i}: gate {i*5%83} let {i%11} lorries in and {i*19%37} vans out.",f"Note {i}: field {i*3%79} had {i%8} mm of rain and {i*23%47} birds were seen."][rnd] for i in range(150))
def ask(kind,rnd):
  if kind=="edit":
    a,b,_=names(rnd); return f"Rename the function {a} to {b} in this file and add a type annotation to its path argument. Answer with the whole file and nothing else.\n\n"+file(rnd),1200
  if kind=="fresh": return f"Write a short story of about 300 words about {stories[rnd]}.",900
  if kind=="short": return shorts[rnd],400
  if kind=="code": return f"Write a Python class for {codes[rnd]}, with docstrings and a small test at the end.",400
  return log(rnd)+"\n\nSummarise this log in five sentences, then list three questions its reader would ask about it.",400
def right(rnd,text):
  m=re.search(r"```[a-z]*\n(.*?)\n?```",text,re.S); a,b,lim=names(rnd)
  got=[l.rstrip() for l in (m.group(1) if m else text).strip().split("\n")]; want=file(rnd).split("\n")
  while got and re.match(r"(import|from) |$",got[0]): got=got[1:]
  if len(got)!=len(want): return False,f"{len(got)} lines for {len(want)}"
  for x,y in zip(got,want):
    if y.startswith(f"def {a}("):
      if not re.fullmatch(rf"def {b}\(path: ?[^,]+(, ?[^,]+\])?, limit={lim}\):",x): return False,x
    elif x!=y: return False,x
  return True,""
rows=[]
for rnd in range(4):
  for k in kinds:
    p,most=ask(k,rnd)
    body={"model":model,"messages":[{"role":"user","content":p}],"max_tokens":most,"temperature":0,"stream":True,"stream_options":{"include_usage":True},"chat_template_kwargs":{"enable_thinking":False}}
    r=urllib.request.Request(url+"/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
    t0=time.time();first=last=None;use=None;text="";thought=0;why=None
    for l in urllib.request.urlopen(r,timeout=600):
      l=l.decode().strip()
      if not l.startswith("data:") or l.endswith("[DONE]"):continue
      d=json.loads(l[5:]);use=d.get("usage") or use
      for c in d.get("choices",[]):
        why=c.get("finish_reason") or why
        x=c.get("delta",{});s=x.get("content") or "";z=x.get("reasoning_content") or x.get("reasoning") or ""
        if s or z:
          last=time.time();first=first or last;text+=s;thought+=len(z)
    n=use["completion_tokens"]
    row=dict(engine=name,round=rnd,prompt=k,prompt_tokens=use["prompt_tokens"],tokens=n,ended=why,ttft=first-t0,tps=(n-1)/(last-first),thought=thought,text=text)
    if k=="edit": row["right"],row["wrong"]=right(rnd,text)
    rows.append(row);print(json.dumps({a:b for a,b in row.items() if a!="text"}),flush=True)
    json.dump(rows,open(out,"w"),indent=1)
for k in kinds:
  c=[r for r in rows if r["prompt"]==k and r["round"]];a=sorted(r["tps"] for r in c);b=sorted(r["ttft"] for r in c)
  print(name,k,"tok/s median %.1f (%.1f-%.1f), first token %.2f s"%(a[1],a[0],a[-1],b[1]),f"right {sum(r['right'] for r in c)} of {len(c)}" if k=="edit" else "",flush=True)
