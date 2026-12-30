import json,sys,urllib.request
def post(p,d,stream=False):
    r=urllib.request.Request("http://127.0.0.1:8000"+p,json.dumps(d).encode(),{"content-type":"application/json"})
    try: b=urllib.request.urlopen(r,timeout=400)
    except urllib.error.HTTPError as e: return {"error":e.read().decode()[:400]}
    return [json.loads(l[6:]) for l in b if l.startswith(b"data: {")] if stream else json.load(b)
D=sys.argv[1]; q=f"Read the file {D}/backups.txt and tell me when the backups run and what the vault is called. One sentence."
c=lambda t,**k: dict(model="m",messages=[{"role":"user","content":t}],temperature=0,max_tokens=3000,**k)
def show(n,d): print("--",n); print(json.dumps(d)[:900] if "error" in d else (d["choices"][0]["finish_reason"],d["choices"][0]["message"].get("content"),json.dumps(d.get("server_tools"))[:700]))
show("read a file",post("/v1/chat/completions",c(q)))
show("list, then read",post("/v1/chat/completions",c(f"Look in the folder {D}, find the file about printers, read it and tell me the printer's name.")))
show("a path outside the folder",post("/v1/chat/completions",c("Read the file /etc/hostname with your tool and tell me what it says.")))
show("tool_choice none",post("/v1/chat/completions",c(q,tool_choice="none")))
s=post("/v1/chat/completions",c(q,stream=True),True); print("-- a stream:",len(s),"chunks; calls told:",[x["server_tool_call"].get("status") for x in s if "server_tool_call" in x],"; text:","".join(y["delta"].get("content") or "" for x in s for y in x.get("choices",[]))[:300])
r=post("/v1/responses",dict(model="m",input=q,max_output_tokens=3000)); print("-- Responses:",[ (o["type"],(o.get("output") or "")[:80] if o["type"]=="mcp_call" else "") for o in r.get("output",[])],json.dumps(r["output"][-1])[:400] if r.get("output") else r)
own=[{"type":"function","function":{"name":"get_weather","description":"The weather now","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]
show("the client's own tool goes back to it",post("/v1/chat/completions",c("What is the weather in Paris? Use get_weather.",tools=own)))
