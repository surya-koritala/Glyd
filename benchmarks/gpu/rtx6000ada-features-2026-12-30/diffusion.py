import json,sys,time,threading,urllib.request
def post(p,d):
    r=urllib.request.Request("http://127.0.0.1:8000"+p,json.dumps(d).encode(),{"content-type":"application/json"})
    try: return urllib.request.urlopen(r,timeout=300)
    except urllib.error.HTTPError as e: return e
def chat(t,**k):
    r=post("/v1/chat/completions",dict(dict(model="m",messages=[{"role":"user","content":t}],temperature=0,max_tokens=600),**k)); return r.status,json.load(r)
def say(n,x): s,d=x; print("--",n,s,(d["choices"][0]["finish_reason"],d["choices"][0]["message"].get("content"),d["choices"][0]["message"].get("tool_calls"),d["usage"]["completion_tokens"]) if s==200 else d["error"]["message"][:300])
Q="Write a Python function is_prime(n) and one line that says how it works."
a=chat(Q); say("greedy",a); b=chat(Q); print("the same again:",a[1]["choices"][0]["message"]==b[1]["choices"][0]["message"])
s=[json.loads(l[6:]) for l in post("/v1/chat/completions",dict(model="m",messages=[{"role":"user","content":Q}],temperature=0,max_tokens=600,stream=True)) if l.startswith(b"data: {")]
print("a stream:",len(s),"chunks, the same text:","".join(c["delta"].get("content") or "" for x in s for c in x["choices"])==a[1]["choices"][0]["message"]["content"])
if len(sys.argv)>1: sys.exit()
say("temperature 0.7",chat("Write two sentences about the sea.",temperature=0.7,seed=3)); say("max_tokens 10",chat("Count from 1 to 50, separated by spaces.",max_tokens=10)); say("stop",chat("Count from 1 to 20, separated by spaces.",stop=[" 9"]))
R={}; Qs=[("Capital of France? One word.","Paris"),("Capital of Japan? One word.","Tokyo"),("Capital of Italy? One word.","Rome"),("Capital of Spain? One word.","Madrid")]
T=[threading.Thread(target=lambda q=q: R.__setitem__(q[1],chat(q[0])[1]["choices"][0]["message"]["content"])) for q in Qs]; [t.start() for t in T]; [t.join() for t in T]; print("four at once:",R)
for k,v in dict(response_format={"type":"json_object"},logprobs=True,frequency_penalty=0.5,logit_bias={"5":1},min_tokens=5).items(): say(k,chat("Hi",**{k:v}))
tool=[{"type":"function","function":{"name":"get_weather","description":"The weather now","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]
say("a tool, auto",chat("What is the weather in Paris now?",tools=tool)); say("a tool, required",chat("What is the weather in Paris now?",tools=tool,tool_choice="required"))
p=[json.loads(l) for l in [post("/v1/chat/completions",dict(model="m",messages=[{"role":"user","content":"Hi"}]*1,max_tokens=5)).read()]]; print("usage",p[0].get("usage"))
