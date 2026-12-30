# four.py MODEL OUT TEXT (docs/serve-api.md): two turns, a tool call, a long prompt, through a server on 8000; what came back is kept
import json,sys,time,urllib.request
U="http://127.0.0.1:8000/v1/"; R={}
def post(p,d):
    t=time.time(); r=urllib.request.Request(U+p,json.dumps(d).encode(),{"content-type":"application/json"}); o=json.load(urllib.request.urlopen(r,timeout=900)); return o,time.time()-t
def chat(ms,**k): return post("chat/completions",dict(model=sys.argv[1],messages=ms,seed=1,max_tokens=k.pop("max_tokens",4000),**k))
m=[{"role":"user","content":"My cat is called Biscuit and she is seven years old. In one sentence, what do cats of that age need?"}]
a,_=chat(m); R["turn1"]=a["choices"][0]; m+=[{"role":"assistant","content":a["choices"][0]["message"].get("content") or ""},{"role":"user","content":"What is my cat's name, and how old will she be in three years? Answer in one short sentence."}]
b,_=chat(m); R["turn2"]=b["choices"][0]
tool=[{"type":"function","function":{"name":"get_weather","description":"The weather now in a city","parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city"]}}}]
try:
    c,_=chat([{"role":"user","content":"What is the weather in Paris now? Use the tool."}],tools=tool); R["tool"]=c["choices"][0]
except urllib.error.HTTPError as e: R["tool"]={"error":e.read().decode()[:600]}
src=open(sys.argv[3]).read()
key="The code word of the archive is COPPER-LANTERN-41."
long=src[:14000]+"\n\n"+key+"\n\n"+src[14000:30000]
d,s=chat([{"role":"user","content":long+"\n\nWhat is the code word of the archive? Answer with the code word alone."}]); R["long"]=d["choices"][0]; R["long_usage"]=d["usage"]; R["long_seconds"]=s
json.dump(R,open(sys.argv[2],"w"),indent=1)
for k in ("turn1","turn2","tool","long"):
    x=R[k]; g=x.get("message",{}); print(k,"|",x.get("finish_reason"),"|",(g.get("content") or "")[-300:].replace("\n"," "),"|",[(t["function"]["name"],t["function"]["arguments"]) for t in g.get("tool_calls") or []], x.get("error",""))
print("long prompt",R["long_usage"],round(s,2),"s")
