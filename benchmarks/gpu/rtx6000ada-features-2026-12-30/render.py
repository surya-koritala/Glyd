# rend.py : the same requests to the server alone (8000) and through glyd render (8080); same = equal text
import json,sys,threading,time,urllib.request
def post(port,path,d,stream=False,key=None):
    r=urllib.request.Request(f"http://127.0.0.1:{port}{path}",json.dumps(d).encode(),{"content-type":"application/json","authorization":"Bearer "+(key or {8000:"ek-render-test",8080:"ck-render-test"}[port])})
    try: b=urllib.request.urlopen(r,timeout=600)
    except urllib.error.HTTPError as e: return e.code,e.read().decode()[:300]
    if not stream: return b.status,json.load(b)
    t="";n=0;f=None
    for l in b:
        if l.startswith(b"data: ") and l.strip()!=b"data: [DONE]":
            c=json.loads(l[6:]); n+=1
            for x in c.get("choices",[]): t+=x["delta"].get("content") or ""; f=x.get("finish_reason") or f
    return n,(t,f)
def ok(name,c,x=""): print("PASS" if c else "FAIL",name,"" if c and not x else str(x)[:300])
T=[{"type":"function","function":{"name":"get_weather","description":"The weather now in a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]
def chat(q,**k): return dict(model="m",messages=[{"role":"user","content":q}],temperature=0,max_tokens=k.pop("max_tokens",1500),**k)
msg=lambda r:(r[1]["choices"][0]["message"],r[1]["choices"][0]["finish_reason"]) if r[0]==200 else r
C=[("a chat",chat("Name the three primary colours, one a line.")),("a tool call",chat("What is the weather in Paris? Use the tool.",tools=T)),("a JSON schema",chat("Give a city and its country.",response_format={"type":"json_schema","json_schema":{"name":"c","schema":{"type":"object","properties":{"city":{"type":"string"},"country":{"type":"string"}},"required":["city","country"],"additionalProperties":False}}})),("log-probabilities",chat("Say hello.",max_tokens=8,logprobs=True,top_logprobs=3)),("a stop string",chat("Count from 1 to 20, separated by spaces.",stop=["12"]))]
for n,d in C:
    a,b=post(8000,"/v1/chat/completions",d),post(8080,"/v1/chat/completions",d); A,B=msg(a),msg(b)
    s=lambda m:json.dumps([(m[0].get("content")),[(t["function"]) for t in m[0].get("tool_calls") or []],m[1]]) if isinstance(m[0],dict) else str(m)
    ok(n+": answered",a[0]==b[0]==200,(a[0],b[0],B if b[0]!=200 else "")); ok(n+": the same reply",s(A)==s(B),s(B)[:200] if s(A)==s(B) else (s(A)[:140],s(B)[:140]))
n,(t,f)=post(8080,"/v1/chat/completions",chat("Name the three primary colours, one a line.",stream=True),True); ok("a stream",f in ("stop","length") and t.strip()==(msg(post(8080,"/v1/chat/completions",C[0][1]))[0]["content"] or "").strip(),(n,t))
r=post(8080,"/v1/messages",dict(model="m",max_tokens=800,messages=[{"role":"user","content":"Say only: ready."}])); ok("Anthropic's Messages",r[0]==200,r[1]["content"][-1] if r[0]==200 else r)
r=post(8080,"/v1/responses",dict(model="m",input="Say only: ready.",max_output_tokens=800)); ok("Responses",r[0]==200,r[1]["output"][-1] if r[0]==200 else r)
o=[None]*8
def one(i): o[i]=msg(post(8080,"/v1/chat/completions",chat(f"What is {i}+{i}? The number only.")))
H=[threading.Thread(target=one,args=(i,)) for i in range(8)]; [h.start() for h in H]; [h.join() for h in H]; ok("eight at once, each its own",all(isinstance(x[0],dict) and str(2*i) in (x[0]["content"] or "") for i,x in enumerate(o)),[x[0]["content"] if isinstance(x[0],dict) else x for x in o])
r=post(8080,"/v1/chat/completions",chat("x"),key="ek-render-test"); ok("the engine's key is not a client's",r[0]==401,r)
r=post(8080,"/v1/chat/completions",dict(model="m",messages=[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}])); ok("a picture is refused in words",r[0]==400,r)
try: print("health",urllib.request.urlopen("http://127.0.0.1:8080/ready").status, [l for l in urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/metrics",headers={"authorization":"Bearer ck-render-test"})).read().decode().splitlines() if "render_engine_up" in l and l[0]!="#"])
except Exception as e: print("health",e)
