import hashlib,hmac,json,os,threading,time,urllib.request
P=8000; S=open(os.path.expanduser("~/.local/state/glyd/service.secret"),"rb").read().strip()
def call(m,p,d=None,auth=False):
    b=json.dumps(d).encode() if d is not None else b""; h={"content-type":"application/json"}
    if auth: ts=str(int(time.time())); h["X-Glyd-Auth"]=ts+"."+hmac.new(S,b"\0".join([b"glyd-control",str(P).encode(),m.encode(),p.encode(),ts.encode(),hashlib.sha256(b).hexdigest().encode()]),hashlib.sha256).hexdigest()
    try: r=urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{P}{p}",b or None,h,method=m),timeout=600); return r.status,json.load(r),dict(r.headers)
    except urllib.error.HTTPError as e: return e.code,e.read().decode()[:500],dict(e.headers)
def ask(): s,d,h=call("POST","/v1/completions",dict(model="m",prompt="The capital of France is",max_tokens=24,temperature=0)); return s,(d["choices"][0]["text"],d.get("weight_version"),h.get("X-Glyd-Weight-Version")) if s==200 else d
U="/v1/glyd/update_weights"
print("first",ask()); print("no secret",call("POST",U,{"path":"base"})[:2]); print("outside",call("POST",U,{"path":"../hf"},True)[:2]); print("not there",call("POST",U,{"path":"nope"},True)[:2])
r=[]; t=threading.Thread(target=lambda: r.append(call("POST","/v1/completions",dict(model="m",prompt="Once upon a time",max_tokens=1200,temperature=0,ignore_eos=True)))); t.start(); time.sleep(.6)
t0=time.time(); print("to the second set",call("POST",U,{"path":"base","weight_version":"base-1"},True)[:2],round(time.time()-t0,1),"s"); t.join(); print("the reply that ran:",r[0][0],r[0][1]["usage"]["completion_tokens"] if r[0][0]==200 else r[0][1],r[0][1].get("weight_version") if r[0][0]==200 else "")
print("second",ask()); print("pause",call("POST","/v1/glyd/pause",{},True)[:2],"asked while paused",ask()); print("resume",call("POST","/v1/glyd/resume",{},True)[:2])
print("back",call("POST",U,{"path":"chat"},True)[:2]); print("third",ask()); i=call("GET","/v1/glyd/info")[1]; print("info",i.get("weights"))
