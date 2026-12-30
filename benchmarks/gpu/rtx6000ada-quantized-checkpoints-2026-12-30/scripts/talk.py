import json,sys,threading,urllib.request
U="http://127.0.0.1:8000/v1/chat/completions"; W=("harbour","lantern","meadow","copper")
def post(ms,mt):
    r=urllib.request.Request(U,json.dumps(dict(model="m",temperature=0,max_tokens=mt,messages=ms)).encode(),{"content-type":"application/json"}); d=json.load(urllib.request.urlopen(r,timeout=900)); c=d["choices"][0]; return c["message"].get("content") or "",c["finish_reason"],d["usage"]["completion_tokens"]
def one(i,out,mt):
    m=[{"role":"user","content":f"My word is {W[i]}. Say only: noted."}]; a=post(m,mt); m+=[{"role":"assistant","content":a[0]},{"role":"user","content":"What is my word? One word."}]; out[i]=(a[1:],post(m,mt))
for mt in (1024,4096):
    o=[None]*4; T=[threading.Thread(target=one,args=(i,o,mt)) for i in range(4)]; [t.start() for t in T]; [t.join() for t in T]; print(mt,"together",o)
o=[None]*4
for i in range(4): one(i,o,4096)
print(4096,"one by one",o)
