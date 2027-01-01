import json,sys,time,threading,urllib.request
def chat(t,n): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8123/v1/chat/completions",json.dumps({"model":"m","messages":[{"role":"user","content":t}],"temperature":0,"max_tokens":n,"ignore_eos":True}).encode(),{"Content-Type":"application/json"}),timeout=600))["usage"]["completion_tokens"]
qs=["Write a long story about a lighthouse keeper.","Write a long essay on the history of paper.","Write a long guide to baking bread.","Describe a walk through an old city in great detail."]
chat("hi",8)
for u in (1,4):
    best=0
    for k in range(3):
        n=[0]*u; t=time.time()
        T=[threading.Thread(target=lambda i=i: n.__setitem__(i,chat(qs[i]+" Take %d."%k,384))) for i in range(u)]; [x.start() for x in T]; [x.join() for x in T]
        best=max(best,sum(n)/(time.time()-t))
    print("%s: %d users %.1f tok/s"%(sys.argv[1],u,best),flush=True)
t=time.time(); chat(" ".join("Line %d holds %d boxes."%(i,i*37%911) for i in range(2500)),1); print("%s: a prompt of about 27,000 tokens %.1f s"%(sys.argv[1],time.time()-t),flush=True)
