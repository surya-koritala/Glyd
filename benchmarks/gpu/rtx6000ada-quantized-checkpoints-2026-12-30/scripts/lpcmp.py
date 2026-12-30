import json,sys,math
a,b=[json.load(open(p)) for p in sys.argv[1:3]]
def ent(e): # {tok:{logprob,rank}}
    it=[(k,v["logprob"] if isinstance(v,dict) else v,(v.get("rank") if isinstance(v,dict) else None)) for k,v in e.items()]
    return {k:l for k,l,_ in it}, max(it,key=lambda x:x[1])[0]
for x,y in zip(a,b):
    same=n=0;nx=ny=kl=0
    for p,q in zip(x,y):
        if not p or not q: continue
        (P,tp),(Q,tq)=ent(p),ent(q); n+=1; same+=tp==tq
        k=next(iter(P)); 
        c=[t for t in P if t in Q]; kl+=sum(math.exp(P[t])*(P[t]-Q[t]) for t in c)
        nx+=-P[c[0]] if c else 0; ny+=-Q[c[0]] if c else 0
    print(f"{n} tokens: same {same/n:.4f}, top-5 KL ~{kl/n:.4f}, nll first common {nx/n:.4f} {ny/n:.4f}")
