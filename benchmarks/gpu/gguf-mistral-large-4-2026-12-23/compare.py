"""compare.py: some rows of each kind of tensor of Mistral Large 4's GGUF against the release's, by ranges of both (53 MB in all), with the mapping
of the engine's row `mistral-large4` (glyd-engine/src/gguf_arch.rs) written out again here. Needs numpy; run with `python3 -I`."""
import json, struct, sys, urllib.request, re, math, time, concurrent.futures as cf
import numpy as np
R="mistralai/Mistral-Large-4-1T-A52B"; G="ggml-org/Mistral-Large-4-1T-A52B-GGUF"; P="BF16/Mistral-Large-4-1T-A52B-BF16-%05d-of-00043.gguf"
N=[0]; SH={}
def get(repo, path, a, b):
    for t in range(6):
        try:
            N[0]+=b-a
            q=urllib.request.Request(f"https://huggingface.co/{repo}/resolve/main/{path}", headers={"User-Agent":"python","Range":f"bytes={a}-{b-1}"})
            r=urllib.request.urlopen(q, timeout=90); assert r.status==206; d=r.read(); assert len(d)==b-a; return d
        except urllib.error.HTTPError as e:
            if e.code!=429 or t==5: raise
            time.sleep(3*2**t)
def ghead(i):
    n=1<<17
    while True:
        b=get(G,P%i,0,n)
        try: return parse(b)
        except (struct.error, IndexError): n*=4
def parse(b):
    o=8; nt,nk=struct.unpack_from("<QQ",b,o); o=24; kv={}
    F={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
    def s():
        nonlocal o
        l,=struct.unpack_from("<Q",b,o); o+=8
        if o+l>len(b): raise IndexError
        v=b[o:o+l]; o+=l; return v.decode("utf8","replace")
    def val(t):
        nonlocal o
        if t==8: return s()
        if t==9:
            e,n=struct.unpack_from("<IQ",b,o); o+=12
            return [val(e) for _ in range(n)]
        f="<"+F[t]; v,=struct.unpack_from(f,b,o); o+=struct.calcsize(f); return v
    for _ in range(nk):
        k=s(); t,=struct.unpack_from("<I",b,o); o+=4; kv[k]=val(t)
    ts={}
    for _ in range(nt):
        n=s(); d,=struct.unpack_from("<I",b,o); o+=4; dims=struct.unpack_from("<%dQ"%d,b,o); o+=8*d; ty,off=struct.unpack_from("<IQ",b,o); o+=12; ts[n]=(dims,ty,off)
    al=kv.get("general.alignment",32); return kv,ts,(o+al-1)//al*al
with cf.ThreadPoolExecutor(6) as ex: heads=list(ex.map(ghead,range(1,44)))
kv=heads[0][0]; T={n:(i+1,)+t+(h[2],) for i,h in enumerate(heads) for n,t in h[1].items()}
A="mistral-large4."; print("file:",len(T),"tensors, types",sorted({t[2] for t in T.values()}))
M=json.loads(urllib.request.urlopen(f"https://huggingface.co/{R}/resolve/main/consolidated.safetensors.index.json",timeout=60).read())["weight_map"]; H={}
def rhead(f):
    if f not in H:
        n,=struct.unpack("<Q",get(R,f,0,8)); H[f]=(json.loads(get(R,f,8,8+n)),8+n)
    return H[f]
def e4m3(x):
    x=x.astype(np.int32); s=np.where(x&128,-1.0,1.0); e=(x>>3)&15; m=x&7
    return (s*np.where(e==0,m*2.0**-9,(1+m/8)*2.0**(e-7.0))).astype(np.float32)
def bf(b): return (np.frombuffer(b,"<u2").astype(np.uint32)<<16).view(np.float32)
def rel(name,rows=None):
    f=M[name]; h,d=rhead(f); t=h[name]; sh=t["shape"]; c=sh[-1] if sh else 1; w={"BF16":2,"F32":4,"F8_E4M3":1}[t["dtype"]]
    a=d+t["data_offsets"][0]; b=d+t["data_offsets"][1]
    if rows is not None: a,b=a+rows[0]*c*w,a+rows[1]*c*w
    x=get(R,f,a,b)
    if w==4: v=np.frombuffer(x,"<f4")
    elif w==2: v=bf(x)
    else:
        r0,r1=rows if rows is not None else (0,sh[0]); qn=name[:-len("weight")]+"qscale_weight"; qs=rhead(M[qn])[0][qn]["shape"]
        if name not in SH: SH[name]=1; print("   scales of",name,sh,qs)
        q=rel(qn); q=q.reshape(qs) if len(qs)==2 else q.reshape(1,1); v=e4m3(np.frombuffer(x,np.uint8)).reshape(-1,c)
        ri=np.arange(r0,r1); ci=np.arange(c)
        if q.size>1: q=q[(ri//128)[:,None],(ci//128)[None,:]]
        v=v*q
    return v.reshape(-1,c) if len(sh)>1 else v
def gg(name,rows=None):
    p,dims,ty,off,d=T[name]; w={0:4,30:2,1:2}[ty]; c=dims[0]; n=math.prod(dims)
    a,b=(0,n) if rows is None else (rows[0]*c,rows[1]*c)
    x=get(G,P%p,d+off+a*w,d+off+b*w); v=np.frombuffer(x,"<f4") if ty==0 else (bf(x) if ty==30 else np.frombuffer(x,"<f2").astype(np.float32))
    return v.reshape(-1,c)
def rb(v): # f32 to bf16, nearest even
    u=v.astype(np.float32).view(np.uint32); return ((u+0x7fff+((u>>16)&1))>>16<<16).astype(np.uint32).view(np.float32)
out=[]
def say(k,g,r):
    r=np.asarray(r,np.float32).reshape(-1); g=np.asarray(g,np.float32).reshape(-1)
    if g.size!=r.size: out.append((k,f"SIZE {g.size} {r.size}")); print(k,out[-1][1]); return
    e=int((g==r).sum()); q=int((g==rb(r)).sum()); print(f"{'ok ' if max(e,q)==g.size else 'BAD'} {k}: {g.size} values, equal {e}, equal rounded to bf16 {q}, largest gap {np.abs(g-r).max():.3g}",flush=True); out.append((k,max(e,q)==g.size))
def pair(g,r,n=2):
    dims=T[g][1]; rw=math.prod(dims)//dims[0]; n=min(n,rw)
    try: say(f"{g} = {r}",gg(g,(rw-n,rw)),rel(r,(rw-n,rw)) if len(dims)>1 else rel(r))
    except KeyError as e: print("MISSING",g,r,e); out.append((g,False))
for g,r in [("token_embd.weight","tok_embeddings.weight"),("output_norm.weight","norm.weight"),("output.weight","output.weight")]: pair(g,r)
al=rel("lerope.alpha"); fr=gg("rope_freqs.weight").reshape(-1); say("ln(1 / rope_freqs), rounded to the release's bf16 = lerope.alpha",rb(np.log(1/fr.astype(np.float64)).astype(np.float32)),al) if fr.size==al.size else print("rope_freqs",fr.shape,al.shape)
print("   first of each:",fr[:4],np.asarray(al).reshape(-1)[:4], "largest", float(np.abs(np.log(1/fr.astype(np.float64))-np.asarray(al,np.float64).reshape(-1)).max()) if fr.size==al.size else "")
heads_,rot,kl,vl=kv[A+"attention.head_count"],kv[A+"rope.dimension_count"],kv[A+"attention.key_length_mla"],kv[A+"attention.value_length_mla"]; pat=kv.get(A+"attention.rope_pattern"); print("heads",heads_,"rotary",rot,"key",kl,"value",vl,"pattern",pat and pat[:8], "kv source", kv[A+"attention.kv_source_map"][36:48], "indexer", kv[A+"attention.indexer.types"][:12])
S=[("attn_norm.weight","attention_norm.weight"),("ffn_norm.weight","ffn_norm.weight"),("attn_q.weight","attention.wq.weight"),("attn_output.weight","attention.wo.weight"),("attn_kv_a_mqa.weight","attention.wkv_a_with_mqa.weight"),("attn_kv_a_norm.weight","attention.kv_a_norm.weight"),("attn_ssmax.weight","attention.ssmax_scaling.s"),("attn_ssmax.bias","attention.ssmax_scaling.b"),
("indexer.q_norm.weight","attention.indexer.q_input_norm.weight"),("indexer.q_norm.bias","attention.indexer.q_input_norm.bias"),("indexer.attn_q_b.weight","attention.indexer.wq_b.weight"),("indexer.ssmax.weight","attention.indexer.ssmax_scaling.s"),("indexer.ssmax.bias","attention.indexer.ssmax_scaling.b"),("indexer.attn_k.weight","attention.indexer.wk.weight"),("indexer.k_norm.weight","attention.indexer.k_norm.weight"),("indexer.k_norm.bias","attention.indexer.k_norm.bias"),("indexer.proj.weight","attention.indexer.weights_proj.weight"),
("ffn_gate_inp.weight","gate.weight"),("ffn_gate_shexp.weight","shared_experts.w1.weight"),("ffn_down_shexp.weight","shared_experts.w2.weight"),("ffn_up_shexp.weight","shared_experts.w3.weight"),("ffn_gate.weight","feed_forward.w1.weight"),("ffn_down.weight","feed_forward.w2.weight"),("ffn_up.weight","feed_forward.w3.weight")]
seen=set()
for L in (0,3,38,71):
    for g,r in S:
        a,b=f"blk.{L}.{g}",f"layers.{L}.{r}"
        if (a in T)!=(b in M): print("ONE SIDE ONLY",a,a in T,b,b in M); out.append((a,False))
        elif a in T: pair(a,b); seen.add(g)
    # kv_b: of a head its key rows (turned), then its value rows
    w=f"layers.{L}.attention.wkv_b.weight"; h,_=rhead(M[w]); rr,rk=h[w]["shape"]; ks=T[f"blk.{L}.attn_k_b.weight"][1]; vs=T[f"blk.{L}.attn_v_b.weight"][1]; per=rr//heads_; hd=heads_-1
    print(f"   layer {L}: kv_b {rr} x {rk}, a head {per}; stored k {ks}, v {vs}; rope pattern {pat[L] if pat else None}")
    x=rel(w,(hd*per,(hd+1)*per)); k=per-vl
    say(f"blk.{L}.attn_k_b.weight, head {hd}",gg(f"blk.{L}.attn_k_b.weight",(hd*rk,(hd+1)*rk)),x[:k].T); say(f"blk.{L}.attn_v_b.weight, head {hd}",gg(f"blk.{L}.attn_v_b.weight",(hd*vl,(hd+1)*vl)),x[k:])
    if L>0:
        for g,r in (("ffn_gate_exps","w1"),("ffn_down_exps","w2"),("ffn_up_exps","w3")):
            d=T[f"blk.{L}.{g}.weight"][1]
            for E in (0,d[2]-1): say(f"blk.{L}.{g}.weight, expert {E} of {d[2]}",gg(f"blk.{L}.{g}.weight",(E*d[1],E*d[1]+2)),rel(f"layers.{L}.experts.{E}.{r}.weight",(0,2)))
print("kinds seen",len(seen),"not seen",[g for g,_ in S if g not in seen]); print("RESULT",sum(1 for _,o in out if o is True),"equal,",[k for k,o in out if o is not True],"not;",N[0]>>20,"MB read")
