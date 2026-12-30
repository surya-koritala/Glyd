# dec.py SRC_DIR MADE_DIR KIND : 8 outputs of every stored matrix decoded here by the format's published rule (no code of the engine's), against the made directory
import sys,json,struct,glob
def opn(d):
    T={}
    for f in sorted(glob.glob(d+"/*.safetensors")):
        fh=open(f,"rb"); n=struct.unpack("<Q",fh.read(8))[0]; h=json.loads(fh.read(n))
        for k,v in h.items():
            if k!="__metadata__": T[k]=(v["dtype"],v["shape"],fh,8+n+v["data_offsets"][0])
    return T
SZ={"F32":4,"U32":4,"I32":4,"BF16":2,"F16":2,"U8":1}
def vals(t,at,n):
    t[2].seek(t[3]+at*SZ[t[0]]); b=t[2].read(n*SZ[t[0]])
    if t[0]=="BF16": return [struct.unpack("<f",struct.pack("<I",u<<16))[0] for u in struct.unpack(f"<{n}H",b)]
    return list(struct.unpack("<%d%s"%(n,{"F32":"f","U32":"I","I32":"I","F16":"e"}[t[0]]),b))
def f32(x): return struct.unpack("<f",struct.pack("<f",x))[0]
def bf(x):
    u=struct.unpack("<I",struct.pack("<f",x))[0]; return ((u+0x7fff+((u>>16)&1))&0xffffffff)>>16
A,B,kind=opn(sys.argv[1]),opn(sys.argv[2]),sys.argv[3]; cfg=json.load(open(sys.argv[1]+"/config.json"))
n=bad=tot=diff=0
for k in sorted(A):
    if kind=="mlx" and k.endswith(".scales"):
        x=k[:-7]; q=cfg["quantization"]; o=q.get(x) or q; bits,g=o["bits"],o["group_size"]; N,wd=A[x+".weight"][1]; K=wd*32//bits; name=x+".weight"
        def row(r):
            w=vals(A[x+".weight"],r*wd,wd); s=vals(A[k],r*(K//g),K//g); b=vals(A[x+".biases"],r*(K//g),K//g); per=32//bits
            return [f32(f32(s[i//g]*((w[i//per]>>(bits*(i%per)))&((1<<bits)-1)))+b[i//g]) for i in range(K)]
    elif kind=="gptq" and k.endswith(".qweight"):
        x=k[:-8]; bits=cfg["quantization_config"]["bits"]; g=cfg["quantization_config"]["group_size"]; per=32//bits; words,N=A[k][1]; K=words*per; name=x+".weight"
        gi=vals(A[x+".g_idx"],0,K) if x+".g_idx" in A else [i//g for i in range(K)]; G=(K+g-1)//g
        def row(r):
            w=[vals(A[k],i*N+r,1)[0] for i in range(words)]; s=[vals(A[x+".scales"],i*N+r,1)[0] for i in range(G)]
            z=[(vals(A[x+".qzeros"],i*A[x+".qzeros"][1][1]+r//per,1)[0]>>(bits*(r%per)))&((1<<bits)-1) for i in range(G)]
            half=1<<(bits-1); sym=cfg["quantization_config"].get("sym"); z=[half if sym and v==half else v+1 for v in z]
            return [f32((((w[i//per]>>(bits*(i%per)))&((1<<bits)-1))-z[gi[i]])*s[gi[i]]) for i in range(K)]
    else: continue
    cand=[m for m in (name,name.replace("language_model.model.","model.language_model."),name.replace("language_model.lm_head","lm_head")) if m in B]
    if not cand: print("not in the made directory:",name); bad+=1; continue
    M=B[cand[0]]; n+=1
    if M[1]!=[N,K]: print("shape",name,M[1],[N,K]); bad+=1; continue
    for r in [N*j//8+(n%7)*(j<7 and N>64) for j in range(8)]:
        r=min(r,N-1); M[2].seek(M[3]+2*r*K); got=struct.unpack(f"<{K}H",M[2].read(2*K)); want=[bf(v) for v in row(r)]
        d=sum(a!=b and not (a|b)&0x7fff==0 for a,b in zip(got,want)); tot+=K; diff+=d
        if d and bad<5: print("differs",name,"output",r,d,"of",K)
        bad+=d>0
print(f"{n} matrices, 8 outputs of each, {tot} values: {diff} differ")
