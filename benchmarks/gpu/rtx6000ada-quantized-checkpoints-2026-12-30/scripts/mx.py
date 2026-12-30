import json,struct,glob,os,math
R=glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-NVFP4/snapshots/*"))[0]; M=glob.glob(os.path.expanduser("~/.cache/glyd/quantized/models--meta-models--Muse-Glimmer-1.5-30B-NVFP4/*"))[0]
def idx(d):
    o={}
    for f in glob.glob(d+"/*.safetensors"):
        fh=open(f,"rb"); n=struct.unpack("<Q",fh.read(8))[0]; h=json.loads(fh.read(n)); h.pop("__metadata__",0)
        for k,v in h.items(): o[k]=(v["dtype"],v["shape"],fh,8+n+v["data_offsets"][0])
    return o
A,B=idx(R),idx(M); bad=tot=n=0; rms=[]; ratio=[]
def e(b):
    s=-1 if b&128 else 1; x=(b>>3)&15; m=b&7; return s*(m/8*2**-6 if x==0 else (1+m/8)*2**(x-7))
for k in sorted(A):
    if not k.endswith(".weight_scale_inv"): continue
    w=k[:-10]; w=k.replace(".weight_scale_inv",".weight"); N,K=A[w][1]; d,sh,sf,so=A[k]; n+=1
    for r in [N*j//4 for j in range(4)]:
        A[w][2].seek(A[w][3]+r*K); c=A[w][2].read(K); sf.seek(so+r*sh[1]); s=sf.read(sh[1]); B[w][2].seek(B[w][3]+2*r*K); g=struct.unpack(f"<{K}H",B[w][2].read(2*K))
        v=[e(c[i])*2.0**(s[i//32]-127) for i in range(K)]; got=[struct.unpack("<f",struct.pack("<I",x<<16))[0] for x in g]
        bad+=sum(a!=b for a,b in zip(v,got)); tot+=K; q=[math.sqrt(sum(x*x for x in v[i:i+32])/32) for i in range(0,K,32)]; rms.append(math.sqrt(sum(x*x for x in v)/K)); ratio.append(max(q)/max(min(q),1e-30))
print(n,"matrices",tot,"values",bad,"differ; rms median",sorted(rms)[len(rms)//2],"max",max(rms),"loudest run over quietest, median",sorted(ratio)[len(ratio)//2])
