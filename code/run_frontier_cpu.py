#!/usr/bin/env python3
"""[B] 6국 LoRA 데이터효율 프론티어 (CPU, chronos-bolt-tiny, 다중시드).
사용법:
  python3 run_frontier_cpu.py --data /path/to/fluenso_master.csv --outdir .
"""
import argparse,json,time,types,warnings,numpy as np,pandas as pd,torch
warnings.filterwarnings("ignore")
from chronos import BaseChronosPipeline
from peft import LoraConfig,get_peft_model

TARGETS=["EGY","QAT","TUN","JOR","SAU","SYR"]
H=[1,2,3,4]; L=52; NTEST=20
SWEEP=[0,8,13,26,52]            # 0=zero-shot
SEEDS=[1,2,3]
QL=np.array([0.01,0.025]+list(np.round(np.arange(0.05,0.95,0.05),3))+[0.95,0.975,0.99])

def load(iso,df):
    s=df[df["iso3"]==iso].sort_values("date")
    return np.log1p(s[["H1N1","H3N2","B_tot"]].fillna(0).sum(axis=1).values.astype(float))
def wis(y,ql,qv):
    qv=np.sort(qv); m=qv[np.argmin(np.abs(ql-0.5))]; tot=0.5*abs(y-m); K=0
    for a in sorted({round(2*q,3) for q in ql if q<0.5}):
        lo=qv[np.argmin(np.abs(ql-a/2))]; hi=qv[np.argmin(np.abs(ql-(1-a/2)))]
        tot+=(a/2)*((hi-lo)+(2/a)*(lo-y)*(y<lo)+(2/a)*(y-hi)*(y>hi)); K+=1
    return tot/(K+0.5)
def evalp(pipe,y,origins):
    ctxs=[torch.tensor(y[:o],dtype=torch.float32) for o in origins]
    q,_=pipe.predict_quantiles(inputs=ctxs,prediction_length=max(H),quantile_levels=list(QL))
    q=q.detach().numpy(); ws=[wis(y[o+h-1],QL,q[i,h-1]) for i,o in enumerate(origins) for h in H]
    return float(np.mean(ws))
def lora_ft(y,end,N,seed,model="amazon/chronos-bolt-tiny"):
    torch.manual_seed(seed)
    pipe=BaseChronosPipeline.from_pretrained(model,device_map="cpu",torch_dtype=torch.float32)
    if N==0: return pipe
    blk=y[end-N-L:end]; Xc=[blk[i-L:i] for i in range(L,len(blk)-4)]
    Yt=np.array([blk[i:i+4] for i in range(L,len(blk)-4)])
    if len(Xc)<4: return pipe
    base=pipe.model; base.get_input_embeddings=types.MethodType(lambda self: torch.nn.Embedding(1,1),base)
    pipe.model=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,target_modules=["q","k","v","o"],lora_dropout=0.05,bias="none"))
    opt=torch.optim.AdamW([p for p in pipe.model.parameters() if p.requires_grad],lr=1e-3)
    ctx=torch.nn.utils.rnn.pad_sequence([torch.tensor(x,dtype=torch.float32) for x in Xc],batch_first=True)
    tgt=torch.tensor(Yt,dtype=torch.float32); pipe.model.train()
    for _ in range(60): opt.zero_grad(); o=pipe.model(context=ctx,target=tgt); o.loss.backward(); opt.step()
    pipe.model.eval(); return pipe

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",required=True); ap.add_argument("--outdir",default=".")
    a=ap.parse_args(); df=pd.read_csv(a.data); rows=[]; t0=time.time()
    for iso in TARGETS:
        y=load(iso,df)
        if len(y)<140: print("skip",iso); continue
        end=max(110,len(y)-NTEST); origins=list(range(end,len(y)-max(H)))
        for seed in SEEDS:
            for N in SWEEP:
                pipe=lora_ft(y,end,N,seed); w=evalp(pipe,y,origins)
                rows.append(dict(country=iso,seed=seed,N=N,meanWIS=w))
                print(f"{iso} seed{seed} N={N}: WIS={w:.4f} ({time.time()-t0:.0f}s)")
    out=pd.DataFrame(rows); out.to_csv(f"{a.outdir}/frontier_results.csv",index=False)
    agg=out.groupby(["country","N"]).meanWIS.agg(["mean","std"]).reset_index()
    agg.to_csv(f"{a.outdir}/frontier_summary.csv",index=False)
    print("\nSaved frontier_results.csv / frontier_summary.csv  total %.0fs"%(time.time()-t0))
if __name__=="__main__": main()
