#!/usr/bin/env python3
"""[A] 데이터효율 프론티어 — GPU 풀실행 (chronos-bolt-small, 시드5, 전체 sweep).
per-forecast 원자료 저장 -> Cohen's d / Bootstrap CI 산출용.
사용법: python3 run_frontier_gpu.py --data ~/lora/fluenso_master.csv --outdir ~/lora/Step4 --model amazon/chronos-bolt-small
"""
import argparse,time,types,warnings,numpy as np,pandas as pd,torch
warnings.filterwarnings("ignore")
from chronos import BaseChronosPipeline
from peft import LoraConfig,get_peft_model

TARGETS=["EGY","QAT","TUN","JOR","SAU","SYR"]
H=[1,2,3,4]; L=52; NTEST=20
SWEEP=[0,4,8,13,26,52]
SEEDS=[1,2,3,4,5]
QL=np.array([0.01,0.025]+list(np.round(np.arange(0.05,0.95,0.05),3))+[0.95,0.975,0.99])
DEV="cuda" if torch.cuda.is_available() else "cpu"

def load(iso,df):
    s=df[df["iso3"]==iso].sort_values("date")
    return np.log1p(s[["H1N1","H3N2","B_tot"]].fillna(0).sum(axis=1).values.astype(float))
def wis(y,ql,qv):
    qv=np.sort(qv); m=qv[np.argmin(np.abs(ql-0.5))]; tot=0.5*abs(y-m); K=0
    for a in sorted({round(2*q,3) for q in ql if q<0.5}):
        lo=qv[np.argmin(np.abs(ql-a/2))]; hi=qv[np.argmin(np.abs(ql-(1-a/2)))]
        tot+=(a/2)*((hi-lo)+(2/a)*(lo-y)*(y<lo)+(2/a)*(y-hi)*(y>hi)); K+=1
    return tot/(K+0.5)
def cov95(y,ql,qv):
    qv=np.sort(qv); return int(qv[np.argmin(np.abs(ql-0.025))]<=y<=qv[np.argmin(np.abs(ql-0.975))])
def snaive_rows(y,origins,iso):
    r=[]
    for o in origins:
        res=np.array([y[t]-y[t-52] for t in range(52,o)]) if o>52 else np.array([0.0])
        for h in H:
            base=y[o-52+h-1] if o>=52 else y[o-1]; qv=base+np.quantile(res,QL)
            r.append(dict(country=iso,method="seasonal_naive",seed=0,N=-1,origin=o,h=h,
                          wis=wis(y[o+h-1],QL,qv),cov95=cov95(y[o+h-1],QL,qv)))
    return r
def predict_rows(pipe,y,origins,iso,seed,N):
    ctxs=[torch.tensor(y[:o],dtype=torch.float32) for o in origins]
    q,_=pipe.predict_quantiles(inputs=ctxs,prediction_length=max(H),quantile_levels=list(QL))
    q=q.float().cpu().numpy(); r=[]
    for i,o in enumerate(origins):
        for h in H:
            yt=y[o+h-1]; r.append(dict(country=iso,method=("zero_shot" if N==0 else "lora"),
                seed=seed,N=N,origin=o,h=h,wis=wis(yt,QL,q[i,h-1]),cov95=cov95(yt,QL,q[i,h-1])))
    return r
def lora_ft(y,end,N,seed,model):
    torch.manual_seed(seed); np.random.seed(seed)
    pipe=BaseChronosPipeline.from_pretrained(model,device_map=DEV,torch_dtype=torch.float32)
    if N==0: return pipe
    blk=y[end-N-L:end]; Xc=[blk[i-L:i] for i in range(L,len(blk)-4)]
    Yt=np.array([blk[i:i+4] for i in range(L,len(blk)-4)])
    if len(Xc)<4: return pipe
    base=pipe.model; base.get_input_embeddings=types.MethodType(lambda self: torch.nn.Embedding(1,1),base)
    pipe.model=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,target_modules=["q","k","v","o"],lora_dropout=0.05,bias="none"))
    opt=torch.optim.AdamW([p for p in pipe.model.parameters() if p.requires_grad],lr=1e-3)
    ctx=torch.nn.utils.rnn.pad_sequence([torch.tensor(x,dtype=torch.float32) for x in Xc],batch_first=True).to(DEV)
    tgt=torch.tensor(Yt,dtype=torch.float32).to(DEV); pipe.model.train()
    for _ in range(60): opt.zero_grad(); o=pipe.model(context=ctx,target=tgt); o.loss.backward(); opt.step()
    pipe.model.eval(); return pipe

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",required=True); ap.add_argument("--outdir",default=".")
    ap.add_argument("--model",default="amazon/chronos-bolt-small"); a=ap.parse_args()
    print("device:",DEV,"| model:",a.model); df=pd.read_csv(a.data); rows=[]; t0=time.time()
    for iso in TARGETS:
        y=load(iso,df)
        if len(y)<140: print("skip",iso); continue
        end=max(110,len(y)-NTEST); origins=list(range(end,len(y)-max(H)))
        rows+=snaive_rows(y,origins,iso)
        for seed in SEEDS:
            for N in SWEEP:
                pipe=lora_ft(y,end,N,seed,a.model); rows+=predict_rows(pipe,y,origins,iso,seed,N)
                del pipe; torch.cuda.empty_cache() if DEV=="cuda" else None
            print(f"{iso} seed{seed} done ({time.time()-t0:.0f}s)")
    out=pd.DataFrame(rows); out.to_csv(f"{a.outdir}/frontier_raw.csv",index=False)
    agg=out.groupby(["country","method","N"]).wis.agg(["mean","std","count"]).reset_index()
    agg.to_csv(f"{a.outdir}/frontier_summary.csv",index=False)
    print(agg.to_string(index=False)); print("\nSaved frontier_raw.csv / frontier_summary.csv  %.0fs"%(time.time()-t0))
if __name__=="__main__": main()
