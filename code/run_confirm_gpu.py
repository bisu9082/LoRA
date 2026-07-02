#!/usr/bin/env python3
"""[B-confirm] 국가별 BEST LoRA config로 per-forecast 원자료 재생성 (paired CI/Cohen's d용)."""
import time,types,warnings,numpy as np,pandas as pd,torch
warnings.filterwarnings("ignore")
from chronos import BaseChronosPipeline
from peft import LoraConfig,get_peft_model
DATA_DEFAULT="/home/k9/lora/fluenso_master.csv"
# 국가별 best (N, rank, lr) — ablation 결과
BEST={"EGY":(26,16,1e-4),"QAT":(52,8,3e-4),"TUN":(52,32,3e-4),
      "JOR":(52,8,3e-4),"SAU":(52,4,3e-4),"SYR":(52,4,3e-4)}
H=[1,2,3,4]; L=52; NTEST=20; SEEDS=[1,2,3,4,5]; EPOCHS=60; MODEL="amazon/chronos-bolt-small"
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
def cov95(y,ql,qv): qv=np.sort(qv); return int(qv[np.argmin(np.abs(ql-0.025))]<=y<=qv[np.argmin(np.abs(ql-0.975))])
def rows_pred(pipe,y,origins,iso,seed,method):
    ctxs=[torch.tensor(y[:o],dtype=torch.float32) for o in origins]
    q,_=pipe.predict_quantiles(inputs=ctxs,prediction_length=max(H),quantile_levels=list(QL)); q=q.float().cpu().numpy()
    return [dict(country=iso,method=method,seed=seed,origin=o,h=h,wis=wis(y[o+h-1],QL,q[i,h-1]),cov95=cov95(y[o+h-1],QL,q[i,h-1]))
            for i,o in enumerate(origins) for h in H]
def snaive(y,origins,iso):
    r=[]
    for o in origins:
        res=np.array([y[t]-y[t-52] for t in range(52,o)]) if o>52 else np.array([0.0])
        for h in H:
            base=y[o-52+h-1] if o>=52 else y[o-1]; qv=base+np.quantile(res,QL)
            r.append(dict(country=iso,method="seasonal_naive",seed=0,origin=o,h=h,wis=wis(y[o+h-1],QL,qv),cov95=cov95(y[o+h-1],QL,qv)))
    return r
def lora_ft(y,end,N,seed,rank,lr):
    torch.manual_seed(seed); np.random.seed(seed)
    pipe=BaseChronosPipeline.from_pretrained(MODEL,device_map=DEV,torch_dtype=torch.float32)
    blk=y[end-N-L:end]; Xc=[blk[i-L:i] for i in range(L,len(blk)-4)]; Yt=np.array([blk[i:i+4] for i in range(L,len(blk)-4)])
    base=pipe.model; base.get_input_embeddings=types.MethodType(lambda self: torch.nn.Embedding(1,1),base)
    pipe.model=get_peft_model(base,LoraConfig(r=rank,lora_alpha=2*rank,target_modules=["q","k","v","o"],lora_dropout=0.05,bias="none"))
    opt=torch.optim.AdamW([p for p in pipe.model.parameters() if p.requires_grad],lr=lr)
    ctx=torch.nn.utils.rnn.pad_sequence([torch.tensor(x,dtype=torch.float32) for x in Xc],batch_first=True).to(DEV)
    tgt=torch.tensor(Yt,dtype=torch.float32).to(DEV); pipe.model.train()
    for _ in range(EPOCHS): opt.zero_grad(); o=pipe.model(context=ctx,target=tgt); o.loss.backward(); opt.step()
    pipe.model.eval(); return pipe
import argparse
ap=argparse.ArgumentParser(); ap.add_argument("--data",default=DATA_DEFAULT); ap.add_argument("--outdir",default=".")
a=ap.parse_args(); df=pd.read_csv(a.data); rows=[]; t0=time.time()
for iso,(N,rank,lr) in BEST.items():
    y=load(iso,df); end=max(110,len(y)-NTEST); origins=list(range(end,len(y)-max(H)))
    zs=BaseChronosPipeline.from_pretrained(MODEL,device_map=DEV,torch_dtype=torch.float32)
    rows+=rows_pred(zs,y,origins,iso,0,"zero_shot"); del zs
    rows+=snaive(y,origins,iso)
    for seed in SEEDS:
        p=lora_ft(y,end,N,seed,rank,lr); rows+=rows_pred(p,y,origins,iso,seed,"lora_tuned"); del p
        torch.cuda.empty_cache() if DEV=="cuda" else None
    print(f"{iso} (N={N},r={rank},lr={lr}) done {time.time()-t0:.0f}s")
pd.DataFrame(rows).to_csv(f"{a.outdir}/confirm_raw.csv",index=False); print("saved confirm_raw.csv")
