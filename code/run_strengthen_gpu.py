#!/usr/bin/env python3
"""[보강 R1] 검증셋 기반 하이퍼파라미터 선택 + 모델 스케일(bolt-small/base).
- 시간분할: train(<end_val) / validation(val origins) / test(test origins). 누출 없음.
- 각 (country,model,N): 검증셋 WIS로 (rank,lr) 선택 → 테스트셋에서 5시드 평가.
사용법: python3 run_strengthen_gpu.py --data ~/lora/fluenso_master.csv --outdir ~/lora/Step4
"""
import argparse,time,types,warnings,numpy as np,pandas as pd,torch
warnings.filterwarnings("ignore")
from chronos import BaseChronosPipeline
from peft import LoraConfig,get_peft_model
TARGETS=["EGY","QAT","TUN","JOR","SAU","SYR"]; MODELS=["amazon/chronos-bolt-small","amazon/chronos-bolt-base"]
H=[1,2,3,4]; L=52; NTEST=20; NVAL=20; NS=[26,52]
GRID=[(r,lr) for r in (4,8,16) for lr in (1e-4,3e-4)]; SEEDS=[1,2,3,4,5]; EPOCHS=60
QL=np.array([0.01,0.025]+list(np.round(np.arange(0.05,0.95,0.05),3))+[0.95,0.975,0.99])
DEV="cuda" if torch.cuda.is_available() else "cpu"
def load(iso,df):
    s=df[df["iso3"]==iso].sort_values("date"); return np.log1p(s[["H1N1","H3N2","B_tot"]].fillna(0).sum(axis=1).values.astype(float))
def wis(y,ql,qv):
    qv=np.sort(qv); m=qv[np.argmin(np.abs(ql-0.5))]; tot=0.5*abs(y-m); K=0
    for a in sorted({round(2*q,3) for q in ql if q<0.5}):
        lo=qv[np.argmin(np.abs(ql-a/2))]; hi=qv[np.argmin(np.abs(ql-(1-a/2)))]
        tot+=(a/2)*((hi-lo)+(2/a)*(lo-y)*(y<lo)+(2/a)*(y-hi)*(y>hi)); K+=1
    return tot/(K+0.5)
def cov95(y,ql,qv): qv=np.sort(qv); return int(qv[np.argmin(np.abs(ql-0.025))]<=y<=qv[np.argmin(np.abs(ql-0.975))])
def predict(pipe,y,origins):
    ctxs=[torch.tensor(y[:o],dtype=torch.float32) for o in origins]
    q,_=pipe.predict_quantiles(inputs=ctxs,prediction_length=max(H),quantile_levels=list(QL)); return q.float().cpu().numpy()
def mean_wis(pipe,y,origins):
    q=predict(pipe,y,origins); return float(np.mean([wis(y[o+h-1],QL,q[i,h-1]) for i,o in enumerate(origins) for h in H]))
def lora_ft(y,end,N,seed,model,rank,lr):
    torch.manual_seed(seed); np.random.seed(seed)
    pipe=BaseChronosPipeline.from_pretrained(model,device_map=DEV,torch_dtype=torch.float32)
    blk=y[end-N-L:end]; Xc=[blk[i-L:i] for i in range(L,len(blk)-4)]; Yt=np.array([blk[i:i+4] for i in range(L,len(blk)-4)])
    if len(Xc)<4: return pipe
    base=pipe.model; base.get_input_embeddings=types.MethodType(lambda self: torch.nn.Embedding(1,1),base)
    pipe.model=get_peft_model(base,LoraConfig(r=rank,lora_alpha=2*rank,target_modules=["q","k","v","o"],lora_dropout=0.05,bias="none"))
    opt=torch.optim.AdamW([p for p in pipe.model.parameters() if p.requires_grad],lr=lr)
    ctx=torch.nn.utils.rnn.pad_sequence([torch.tensor(x,dtype=torch.float32) for x in Xc],batch_first=True).to(DEV)
    tgt=torch.tensor(Yt,dtype=torch.float32).to(DEV); pipe.model.train()
    for _ in range(EPOCHS): opt.zero_grad(); o=pipe.model(context=ctx,target=tgt); o.loss.backward(); opt.step()
    pipe.model.eval(); return pipe
def snaive_rows(y,origins,iso,model):
    r=[]
    for o in origins:
        res=np.array([y[t]-y[t-52] for t in range(52,o)]) if o>52 else np.array([0.0])
        for h in H:
            base=y[o-52+h-1] if o>=52 else y[o-1]; qv=base+np.quantile(res,QL)
            r.append(dict(country=iso,model=model,N=-1,method="seasonal_naive",rank=0,lr=0,seed=0,origin=o,h=h,
                          wis=wis(y[o+h-1],QL,qv),cov95=cov95(y[o+h-1],QL,qv)))
    return r
def pred_rows(pipe,y,origins,iso,model,N,method,rank,lr,seed):
    q=predict(pipe,y,origins)
    return [dict(country=iso,model=model,N=N,method=method,rank=rank,lr=lr,seed=seed,origin=o,h=h,
                 wis=wis(y[o+h-1],QL,q[i,h-1]),cov95=cov95(y[o+h-1],QL,q[i,h-1])) for i,o in enumerate(origins) for h in H]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",required=True); ap.add_argument("--outdir",default=".")
    a=ap.parse_args(); df=pd.read_csv(a.data); print("device:",DEV); rows=[]; sel=[]; t0=time.time()
    for iso in TARGETS:
        y=load(iso,df); n=len(y)
        end_test=n-NTEST; end_val=end_test-NVAL
        test_or=list(range(end_test,n-max(H))); val_or=[o for o in range(end_val,end_test) if o+max(H)<end_test]
        for model in MODELS:
            mtag=model.split("-")[-1]
            zs=BaseChronosPipeline.from_pretrained(model,device_map=DEV,torch_dtype=torch.float32)
            rows+=pred_rows(zs,y,test_or,iso,mtag,0,"zero_shot",0,0,0); del zs
            rows+=snaive_rows(y,test_or,iso,mtag)
            for N in NS:
                # 검증셋에서 (rank,lr) 선택 (seed=1)
                best=None
                for (rank,lr) in GRID:
                    p=lora_ft(y,end_val,N,1,model,rank,lr); vw=mean_wis(p,y,val_or); del p
                    torch.cuda.empty_cache() if DEV=="cuda" else None
                    if best is None or vw<best[0]: best=(vw,rank,lr)
                vw,rank,lr=best; sel.append(dict(country=iso,model=mtag,N=N,sel_rank=rank,sel_lr=lr,val_wis=round(vw,4)))
                # 테스트셋 평가 (선택된 config, 5시드)
                for seed in SEEDS:
                    p=lora_ft(y,end_test,N,seed,model,rank,lr); rows+=pred_rows(p,y,test_or,iso,mtag,N,"lora_valsel",rank,lr,seed); del p
                    torch.cuda.empty_cache() if DEV=="cuda" else None
            print(f"{iso} {mtag} done ({time.time()-t0:.0f}s)")
    pd.DataFrame(rows).to_csv(f"{a.outdir}/strengthen_raw.csv",index=False)
    pd.DataFrame(sel).to_csv(f"{a.outdir}/strengthen_selected.csv",index=False)
    print(pd.DataFrame(sel).to_string(index=False)); print("\nSaved strengthen_raw.csv / strengthen_selected.csv  %.0fs"%(time.time()-t0))
if __name__=="__main__": main()
