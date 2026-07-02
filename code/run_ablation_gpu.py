#!/usr/bin/env python3
"""[B-ablation] LoRA 하이퍼파라미터 ablation (rank x lr x N) — 'LoRA 악화=미튜닝?' 검증.
사용법: python3 run_ablation_gpu.py --data ~/lora/fluenso_master.csv --outdir ~/lora/Step4 --model amazon/chronos-bolt-small
"""
import argparse,time,types,warnings,numpy as np,pandas as pd,torch
warnings.filterwarnings("ignore")
from chronos import BaseChronosPipeline
from peft import LoraConfig,get_peft_model
TARGETS=["EGY","QAT","TUN","JOR","SAU","SYR"]; H=[1,2,3,4]; L=52; NTEST=20
NS=[26,52]; RANKS=[4,8,16,32]; LRS=[1e-4,3e-4,1e-3]; SEEDS=[1,2,3]; EPOCHS=60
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
def evalp(pipe,y,origins):
    ctxs=[torch.tensor(y[:o],dtype=torch.float32) for o in origins]
    q,_=pipe.predict_quantiles(inputs=ctxs,prediction_length=max(H),quantile_levels=list(QL))
    q=q.float().cpu().numpy(); return float(np.mean([wis(y[o+h-1],QL,q[i,h-1]) for i,o in enumerate(origins) for h in H]))
def lora_ft(y,end,N,seed,model,rank,lr):
    torch.manual_seed(seed); np.random.seed(seed)
    pipe=BaseChronosPipeline.from_pretrained(model,device_map=DEV,torch_dtype=torch.float32)
    blk=y[end-N-L:end]; Xc=[blk[i-L:i] for i in range(L,len(blk)-4)]
    Yt=np.array([blk[i:i+4] for i in range(L,len(blk)-4)])
    if len(Xc)<4: return pipe
    base=pipe.model; base.get_input_embeddings=types.MethodType(lambda self: torch.nn.Embedding(1,1),base)
    pipe.model=get_peft_model(base,LoraConfig(r=rank,lora_alpha=2*rank,target_modules=["q","k","v","o"],lora_dropout=0.05,bias="none"))
    opt=torch.optim.AdamW([p for p in pipe.model.parameters() if p.requires_grad],lr=lr)
    ctx=torch.nn.utils.rnn.pad_sequence([torch.tensor(x,dtype=torch.float32) for x in Xc],batch_first=True).to(DEV)
    tgt=torch.tensor(Yt,dtype=torch.float32).to(DEV); pipe.model.train()
    for _ in range(EPOCHS): opt.zero_grad(); o=pipe.model(context=ctx,target=tgt); o.loss.backward(); opt.step()
    pipe.model.eval(); return pipe
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",required=True); ap.add_argument("--outdir",default=".")
    ap.add_argument("--model",default="amazon/chronos-bolt-small"); a=ap.parse_args()
    print("device:",DEV,"| configs:",len(TARGETS)*len(NS)*len(RANKS)*len(LRS)*len(SEEDS)); df=pd.read_csv(a.data)
    rows=[]; t0=time.time()
    for iso in TARGETS:
        y=load(iso,df); end=max(110,len(y)-NTEST); origins=list(range(end,len(y)-max(H)))
        # zero-shot 기준
        zs=BaseChronosPipeline.from_pretrained(a.model,device_map=DEV,torch_dtype=torch.float32)
        zs_wis=evalp(zs,y,origins); del zs
        for N in NS:
            for rank in RANKS:
                for lr in LRS:
                    ws=[]
                    for seed in SEEDS:
                        p=lora_ft(y,end,N,seed,a.model,rank,lr); ws.append(evalp(p,y,origins)); del p
                        torch.cuda.empty_cache() if DEV=="cuda" else None
                    rows.append(dict(country=iso,zero_shot_WIS=round(zs_wis,4),N=N,rank=rank,lr=lr,
                        lora_WIS_mean=round(float(np.mean(ws)),4),lora_WIS_std=round(float(np.std(ws)),4),
                        beats_zs=bool(np.mean(ws)<zs_wis)))
            print(f"{iso} N={N} done ({time.time()-t0:.0f}s)")
    out=pd.DataFrame(rows); out.to_csv(f"{a.outdir}/ablation_raw.csv",index=False)
    # 국가별 best
    best=out.loc[out.groupby("country").lora_WIS_mean.idxmin()]
    best.to_csv(f"{a.outdir}/ablation_best.csv",index=False)
    print("\n=== 국가별 BEST LoRA config vs zero-shot ===")
    print(best[["country","zero_shot_WIS","N","rank","lr","lora_WIS_mean","beats_zs"]].to_string(index=False))
    print("\nbest-tuned LoRA가 zero-shot 능가:",int(best.beats_zs.sum()),"/6"," %.0fs"%(time.time()-t0))
if __name__=="__main__": main()
