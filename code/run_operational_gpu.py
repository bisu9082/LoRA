#!/usr/bin/env python3
"""[npj 운영가치 R4] Chronos-2 zero-shot + seasonal naive 의 전체 예측값/관측/날짜 저장.
운영지표(조기경보 lead-time, 피크시점, 경보 의사결정가치) 계산용 원자료 생성. 학습 없음(추론만).
사용법: python3 run_operational_gpu.py --data ~/lora/fluenso_master.csv --outdir ~/lora/results
"""
import argparse,time,warnings,numpy as np,pandas as pd,torch
warnings.filterwarnings("ignore")
from chronos import BaseChronosPipeline
COUNTRIES=['EGY','IRN','MDG','ZAF','SEN','CIV','GHA','ZMB','COD','JOR','CMR','UGA','TZA','NER','TGO',
 'IRQ','TUN','NGA','KEN','BFA','MLI','ETH','MUS','MAR','RWA','MOZ','CAF','LBN','DZA','SYR','SLE']
H=[1,2,3,4]; NTEST=156  # ~3 시즌
QL=np.array([0.01,0.025]+list(np.round(np.arange(0.05,0.95,0.05),3))+[0.95,0.975,0.99])
QC=[f"q{int(round(q*1000)):03d}" for q in QL]
DEV="cuda" if torch.cuda.is_available() else "cpu"
def series(iso,df):
    s=df[df["iso3"]==iso].sort_values("date").reset_index(drop=True)
    y=np.log1p(s[["H1N1","H3N2","B_tot"]].fillna(0).sum(axis=1).values.astype(float))
    return y,s["date"].values
def predict_all(pipe,y,origins):
    ctxs=[torch.tensor(y[:o],dtype=torch.float32) for o in origins]
    out=pipe.predict_quantiles(inputs=ctxs,prediction_length=max(H),quantile_levels=list(QL))
    q=out[0] if isinstance(out,tuple) else out
    arr=np.stack([np.asarray(t.float().cpu()) for t in q]) if isinstance(q,list) else np.asarray(q.float().cpu())
    if arr.ndim==4: arr=arr[:,0]
    nq=len(QL); hh=max(H)
    if arr.ndim==3 and arr.shape[1]==nq and arr.shape[2]==hh: arr=arr.transpose(0,2,1)
    return arr  # [n,h,nq]
def snaive_q(y,o,h):
    res=np.array([y[t]-y[t-52] for t in range(52,o)]) if o>52 else np.array([0.0])
    base=y[o-52+h-1] if o>=52 else y[o-1]; return np.sort(base+np.quantile(res,QL))
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",required=True); ap.add_argument("--outdir",default=".")
    a=ap.parse_args(); df=pd.read_csv(a.data)
    pipe=BaseChronosPipeline.from_pretrained("amazon/chronos-2",device_map=DEV)
    rows=[]; t0=time.time()
    for iso in COUNTRIES:
        y,dates=series(iso,df); n=len(y); origins=list(range(max(60,n-NTEST),n-max(H)))
        cq=predict_all(pipe,y,origins)
        for i,o in enumerate(origins):
            for hi,h in enumerate(H):
                yt=y[o+h-1]; dt=dates[o+h-1]
                qc=np.sort(cq[i,hi]); rows.append(dict(country=iso,method="c2",origin=o,h=h,date=dt,y=yt,**dict(zip(QC,qc))))
                qn=snaive_q(y,o,h); rows.append(dict(country=iso,method="naive",origin=o,h=h,date=dt,y=yt,**dict(zip(QC,qn))))
        print(f"{iso} done ({time.time()-t0:.0f}s)")
    out=pd.DataFrame(rows); out.to_csv(f"{a.outdir}/operational_raw.csv",index=False)
    print(f"saved operational_raw.csv  rows={len(out)}  {time.time()-t0:.0f}s")
if __name__=="__main__": main()
