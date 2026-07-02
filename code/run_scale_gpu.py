#!/usr/bin/env python3
"""[npj 확장 R3] 31개국 스케일 — zero-shot(3모델) + 무학습 보정(conformal width) + 멀티-TSFM 앙상블.
누출 방지: 보정 scale은 test 이전 calibration 구간에서만 적합.
사용법: python3 run_scale_gpu.py --data ~/lora/fluenso_master.csv --outdir ~/lora/Step4
"""
import argparse,time,warnings,numpy as np,pandas as pd,torch
warnings.filterwarnings("ignore")
from chronos import BaseChronosPipeline
COUNTRIES=['EGY','IRN','MDG','ZAF','SEN','CIV','GHA','ZMB','COD','JOR','CMR','UGA','TZA','NER','TGO',
 'IRQ','TUN','NGA','KEN','BFA','MLI','ETH','MUS','MAR','RWA','MOZ','CAF','LBN','DZA','SYR','SLE']
MODELS={"small":"amazon/chronos-bolt-small","base":"amazon/chronos-bolt-base","c2":"amazon/chronos-2"}
H=[1,2,3,4]; NTEST=20; NCAL=20
QL=np.array([0.01,0.025]+list(np.round(np.arange(0.05,0.95,0.05),3))+[0.95,0.975,0.99])
DEV="cuda" if torch.cuda.is_available() else "cpu"
def load(iso,df):
    s=df[df["iso3"]==iso].sort_values("date")
    return np.log1p(s[["H1N1","H3N2","B_tot"]].fillna(0).sum(axis=1).values.astype(float))
def wis(y,qv):
    qv=np.sort(qv); m=qv[np.argmin(np.abs(QL-0.5))]; tot=0.5*abs(y-m); K=0
    for a in sorted({round(2*q,3) for q in QL if q<0.5}):
        lo=qv[np.argmin(np.abs(QL-a/2))]; hi=qv[np.argmin(np.abs(QL-(1-a/2)))]
        tot+=(a/2)*((hi-lo)+(2/a)*(lo-y)*(y<lo)+(2/a)*(y-hi)*(y>hi)); K+=1
    return tot/(K+0.5)
def cov95(y,qv): qv=np.sort(qv); return int(qv[np.argmin(np.abs(QL-0.025))]<=y<=qv[np.argmin(np.abs(QL-0.975))])
def scale_q(qv,s): qv=np.sort(qv); m=qv[np.argmin(np.abs(QL-0.5))]; return m+s*(qv-m)
def fit_scale(Q,Y):  # Q:[n,nq], Y:[n]
    best=(1.0,1e18)
    for s in np.arange(0.5,3.01,0.1):
        w=np.mean([wis(Y[i],scale_q(Q[i],s)) for i in range(len(Y))])
        if w<best[1]: best=(round(float(s),2),w)
    return best[0]
def predict_all(pipe,y,origins):
    ctxs=[torch.tensor(y[:o],dtype=torch.float32) for o in origins]
    out=pipe.predict_quantiles(inputs=ctxs,prediction_length=max(H),quantile_levels=list(QL))
    q=out[0] if isinstance(out,tuple) else out
    if isinstance(q,(list,)):  # chronos-2: list per item
        arr=np.stack([np.asarray(t.float().cpu()) for t in q])
    else:
        arr=np.asarray(q.float().cpu())
    if arr.ndim==4: arr=arr[:,0]      # [n,1,?,?]->[n,?,?]
    nq=len(QL); hh=max(H)
    if arr.ndim==3 and arr.shape[1]==nq and arr.shape[2]==hh:
        arr=arr.transpose(0,2,1)          # [n,nq,h] -> [n,h,nq] (축 방향 정규화)
    return arr  # [n_origins, h, nq]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",required=True); ap.add_argument("--outdir",default=".")
    a=ap.parse_args(); df=pd.read_csv(a.data); print("device:",DEV,"| countries:",len(COUNTRIES))
    # origins per country
    info={}
    for iso in COUNTRIES:
        y=load(iso,df); n=len(y); et=n-NTEST; ec=et-NCAL
        test_or=list(range(et,n-max(H))); cal_or=[o for o in range(ec,et) if o+max(H)<=et]
        info[iso]=(y,cal_or,test_or)
    # 모델별 예측 저장
    preds={}  # preds[(iso,mtag)] = (calQ[n,h,nq], testQ[n,h,nq])
    t0=time.time()
    for mtag,mid in MODELS.items():
        pipe=BaseChronosPipeline.from_pretrained(mid,device_map=DEV) if mtag=="c2" else \
             BaseChronosPipeline.from_pretrained(mid,device_map=DEV,torch_dtype=torch.float32)
        for iso in COUNTRIES:
            y,cal_or,test_or=info[iso]
            preds[(iso,mtag)]=(predict_all(pipe,y,cal_or),predict_all(pipe,y,test_or))
        del pipe; torch.cuda.empty_cache() if DEV=="cuda" else None
        print(f"  model {mtag} done ({time.time()-t0:.0f}s)")
    # 보정 + 앙상블 + 평가
    rows=[]
    for iso in COUNTRIES:
        y,cal_or,test_or=info[iso]
        # seasonal naive (test)
        for j,o in enumerate(test_or):
            res=np.array([y[t]-y[t-52] for t in range(52,o)]) if o>52 else np.array([0.0])
            for hi,h in enumerate(H):
                base=y[o-52+h-1] if o>=52 else y[o-1]; qv=base+np.quantile(res,QL)
                rows.append(dict(country=iso,method="seasonal_naive",h=h,wis=wis(y[o+h-1],qv),cov=cov95(y[o+h-1],qv)))
        # per-model raw + calibrated (per horizon scale)
        ens_cal_test=np.zeros((len(test_or),len(H),len(QL))); ens_raw_test=np.zeros_like(ens_cal_test)
        for mtag in MODELS:
            calQ,testQ=preds[(iso,mtag)]
            for hi,h in enumerate(H):
                # raw
                for j,o in enumerate(test_or):
                    rows.append(dict(country=iso,method=f"{mtag}_raw",h=h,wis=wis(y[o+h-1],testQ[j,hi]),cov=cov95(y[o+h-1],testQ[j,hi])))
                # calibrated: fit scale on calib (this horizon)
                Ycal=np.array([y[o+h-1] for o in cal_or]); s=fit_scale(calQ[:,hi],Ycal)
                for j,o in enumerate(test_or):
                    cq=scale_q(testQ[j,hi],s)
                    rows.append(dict(country=iso,method=f"{mtag}_cal",h=h,wis=wis(y[o+h-1],cq),cov=cov95(y[o+h-1],cq)))
                    ens_cal_test[j,hi]+=np.sort(cq)/len(MODELS); ens_raw_test[j,hi]+=np.sort(testQ[j,hi])/len(MODELS)
        # ensemble raw + ensemble calibrated(평균 후 추가 scale)
        # ensemble calibrated scale fit on calib ensemble
        for hi,h in enumerate(H):
            calE=np.mean([np.sort(preds[(iso,m)][0][:,hi],axis=1) for m in MODELS],axis=0)
            Ycal=np.array([y[o+h-1] for o in cal_or]); se=fit_scale(calE,Ycal)
            for j,o in enumerate(test_or):
                er=ens_raw_test[j,hi]; ec=scale_q(np.mean([np.sort(preds[(iso,m)][1][j,hi]) for m in MODELS],axis=0),se)
                rows.append(dict(country=iso,method="ens_raw",h=h,wis=wis(y[o+h-1],er),cov=cov95(y[o+h-1],er)))
                rows.append(dict(country=iso,method="ens_cal",h=h,wis=wis(y[o+h-1],ec),cov=cov95(y[o+h-1],ec)))
    out=pd.DataFrame(rows); out.to_csv(f"{a.outdir}/scale_raw.csv",index=False)
    summ=out.groupby("method").agg(meanWIS=("wis","mean"),cov95=("cov","mean")).round(4).sort_values("meanWIS")
    print("\n=== 전체 평균 (31국) ==="); print(summ.to_string())
    summ.to_csv(f"{a.outdir}/scale_summary.csv"); print("\nSaved scale_raw.csv / scale_summary.csv  %.0fs"%(time.time()-t0))
if __name__=="__main__": main()
