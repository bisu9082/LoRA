#!/usr/bin/env python3
"""[보강 R2] Chronos-2 ENSO 공변량 효과 (학습X, zero-shot 추론).
비교: Chronos-2 zero-shot(target만) vs Chronos-2 + ENSO 공변량.
누출 방지: future_covariates는 예측시점에 알려진 지연변수(oni_lag4, oni_lag8)만 사용.
사용법: python3 run_covariate_gpu.py --data ~/lora/fluenso_master.csv --outdir ~/lora/Step4
"""
import argparse,time,warnings,numpy as np,pandas as pd,torch
warnings.filterwarnings("ignore")
from chronos import BaseChronosPipeline
TARGETS=["EGY","QAT","TUN","JOR","SAU","SYR"]; H=[1,2,3,4]; NTEST=20
PAST_COV=["oni","oni_lag4","oni_lag8","ao","mei"]; FUT_COV=["oni_lag4","oni_lag8"]  # 예측시점 기지
QL=np.array([0.01,0.025]+list(np.round(np.arange(0.05,0.95,0.05),3))+[0.95,0.975,0.99])
DEV="cuda" if torch.cuda.is_available() else "cpu"
def load(iso,df):
    s=df[df["iso3"]==iso].sort_values("date").reset_index(drop=True)
    y=np.log1p(s[["H1N1","H3N2","B_tot"]].fillna(0).sum(axis=1).values.astype(float))
    cov={c:s[c].ffill().bfill().fillna(0).values.astype(float) for c in PAST_COV}
    return y,cov
def wis(y,ql,qv):
    qv=np.sort(qv); m=qv[np.argmin(np.abs(ql-0.5))]; tot=0.5*abs(y-m); K=0
    for a in sorted({round(2*q,3) for q in ql if q<0.5}):
        lo=qv[np.argmin(np.abs(ql-a/2))]; hi=qv[np.argmin(np.abs(ql-(1-a/2)))]
        tot+=(a/2)*((hi-lo)+(2/a)*(lo-y)*(y<lo)+(2/a)*(y-hi)*(y>hi)); K+=1
    return tot/(K+0.5)
def cov95(y,ql,qv): qv=np.sort(qv); return int(qv[np.argmin(np.abs(ql-0.025))]<=y<=qv[np.argmin(np.abs(ql-0.975))])
def getq(out_q,i,h):
    a=np.asarray(out_q[i].float().cpu())
    if a.ndim==3: a=a[0]
    return a[h-1]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",required=True); ap.add_argument("--outdir",default=".")
    a=ap.parse_args(); df=pd.read_csv(a.data)
    pipe=BaseChronosPipeline.from_pretrained("amazon/chronos-2",device_map=DEV)
    rows=[]; t0=time.time()
    for iso in TARGETS:
        y,cov=load(iso,df); n=len(y); origins=list(range(n-NTEST,n-max(H)))
        # 조건1: zero-shot (target만)
        zin=[{"target":y[:o]} for o in origins]
        zq,_=pipe.predict_quantiles(inputs=zin,prediction_length=max(H),quantile_levels=list(QL))
        # 조건2: + ENSO 공변량
        cin=[{"target":y[:o],
              "past_covariates":{c:cov[c][:o] for c in PAST_COV},
              "future_covariates":{c:cov[c][o:o+max(H)] for c in FUT_COV}} for o in origins]
        cq,_=pipe.predict_quantiles(inputs=cin,prediction_length=max(H),quantile_levels=list(QL))
        for i,o in enumerate(origins):
            for h in H:
                yt=y[o+h-1]
                rows.append(dict(country=iso,method="c2_zeroshot",origin=o,h=h,wis=wis(yt,QL,getq(zq,i,h)),cov95=cov95(yt,QL,getq(zq,i,h))))
                rows.append(dict(country=iso,method="c2_cov",origin=o,h=h,wis=wis(yt,QL,getq(cq,i,h)),cov95=cov95(yt,QL,getq(cq,i,h))))
        print(f"{iso} done ({time.time()-t0:.0f}s)")
    out=pd.DataFrame(rows); out.to_csv(f"{a.outdir}/covariate_raw.csv",index=False)
    summ=out.groupby(["country","method"]).wis.mean().unstack().round(4)
    summ["cov_minus_zs"]=(summ["c2_cov"]-summ["c2_zeroshot"]).round(4)
    summ["cov_rel_%"]=(100*summ["cov_minus_zs"]/summ["c2_zeroshot"]).round(1)
    print("\n=== Chronos-2: 공변량 효과 (mean WIS) ==="); print(summ.to_string())
    summ.to_csv(f"{a.outdir}/covariate_summary.csv"); print("\nsaved covariate_raw.csv / covariate_summary.csv  %.0fs"%(time.time()-t0))
if __name__=="__main__": main()
