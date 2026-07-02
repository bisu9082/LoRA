import json,time,numpy as np,pandas as pd,torch,warnings
warnings.filterwarnings("ignore")
from chronos import BaseChronosPipeline
DATA="/sessions/gallant-peaceful-carson/mnt/claude_research/fluenso/data/fluenso_master.csv"
TARGETS=["EGY","QAT","JOR","TUN","SAU","SYR"]
H=[1,2,3,4]
QL=np.array([0.01,0.025]+list(np.round(np.arange(0.05,0.95,0.05),3))+[0.95,0.975,0.99])
def load(iso,df):
    s=df[df["iso3"]==iso].sort_values("date")
    pos=s[["H1N1","H3N2","B_tot"]].fillna(0).sum(axis=1).values.astype(float)
    return np.log1p(pos)
def wis(y,ql,qv):
    qv=np.sort(qv); m=qv[np.argmin(np.abs(ql-0.5))]; tot=0.5*abs(y-m); K=0
    for a in sorted({round(2*q,3) for q in ql if q<0.5}):
        lo=qv[np.argmin(np.abs(ql-a/2))]; hi=qv[np.argmin(np.abs(ql-(1-a/2)))]
        IS=(hi-lo)+(2/a)*(lo-y)*(y<lo)+(2/a)*(y-hi)*(y>hi); tot+=(a/2)*IS; K+=1
    return tot/(K+0.5)
def cov95(y,ql,qv):
    qv=np.sort(qv); lo=qv[np.argmin(np.abs(ql-0.025))]; hi=qv[np.argmin(np.abs(ql-0.975))]
    return int(lo<=y<=hi)
def snaive(hist,h):
    base=hist[-52+h-1] if len(hist)>=52 else hist[-1]
    res=np.array([hist[t]-hist[t-52] for t in range(52,len(hist))]) if len(hist)>52 else np.array([0.0])
    return base+np.quantile(res,QL)
df=pd.read_csv(DATA)
pipe=BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-tiny",device_map="cpu",torch_dtype=torch.float32)
rows=[]; t0=time.time()
NTEST=20
for iso in TARGETS:
    y=load(iso,df)
    if len(y)<140: print("skip",iso,len(y)); continue
    start=max(110,len(y)-NTEST); origins=list(range(start,len(y)-max(H)))
    ctxs=[torch.tensor(y[:o],dtype=torch.float32) for o in origins]
    q,_=pipe.predict_quantiles(inputs=ctxs,prediction_length=max(H),quantile_levels=list(QL))
    q=q.numpy()  # [n_origins, 4, nq]
    for i,o in enumerate(origins):
        for h in H:
            yt=y[o+h-1]
            # chronos
            rows.append(dict(country=iso,method="chronos_zeroshot",origin=o,h=h,y=yt,
                             wis=wis(yt,QL,q[i,h-1]),cov95=cov95(yt,QL,q[i,h-1])))
            # seasonal naive
            qv=snaive(y[:o],h)
            rows.append(dict(country=iso,method="seasonal_naive",origin=o,h=h,y=yt,
                             wis=wis(yt,QL,qv),cov95=cov95(yt,QL,qv)))
    print("done",iso,"origins",len(origins),"%.1fs"%(time.time()-t0))
out=pd.DataFrame(rows); out.to_csv("raw_results.csv",index=False)
summ=out.groupby(["country","method"]).agg(meanWIS=("wis","mean"),cov95=("cov95","mean"),n=("wis","size")).reset_index()
summ.to_csv("summary_by_country_method.csv",index=False)
print(summ.to_string(index=False)); print("TOTAL %.1fs"%(time.time()-t0))
