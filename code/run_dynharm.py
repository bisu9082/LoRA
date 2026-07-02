import sys,numpy as np,pandas as pd,warnings; warnings.filterwarnings("ignore")
from scipy.stats import norm
from statsmodels.tsa.statespace.sarimax import SARIMAX
df=pd.read_csv("/sessions/gallant-peaceful-carson/mnt/claude_research/fluenso/data/fluenso_master.csv")
C=['EGY','IRN','MDG','ZAF','SEN','CIV','GHA','ZMB','COD','JOR','CMR','UGA','TZA','NER','TGO','IRQ','TUN','NGA','KEN','BFA','MLI','ETH','MUS','MAR','RWA','MOZ','CAF','LBN','DZA','SYR','SLE']
H=[1,2,3,4]; NTEST=20; QL=np.array([0.01,0.025]+list(np.round(np.arange(0.05,0.95,0.05),3))+[0.95,0.975,0.99])
def load(iso):
    s=df[df.iso3==iso].sort_values("date"); return np.log1p(s[["H1N1","H3N2","B_tot"]].fillna(0).sum(axis=1).values.astype(float))
def fourier(t,K=3,P=52): return np.column_stack([f(2*np.pi*k*t/P) for k in range(1,K+1) for f in (np.sin,np.cos)])
def wis(y,qv):
    qv=np.sort(qv); m=qv[np.argmin(np.abs(QL-0.5))]; tot=0.5*abs(y-m); K=0
    for a in sorted({round(2*q,3) for q in QL if q<0.5}):
        lo=qv[np.argmin(np.abs(QL-a/2))]; hi=qv[np.argmin(np.abs(QL-(1-a/2)))]
        tot+=(a/2)*((hi-lo)+(2/a)*(lo-y)*(y<lo)+(2/a)*(y-hi)*(y>hi)); K+=1
    return tot/(K+0.5)
def cov95(y,qv): qv=np.sort(qv); return int(qv[np.argmin(np.abs(QL-0.025))]<=y<=qv[np.argmin(np.abs(QL-0.025-0.95))]) if False else int(np.sort(qv)[np.argmin(np.abs(QL-0.025))]<=y<=np.sort(qv)[np.argmin(np.abs(QL-0.975))])
s0,s1=int(sys.argv[1]),int(sys.argv[2]); rows=[]
for iso in C[s0:s1]:
    y=load(iso); n=len(y); et=n-NTEST; origins=list(range(et,n-max(H)))
    try:
        m0=SARIMAX(y[:et],exog=fourier(np.arange(et)),order=(2,1,1),enforce_stationarity=False,enforce_invertibility=False).fit(disp=False)
        for o in origins:
            res=m0.append(y[et:o],exog=fourier(np.arange(et,o)),refit=False) if o>et else m0
            fc=res.get_forecast(max(H),exog=fourier(np.arange(o,o+max(H))))
            mean=fc.predicted_mean; se=fc.se_mean
            for h in H:
                qv=mean[h-1]+norm.ppf(QL)*se[h-1]; yt=y[o+h-1]
                rows.append(dict(country=iso,method="dynharm",h=h,origin=o,wis=wis(yt,qv),cov=cov95(yt,qv)))
        print(f"{iso} ok")
    except Exception as e: print(f"{iso} FAIL {repr(e)[:80]}")
import os
pd.DataFrame(rows).to_csv(f"/sessions/gallant-peaceful-carson/mnt/claude_research/lora/results/baseline_dynharm_{s0}_{s1}.csv",index=False)
print(f"saved batch {s0}-{s1}: {len(rows)} rows")
