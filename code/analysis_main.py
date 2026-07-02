#!/usr/bin/env python3
"""
lora 프로젝트 — 데이터 효율 프론티어 분석 (Step 4)
저자원(MENA) 인플루엔자 예측: TSFM zero-shot vs LoRA few-shot vs baseline.

설계 (Step 3):
 - 타깃 6국(데이터 그라디언트): EGY,QAT,JOR,TUN,SAU,SYR
 - 현지데이터 sweep: 0/4/8/13/26/52주
 - baseline: seasonal-naive, SARIMA, local-only
 - 평가: WIS(주), relative WIS, coverage, Cohen's d, Bootstrap CI, seed>=5
 - leakage 방어: 엄격 시계열 분할 + rolling-origin

CPU 프로토타입: --mode proto  (baseline + Chronos-bolt zero-shot, 실측)
3090 풀실행:     --mode full   (TimesFM2.5/Chronos-2 + LoRA frontier)
"""
import argparse, json, os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

DATA = "/sessions/gallant-peaceful-carson/mnt/claude_research/fluenso/data/fluenso_master.csv"
TARGETS = ["EGY","QAT","JOR","TUN","SAU","SYR"]
SOURCE_POOL = ["USA","DEU","RUS","DNK","ESP","POL","NOR","IRL","EST","SVN"]
HORIZONS = [1,2,3,4]
SWEEP = [0,4,8,13,26,52]
QLEVELS = np.array([0.01,0.025]+list(np.round(np.arange(0.05,0.95,0.05),3))+[0.95,0.975,0.99])

# ---------- 데이터 ----------
def load_series(iso3, df):
    s = df[df["iso3"]==iso3].sort_values("date").copy()
    pos = s[["H1N1","H3N2","B_tot"]].fillna(0).sum(axis=1)
    y = np.log1p(pos.values.astype(float))   # log1p 총 양성수
    return y, s["date"].values

# ---------- WIS ----------
def wis(y_true, q_levels, q_vals):
    """단일 관측 WIS (Bracher 2021)."""
    q_vals = np.asarray(q_vals); 
    m = q_vals[np.argmin(np.abs(q_levels-0.5))]
    K = 0; tot = 0.5*abs(y_true-m)
    alphas = sorted({round(2*ql,3) for ql in q_levels if ql<0.5})
    for a in alphas:
        lo = q_vals[np.argmin(np.abs(q_levels-a/2))]
        hi = q_vals[np.argmin(np.abs(q_levels-(1-a/2)))]
        IS = (hi-lo) + (2/a)*(lo-y_true)*(y_true<lo) + (2/a)*(y_true-hi)*(y_true>hi)
        tot += (a/2)*IS; K += 1
    return tot/(K+0.5)

def coverage95(y_true,q_levels,q_vals):
    lo=q_vals[np.argmin(np.abs(q_levels-0.025))]; hi=q_vals[np.argmin(np.abs(q_levels-0.975))]
    return int(lo<=y_true<=hi)

# ---------- baselines ----------
def seasonal_naive_q(hist, h, qlevels):
    """52주 전 값 + 계절 잔차 분포로 분위수."""
    if len(hist)<=52: base=hist[-1]
    else: base=hist[-52+h-1] if len(hist)>=52-h+1 else hist[-1]
    res=[]
    for t in range(52,len(hist)):
        res.append(hist[t]-hist[t-52])
    res=np.array(res) if res else np.array([0.0])
    return base+np.quantile(res,qlevels)

def sarima_q(hist,h,qlevels):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    try:
        m=SARIMAX(hist,order=(1,1,1),seasonal_order=(0,1,1,52),
                  enforce_stationarity=False,enforce_invertibility=False).fit(disp=False)
        f=m.get_forecast(steps=h); mean=f.predicted_mean[-1]; se=f.se_mean[-1]
        from scipy.stats import norm
        return mean+norm.ppf(qlevels)*se
    except Exception:
        return seasonal_naive_q(hist,h,qlevels)

# ---------- TSFM zero-shot (Chronos-bolt, CPU 가능) ----------
_PIPE=None
def chronos_zeroshot_q(hist,h,qlevels,model="amazon/chronos-bolt-small"):
    global _PIPE
    import torch
    from chronos import BaseChronosPipeline
    if _PIPE is None:
        _PIPE=BaseChronosPipeline.from_pretrained(model,device_map="cpu",torch_dtype=torch.float32)
    ctx=torch.tensor(hist,dtype=torch.float32)
    q,_=_PIPE.predict_quantiles(inputs=ctx,prediction_length=h,
                                quantile_levels=list(qlevels))
    return q[0,h-1].numpy()

# ---------- rolling-origin 평가 ----------
def rolling_eval(y, method_fn, n_test=52, min_train=104, seed=0):
    """마지막 n_test 주를 이동원점 평가. 각 원점에서 1-4주 예측."""
    rng=np.random.default_rng(seed)
    rows=[]
    start=max(min_train,len(y)-n_test)
    for origin in range(start,len(y)-max(HORIZONS)):
        hist=y[:origin]
        for h in HORIZONS:
            yt=y[origin+h-1]
            qv=method_fn(hist,h,QLEVELS)
            qv=np.sort(qv)
            rows.append(dict(origin=origin,h=h,y=yt,
                             wis=wis(yt,QLEVELS,qv),
                             cov95=coverage95(yt,QLEVELS,qv)))
    return pd.DataFrame(rows)

# ---------- 통계 ----------
def cohens_d(a,b):
    a,b=np.asarray(a),np.asarray(b); na,nb=len(a),len(b)
    sp=np.sqrt(((na-1)*a.var(ddof=1)+(nb-1)*b.var(ddof=1))/(na+nb-2))
    return (a.mean()-b.mean())/sp if sp>0 else 0.0

def boot_ci(x,n=1000,seed=0):
    rng=np.random.default_rng(seed); x=np.asarray(x)
    bs=[rng.choice(x,len(x),replace=True).mean() for _ in range(n)]
    return float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))

# ---------- 실행 ----------
def run_proto():
    df=pd.read_csv(DATA)
    allres=[]
    methods={"seasonal_naive":seasonal_naive_q,"sarima":sarima_q,
             "chronos_zeroshot":chronos_zeroshot_q}
    for iso in TARGETS:
        y,_=load_series(iso,df)
        if len(y)<140: 
            print(f"[skip] {iso} too short ({len(y)})"); continue
        for mname,fn in methods.items():
            try:
                r=rolling_eval(y,fn,seed=0); r["country"]=iso; r["method"]=mname
                allres.append(r)
                print(f"[ok] {iso} {mname} meanWIS={r['wis'].mean():.4f} n={len(r)}")
            except Exception as e:
                print(f"[err] {iso} {mname}: {e}")
    out=pd.concat(allres,ignore_index=True)
    out.to_csv("raw_results.csv",index=False)
    # 요약
    summ=out.groupby(["country","method"]).agg(meanWIS=("wis","mean"),
            cov95=("cov95","mean"),n=("wis","size")).reset_index()
    summ.to_csv("summary_by_country_method.csv",index=False)
    print("\n",summ.to_string(index=False))
    return out,summ

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",default="proto",choices=["proto","full"])
    a=ap.parse_args()
    if a.mode=="proto": run_proto()
    else: print("full mode: Ku RTX 3090 (TimesFM2.5/Chronos-2 + LoRA frontier)")

# ====== LoRA few-shot fine-tune (검증된 레시피, Chronos-Bolt) ======
def lora_finetune_chronos(y, train_end, N, L=52, model="amazon/chronos-bolt-small",
                          r=8, alpha=16, epochs=60, lr=1e-3, seed=1):
    """현지 데이터 N주(train_end 이전)로 LoRA 미세조정. leakage 방어: train_end 이전만 사용.
    Ku 3090: model='amazon/chronos-bolt-small' 또는 Chronos-2/TimesFM2.5로 교체."""
    import torch, types, numpy as np
    from chronos import BaseChronosPipeline
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    pipe=BaseChronosPipeline.from_pretrained(model,device_map="cpu",torch_dtype=torch.float32)
    blk=y[train_end-N-L:train_end]
    Xc=[blk[i-L:i] for i in range(L,len(blk)-4)]
    Yt=np.array([blk[i:i+4] for i in range(L,len(blk)-4)])
    if len(Xc)<4: return pipe   # 데이터 부족 -> zero-shot 반환
    base=pipe.model
    base.get_input_embeddings=types.MethodType(lambda self: torch.nn.Embedding(1,1),base)  # PEFT tied-check 우회
    pipe.model=get_peft_model(base,LoraConfig(r=r,lora_alpha=alpha,
                  target_modules=["q","k","v","o"],lora_dropout=0.05,bias="none"))
    opt=torch.optim.AdamW([p for p in pipe.model.parameters() if p.requires_grad],lr=lr)
    ctx=torch.nn.utils.rnn.pad_sequence([torch.tensor(x,dtype=torch.float32) for x in Xc],batch_first=True)
    tgt=torch.tensor(Yt,dtype=torch.float32)
    pipe.model.train()
    for _ in range(epochs):
        opt.zero_grad(); out=pipe.model(context=ctx,target=tgt); out.loss.backward(); opt.step()
    pipe.model.eval()
    return pipe
