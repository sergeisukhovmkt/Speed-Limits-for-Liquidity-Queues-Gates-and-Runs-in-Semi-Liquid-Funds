import json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
exec(open("parse.py").read())
df=pd.DataFrame(json.load(open("tenders_raw.json")))
df=df.dropna(subset=["tendered","outstanding","expiry"]).copy()
BASE={"BCRED","HLEND","ADS","OCIC","OTIC","NHPIF","NHPIF_A","OSCF","ASIF","BDEBT","KFIT","KFITS","NCPIF","FPCF","GCRED","GSCR","BCPC","OCREDIT","TCAP","HPSCS","APCF","CARL","BPCC","KLCC","MCIP","OBDCII","SPRIV","FEPCF","CPCIC","AB","NMPCF","STELLUS","ONEX","LGAM","JEFF","VISTA"}
import re as _re
def cat(f):
    if f in BASE: return "credit"
    if _re.search(r"DISH|Hammerhead|AVANTAX|dMY",f): return "drop"
    if _re.search(r"Credit|Lending|Income|Debt|Loan|BDC|Floating|Capital",f,_re.I): return "credit"
    if _re.search(r"LongShort|MultiStrat|Hedge|Absolute|Arbitrage|Skybridge|SKYBRIDGE|Grosvenor|GROSVENOR|AETOS|Ironwood|AQ|Xanthus|Agility|INFINITY|Princeton|Peachtree|USCA|Distressed|Alpha|ABSLong|ASPIRIANT",f): return "hedge"
    return "pe_re"
df["cat"]=df.fund.map(cat); df=df[df.cat!="drop"]
ALL=df.copy()
df["R"]=df.tendered/df.outstanding
df["cap"]=np.where(df.offer_shares.notna(),df.offer_shares/df.outstanding,df.offer_pct/100)
df["acc"]=df.accepted.fillna(np.nan)
df["x"]=df.acc/df.tendered
df=df[(df.R>=0)&(df.R<1)&(df.cap>0)&(df.cap<0.3)]
df=df[(df.x.isna())|(df.x<=1.0001)]
df["prorated"]=(df.x<0.999)
df["exp"]=pd.to_datetime(df.expiry); df["q"]=df.exp.dt.to_period("Q")
df=df.sort_values(["fund","exp"]).drop_duplicates(["fund","q"],keep="last")
df.to_csv("tender_panel_all.csv",index=False)
print(df.groupby("cat").agg(obs=("R","size"),funds=("fund","nunique")))
yr=df.assign(y=df.exp.dt.year,o=df.R>df.cap*1.001).groupby(["cat","y"]).agg(n=("R","size"),over=("o","mean"),pror=("prorated","mean"),medR=("R","median"))
print(yr.round(3).to_string())
yr.reset_index().to_csv("by_cat_year.csv",index=False)
df=df[df.cat=="credit"].copy()
df.to_csv("tender_panel.csv",index=False)
print("obs",len(df),"funds",df.fund.nunique(),"range",df.q.min(),df.q.max())
print("x missing",df.x.isna().sum())
g=df.groupby(df.exp.dt.year).agg(n=("R","size"),funds=("fund","nunique"),meanR=("R","mean"),medR=("R","median"),
    p90R=("R",lambda s:s.quantile(.9)),share_over_cap=("R",lambda s:0),prorated=("prorated","mean"))
g["share_over_cap"]=df.assign(o=df.R>df.cap*1.001).groupby(df.exp.dt.year).o.mean()
print(g.round(4))
# persistence
df["pr_next"]=df.groupby("fund").prorated.shift(-1); df["R_next"]=df.groupby("fund").R.shift(-1)
d=df.dropna(subset=["pr_next"])
p1=d[d.prorated].pr_next.mean(); p0=d[~d.prorated].pr_next.mean()
print("P(prorate next | prorate)=%.3f  P(prorate next | not)=%.3f  n_pr=%d"%(p1,p0,d.prorated.sum()))
# within-fund AR(1) of log(R/cap)
d2=df.dropna(subset=["R_next"]).copy(); d2=d2[(d2.R>0)&(d2.R_next>0)]; d2["y"]=np.log(d2.R/d2.cap); d2["yn"]=np.log(d2.R_next/d2.cap)
d2["yd"]=d2.y-d2.groupby("fund").y.transform("mean"); d2["ynd"]=d2.yn-d2.groupby("fund").yn.transform("mean")
b=(d2.yd*d2.ynd).sum()/(d2.yd**2).sum()
print("within-fund AR(1) of log(requests/cap): %.3f (n=%d)"%(b,len(d2)))
# event study around first proration
ev=[]
for f,s in df.groupby("fund"):
    s=s.reset_index(drop=True); idx=np.where(s.prorated.values)[0]
    if len(idx)==0: continue
    i0=idx[0]
    for k in range(-4,4):
        if 0<=i0+k<len(s): ev.append(dict(fund=f,k=k,rc=s.R[i0+k]/s.cap[i0+k],x=s.x[i0+k]))
ev=pd.DataFrame(ev); es=ev.groupby("k").agg(n=("rc","size"),mean_rc=("rc","mean"),med_rc=("rc","median"),x=("x","mean"))
print(es.round(3))
# consecutive prorations (spell lengths)
spells=[]
for f,s in df.groupby("fund"):
    run=0
    for v in s.prorated.values:
        if v: run+=1
        elif run: spells.append(run); run=0
    if run: spells.append(-run)   # ongoing (censored)
print("prorated spells (negative = ongoing at sample end):",sorted(spells))
# fig
fig,axs=plt.subplots(1,2,figsize=(11,4))
qq=df.groupby("q").agg(med=("R","median"),p75=("R",lambda s:s.quantile(.75)),p90=("R",lambda s:s.quantile(.9)),cap=("cap","median"),n=("R","size"))
qq=qq[qq.n>=5]; xq=[str(p) for p in qq.index]
axs[0].plot(xq,qq.med*100,"o-",label="median"); axs[0].plot(xq,qq.p75*100,"s-",label="75th pct"); axs[0].plot(xq,qq.p90*100,"^-",label="90th pct")
axs[0].plot(xq,qq.cap*100,"k--",label="median offer (cap)"); axs[0].set_ylabel("tendered shares, % of outstanding")
axs[0].set_xticks(range(0,len(xq),2)); axs[0].set_xticklabels(xq[::2],rotation=60,fontsize=7); axs[0].legend(fontsize=8)
axs[0].set_title("Repurchase requests, semi-liquid BDCs",fontsize=10)
axs[1].errorbar(es.index,es.mean_rc,fmt="o-",label="mean requests / cap"); axs[1].plot(es.index,es.med_rc,"s--",label="median")
axs[1].axhline(1,c="k",ls=":"); axs[1].set_xlabel("quarters relative to first prorated offer"); axs[1].legend(fontsize=8)
axs[1].set_title("Event study: requests relative to the cap",fontsize=10)
plt.tight_layout(); plt.savefig("fig8_empirics.png",dpi=150)
json.dump(dict(obs=len(df),funds=int(df.fund.nunique()),qmin=str(df.q.min()),qmax=str(df.q.max()),p1=p1,p0=p0,ar=b,
   es=es.reset_index().to_dict("records"),spells=spells,byyear=g.reset_index().to_dict("records")),open("emp_summary.json","w"),indent=1,default=str)
