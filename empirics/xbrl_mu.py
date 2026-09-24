"""Annual repayment/disposition rate of BDC portfolios from XBRL companyfacts (10-K):
mu_hat (per quarter) = proceeds from dispositions & repayments / average investments at fair value / 4."""
import json, subprocess, time, numpy as np, pandas as pd
exec(open("fetch.py").read().split("def get")[0])   # FUNDS, UA
def get(url):
    r=subprocess.run(["curl","-s","-m","60","-A",UA,url],capture_output=True,text=True); return r.stdout
PROC=["ProceedsFromDispositionOfInvestmentOperatingActivity","ProceedsFromSaleMaturityAndCollectionsOfInvestments",
      "ProceedsFromSaleAndMaturityOfOtherInvestments","ProceedsFromSaleMaturityAndCollectionOfLongtermInvestments"]
FV=["InvestmentOwnedAtFairValue","Investments","LongTermInvestments","InvestmentsFairValueDisclosure"]
rows=[]
for name,cik in FUNDS.items():
    try: d=json.loads(get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"))["facts"].get("us-gaap",{})
    except Exception: continue
    time.sleep(0.15)
    def annual(tags):
        for tg in tags:
            if tg in d:
                v=[x for x in d[tg]["units"].get("USD",[]) if x.get("form")=="10-K" and x.get("fp")=="FY" and "start" in x
                   and 330<=(pd.Timestamp(x["end"])-pd.Timestamp(x["start"])).days<=380]
                if v: return {x["end"][:4]:x["val"] for x in v}
        return {}
    def instant(tags):
        for tg in tags:
            if tg in d:
                v=[x for x in d[tg]["units"].get("USD",[]) if x.get("form") in ("10-K","10-Q") and "start" not in x]
                if v: return {x["end"]:x["val"] for x in v}
        return {}
    pr=annual(PROC); fv=instant(FV)
    for y,val in pr.items():
        ends=[e for e in fv if e[:4] in (y,str(int(y)-1)) and e[5:7]=="12"]
        if len(ends)>=1:
            avg=np.mean([fv[e] for e in ends])
            if avg>0: rows.append(dict(fund=name,year=int(y),proceeds=val,fv=avg,mu_q=val/avg/4))
df=pd.DataFrame(rows); df=df[(df.mu_q>0)&(df.mu_q<0.2)]
df.to_csv("xbrl_mu.csv",index=False)
print(len(df),"fund-years,",df.fund.nunique(),"funds")
print(df.groupby("year").mu_q.describe()[["count","25%","50%","75%"]].round(4))
