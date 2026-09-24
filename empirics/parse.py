import json, re, html, glob, os
from datetime import datetime
NUM=r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d{4,}(?:\.\d+)?)"
def txt(f):
    s=open(f,errors="ignore").read()
    s=re.sub(r"(?is)<(script|style).*?</\1>"," ",s)
    s=re.sub(r"<[^>]+>"," ",s); s=html.unescape(s)
    s=s.replace("\xa0"," ").replace("\u201c",'"').replace("\u201d",'"').replace("\u2019","'")
    return re.sub(r"\s+"," ",s)
def num(x): return float(x.replace(",",""))
MON=r"(January|February|March|April|May|June|July|August|September|October|November|December) (\d{1,2}), (\d{4})"
def date(m): return datetime.strptime(f"{m[0]} {m[1]} {m[2]}","%B %d %Y").date().isoformat()
def parse_offer(t):
    out={}
    m=re.search(r"there (?:were|was) (?:approximately )?"+NUM+r" (?:[\w\-\"]+ ){0,8}?(?:[Ss]hares|[Uu]nits).{0,130}?outstanding",t) or \
      re.search(NUM+r" (?:[\w\-\"]+ ){0,6}?(?:[Ss]hares|[Uu]nits) (?:were |of [\w ]+ )?(?:issued and )?outstanding",t)
    if m: out["outstanding"]=num(m.group(1))
    m=re.search(r"purchase up to "+NUM+r" (?:[\w\-\"]+ ){0,6}?(?:[Ss]hares|[Uu]nits)",t)
    if m: out["offer_shares"]=num(m.group(1))
    m=re.search(r"represent(?:s|ing)? (?:approximately |up to )?(\d+(?:\.\d+)?)% of",t)
    if m: out["offer_pct"]=float(m.group(1))
    m=re.search(r"(?:by|at|on) 11:59 ?p\.?m\.?,? (?:New York City time|Eastern Time|E\.?T\.?)?,? on "+MON,t)
    if m: out["expiry"]=date(m.groups())
    return out
def parse_final(t):
    out={}
    m=re.search(r"(?:expired|terminated) (?:at|on) .{0,70}?"+MON,t)
    if m: out["expiry"]=date(m.groups()[-3:])
    tend=[]
    for sm in re.finditer(r"([^.;]*?(?:\d\.\d[^.;]*?)*?)(?:were|was) (?:validly|properly|duly) tendered",t):
        seg=t[max(0,sm.start()-300):sm.end()]
        seg=seg[max(seg.rfind(". 2."),seg.rfind("; -"),seg.rfind(": -"),0):]
        vals=[num(x) for x in re.findall(NUM+r" (?:[\w\-\"]+ ){0,4}?(?:[Ss]hares|[Uu]nits)",seg)]
        if vals: tend=[sum(vals)]; break
    if tend: out["tendered"]=sum(tend) if len(tend)<=4 else tend[0]
    elif re.search(r"(?:no|zero) (?:\w+ ){0,4}?(?:Shares|shares|Units)(?: of the (?:Fund|Company))? (?:were|was) (?:validly|properly|duly) tendered",t):
        out["tendered"]=0.0; out["accepted"]=0.0
    if re.search(r"accepted for (?:purchase|repurchase) 100%|accepted (?:for purchase )?all (?:of the )?(?:\w+ )?(?:Shares|shares)",t):
        out["accepted_all"]=True
    acc=[num(x) for x in re.findall(r"(?:accepted for (?:purchase|repurchase)|purchased|repurchased) (?:pursuant to the Offer )?(?:a total of |an aggregate of |approximately )?"+NUM+r" (?:[\w\-\"]+ ){0,6}?(?:[Ss]hares|[Uu]nits)",t)]
    if acc: out["accepted"]=sum(acc) if len(acc)<=4 else acc[0]
    out["pro_rata"]=bool(re.search(r"pro ?-?rata",t,re.I))
    return out
idx=json.load(open("index.json")) if os.path.exists("index.json") else None
rows=[]
files=sorted(glob.glob("docs/*.htm"))
by={}
for f in files:
    fund,d,_acc=os.path.basename(f).rsplit("_",2)
    t=txt(f)
    tl=t.lower()
    if re.search(r"this (?:is the )?final amendment|filed (?:in order |solely )?to report the (?:final )?results|amendment no\. \d+ .{0,200}?final amendment reporting the results.{0,5}(?:x|☒|þ)",tl) or ("validly tendered" in tl and "expired" in tl and "purchase up to" not in tl) or ("properly tendered" in tl and "expired" in tl and "purchase up to" not in tl) or ("has accepted for purchase" in tl and "expired" in tl) or ("tendered" in tl and "expired" in tl and "results of the offer" in tl and "purchase up to" not in tl):
        by.setdefault(fund,{}).setdefault("final",[]).append((d,f,parse_final(t)))
    else:
        o=parse_offer(t)
        if "offer_shares" in o or "outstanding" in o:
            by.setdefault(fund,{}).setdefault("offer",[]).append((d,f,o))
for fund,v in by.items():
    offers={}
    for d,f,o in v.get("offer",[]):
        if "expiry" in o: offers.setdefault(o["expiry"],o)   # first (original) filing per expiry
    for d,f,r in v.get("final",[]):
        e=r.get("expiry"); o=offers.get(e,{})
        if not o.get("outstanding"):
            prev=[(od,oo) for od,of,oo in v.get("offer",[]) if od<=d and oo.get("outstanding") and
                  (datetime.fromisoformat(d)-datetime.fromisoformat(od)).days<=100]
            if prev: o=sorted(prev,key=lambda z:z[0])[-1][1]
        if r.get("tendered") is not None and not r.get("accepted_all") and r.get("accepted") is None and o.get("offer_shares") and r["tendered"]<=o["offer_shares"]*1.0001:
            r["accepted"]=r["tendered"]
        rows.append(dict(fund=fund,filed=d,expiry=e,**{k:o.get(k) for k in ("outstanding","offer_shares","offer_pct")},
                         tendered=r.get("tendered"),accepted=(r.get("tendered") if r.get("accepted_all") else r.get("accepted")),pro_rata=r["pro_rata"],file=f))
json.dump(rows,open("tenders_raw.json","w"),indent=0)
ok=[r for r in rows if r["tendered"] and r["outstanding"]]
print("finals",len(rows),"with tendered+outstanding",len(ok))
