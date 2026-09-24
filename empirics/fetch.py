import json, time, subprocess, os, re, sys
UA="MMRL research@mmrls.com"
FUNDS={"BCRED":1803498,"HLEND":1838126,"ADS":1837532,"OCIC":1812554,"OTIC":1869453,"NHPIF":1851322,"NHPIF_A":1973476,
"OSCF":1872371,"ASIF":1918712,"BDEBT":1902649,"KFIT":1930679,"KFITS":1975736,"NCPIF":1911066,"FPCF":1920453,"GCRED":1930087,
"GSCR":1920145,"BCPC":1899017,"OCREDIT":1901164,"TCAP":1913724,"HPSCS":1989817,"APCF":1976336,"CARL":1702510,"BPCC":1859919,
"KLCC":1911321,"MCIP":1742313,"OBDCII":1655887,"SPRIV":1950803,"FEPCF":1890107,"CPCIC":1954360,"AB":1634452,"NMPCF":2037804,
"STELLUS":1901037,"ONEX":1860424,"LGAM":1983514,"JEFF":1959604,"VISTA":1919369}
def get(url):
    for k in range(4):
        r=subprocess.run(["curl","-s","-m","60","-A",UA,url],capture_output=True,text=True)
        if r.returncode==0 and r.stdout and "Request Rate Threshold" not in r.stdout: return r.stdout
        time.sleep(2)
    return ""
os.makedirs("docs",exist_ok=True)
index=[]
for name,cik in FUNDS.items():
    js=json.loads(get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))
    rec=js["filings"]["recent"]; files=list(zip(rec["form"],rec["filingDate"],rec["accessionNumber"],rec["primaryDocument"]))
    for extra in js["filings"].get("files",[]):
        e=json.loads(get("https://data.sec.gov/submissions/"+extra["name"]))
        files+=list(zip(e["form"],e["filingDate"],e["accessionNumber"],e["primaryDocument"]))
    for form,date,acc,doc in files:
        if form in ("SC TO-I","SC TO-I/A","SCHEDULE TO-I","SCHEDULE TO-I/A","SC TO-C") and date>="2021-01-01":
            fn=f"docs/{name}_{date}_{acc}.htm"
            if not os.path.exists(fn):
                url=f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-','')}/{doc}"
                open(fn,"w").write(get(url)); time.sleep(0.12)
            index.append(dict(fund=name,cik=cik,form=form,date=date,acc=acc,file=fn))
    print(name, sum(1 for x in index if x["fund"]==name), flush=True)
json.dump(index,open("index.json","w"),indent=0)
