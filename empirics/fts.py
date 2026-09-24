import json, sys, time, urllib.parse, subprocess
UA="MMRL research@mmrls.com"
def fts(q, forms, start, end, frm=0):
    url="https://efts.sec.gov/LATEST/search-index?"+urllib.parse.urlencode({"q":q,"forms":forms,"dateRange":"custom","startdt":start,"enddt":end,"from":frm})
    out=subprocess.run(["curl","-s","-m","40","-A",UA,url],capture_output=True,text=True).stdout
    return json.loads(out)
if __name__=="__main__":
    allhits=[]
    q='"properly tendered" "business development company"'
    for frm in range(0,1000,100):
        r=fts(q,"SC TO-I/A","2023-01-01","2026-09-22",frm); h=r["hits"]["hits"]
        allhits+=h; time.sleep(0.2)
        if len(h)<100: break
    print("total",r["hits"]["total"],len(allhits))
    from collections import Counter
    c=Counter(x["_source"]["display_names"][0] for x in allhits)
    for k,v in c.most_common(80): print(v,k)
    json.dump(allhits,open("hits_bdc.json","w"))
