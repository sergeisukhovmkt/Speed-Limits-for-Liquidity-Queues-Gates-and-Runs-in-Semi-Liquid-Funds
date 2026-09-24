import re, json, subprocess, urllib.parse, difflib, time
s = open("gateq.tex").read()
items = re.findall(r"\\bibitem\{([^}]+)\}\s*(.+)", s)
def clean(t):
    t = re.sub(r"\\emph\{([^}]*)\}", r"\1", t); t = t.replace("\\&", "&").replace("--", "-").replace("~", " ")
    t = re.sub(r"\\c\{c\}", "c", t); t = re.sub(r"\\'i", "i", t); t = re.sub(r"[{}\\]", "", t); return t
out = {}
for key, ref in items:
    txt = clean(ref)
    m = re.match(r"(.+?)\((\d{4})\)\.\s*(.+?)\.\s", txt + " ")
    title = m.group(3) if m else txt; year = int(m.group(2)) if m else None
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode({"query.bibliographic": txt, "rows": 3, "mailto": "research@mmrls.com"})
    r = subprocess.run(["curl", "-s", "-m", "30", url], capture_output=True, text=True).stdout
    best = None
    try:
        for it in json.loads(r)["message"]["items"]:
            t = (it.get("title") or [""])[0]
            sim = difflib.SequenceMatcher(None, t.lower(), title.lower()).ratio()
            y = (it.get("issued", {}).get("date-parts") or [[None]])[0][0]
            if sim > 0.85 and (year is None or y is None or abs(y - year) <= 2):
                best = dict(doi=it["DOI"], sim=round(sim, 3), title=t, year=y); break
    except Exception as e:
        best = None
    out[key] = best
    print(f"{key:28s} {'OK '+best['doi'] if best else '--'}", flush=True)
    time.sleep(0.3)
json.dump(out, open("dois.json", "w"), indent=1)
print(sum(1 for v in out.values() if v), "of", len(out), "with verified DOI")
