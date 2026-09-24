import json, re, subprocess, os, time
from concurrent.futures import ThreadPoolExecutor
UA = "MMRL research@mmrls.com"


def get(url, tries=4):
    for k in range(tries):
        r = subprocess.run(["curl", "-s", "-m", "40", "-A", UA, url], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout and "Request Rate Threshold" not in r.stdout:
            return r.stdout
        time.sleep(1.5 * (k + 1))
    return ""


F = {re.sub(r"[^A-Za-z0-9]", "", k)[:14]: v for k, v in json.load(open("new_funds.json")).items()}


def listing(item):
    name, cik = item
    try:
        js = json.loads(get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))
    except Exception:
        return []
    rec = js["filings"]["recent"]; out = []
    for form, date, acc, doc in zip(rec["form"], rec["filingDate"], rec["accessionNumber"], rec["primaryDocument"]):
        if form in ("SC TO-I", "SC TO-I/A", "SCHEDULE TO-I", "SCHEDULE TO-I/A") and date >= "2021-01-01":
            out.append((f"docs/{name}_{date}_{acc}.htm",
                        f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc}"))
    return out


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as ex:
        L = [x for l in ex.map(listing, F.items()) for x in l]
    L = [x for x in L if not os.path.exists(x[0])]
    print("to fetch", len(L), flush=True)

    def dl(x):
        fn, url = x; s = get(url)
        if s:
            open(fn, "w").write(s)
        time.sleep(0.5)

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(dl, L))
    print("DONE", flush=True)
