"""Summarize paired results without treating a five-seed pilot as a population claim."""
import json
from pathlib import Path
import statistics as st
import sys

r=json.loads(Path(sys.argv[1] if len(sys.argv)>1 else Path(__file__).with_name("results.json")).read_text())
results=r["results"]

def values(arm):
    return {u["seed"]:u for u in results[arm]["runs"]}

def final(u,key):
    return u["cycles"][-1][key]

def show(v):
    return f"{st.median(v):.3f} [{min(v):.3f}, {max(v):.3f}]"

for arm in results:
    vs=list(values(arm).values())
    print(arm, "N",len(vs))
    if not vs:
        continue
    print("  Trial error (mEh):",results[arm].get("trial",{}).get("error_mEh"))
    print("  Warm start full error:",show([u["before_first_cycle"]["error_mEh"] for u in vs]))
    print("  Last full error:",show([final(u,"error_mEh") for u in vs]))
    print("  Last projected error:",show([1000*(final(u,"projected_Eh")-r["FCI_Eh"]) for u in vs]))
    print("  Last Ritz error:",show([1000*(final(u,"ritz_Eh")-r["FCI_Eh"]) for u in vs]))
    print("  Last FCI fidelity:",show([final(u,"fci_fidelity") for u in vs]))
    print("  Last full variance (Eh²):",show([final(u,"variance_Eh2") for u in vs]))
    print("  Median pretrain/cycle seconds:",
          st.median(u["pretraining_seconds"] for u in vs),
          st.median(y["seconds"] for u in vs for y in u["cycles"]))
    if "HCI_cap" in results and arm!="HCI_cap":
        base=values("HCI_cap")
        a=values(arm)
        jj=sorted(a.keys() & base.keys())
        delta=[final(a[j],"error_mEh")-final(base[j],"error_mEh") for j in jj]
        if delta:
            print("  Paired full error excess vs HCI seed:",show(delta),"raw",delta)
