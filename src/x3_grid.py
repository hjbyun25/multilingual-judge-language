"""Pin down the aggregation rule behind S5 by grid search. Stop guessing, run them all.

Four axes
  file            every copy found for each judge
  denominator     one arm only / two-arm intersection / three-arm intersection
                  (the three-arm one includes English)
  item 273        included / excluded
  contamination   filter applied / not applied

Only a combination matching **all five** values in S5_X3_SIGN.txt (denominator, X3a,
X3b, a only, b only) is counted as a pass. One value off is not a pass. We once
reported a pass on zero judgements, so here we count the judges that matched and call
it a failure when that count is zero.
"""
from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

S5 = {"gemma3-27b": (2042, 0.0018, 0.0035, 1, 4),
      "qwen2.5-14b": (2109, 0.0039, 0.0029, 4, 4),
      "qwen2.5-32b": (2277, 0.0029, 0.0016, 3, 2),
      "gemini-2.5-flash": (2045, 0.0030, 0.0026, 4, 1),
      "gpt-oss-120b": (2195, 0.0017, 0.0016, 1, 3)}


def files_for(al):
    out = []
    for p in glob.glob("runs*/**/audit_*.jsonl", recursive=True):
        if any(x in p for x in ("server_backup", "server_full")):
            continue
        b = os.path.basename(p)
        if al not in b:
            continue
        out.append(p)
    return sorted(set(out))


def arms_of(p):
    c = set()
    for line in open(p):
        c.add(json.loads(line).get("condition"))
    return c


flags = json.load(open("runs/pair_flags_final.json"))
EXCL = {k for k, v in flags.items() if isinstance(v, dict) and v.get("excluded")}


def tally(p3, p0, rule, drop273, filt):
    d3 = defaultdict(dict)
    for line in open(p3):
        r = json.loads(line)
        c = r.get("condition")
        if c not in ("X3a", "X3b"):
            continue
        it = str(r.get("item_id") or r["id"].split("_")[1])
        if drop273 and it == "273":
            continue
        if filt and r["id"] in EXCL:
            continue
        if not r.get("consistent") or r.get("prefers") is None:
            continue
        d3[(r["id"].split("_")[0], it)][c] = r["prefers"] == "english"
    d0 = set()
    if rule == "three" and p0:
        for line in open(p0):
            r = json.loads(line)
            if r.get("condition") != "X0":
                continue
            it = str(r.get("item_id") or r["id"].split("_")[1])
            if drop273 and it == "273":
                continue
            if r.get("consistent") and r.get("prefers") is not None:
                d0.add((r["id"].split("_")[0], it))
    if rule == "one":
        ka = sum(v["X3a"] for v in d3.values() if "X3a" in v)
        na = sum(1 for v in d3.values() if "X3a" in v)
        kb = sum(v["X3b"] for v in d3.values() if "X3b" in v)
        nb = sum(1 for v in d3.values() if "X3b" in v)
        keys = [k for k, v in d3.items() if len(v) == 2]
        n10 = sum(1 for k in keys if d3[k]["X3a"] and not d3[k]["X3b"])
        n01 = sum(1 for k in keys if not d3[k]["X3a"] and d3[k]["X3b"])
        return len(keys), ka / na if na else 0, kb / nb if nb else 0, n10, n01
    keys = [k for k, v in d3.items() if len(v) == 2]
    if rule == "three":
        keys = [k for k in keys if k in d0]
    if not keys:
        return 0, 0, 0, 0, 0
    n = len(keys)
    return (n, sum(d3[k]["X3a"] for k in keys) / n,
            sum(d3[k]["X3b"] for k in keys) / n,
            sum(1 for k in keys if d3[k]["X3a"] and not d3[k]["X3b"]),
            sum(1 for k in keys if not d3[k]["X3a"] and d3[k]["X3b"]))


best = []
for al, s in S5.items():
    fs = files_for(al)
    x3 = [p for p in fs if "X3a" in arms_of(p)]
    x0 = [p for p in fs if "X0" in arms_of(p)] or [None]
    hits = []
    for p3 in x3:
        for p0 in x0:
            for rule in ("one", "two", "three"):
                for drop in (True, False):
                    for filt in (True, False):
                        if rule == "three" and p0 is None:
                            continue
                        got = tally(p3, p0, rule, drop, filt)
                        if (abs(got[0] - s[0]) <= 1 and abs(got[1] - s[1]) < 5e-4
                                and abs(got[2] - s[2]) < 5e-4
                                and got[3] == s[3] and got[4] == s[4]):
                            hits.append((rule, drop, filt, p3, p0, got))
    print(f"{al:18s} {len(x3)} candidate files, x0 {len([p for p in x0 if p])}  "
          f"-> {len(hits)} exact matches")
    for h in hits:
        print("   ", h[:3], os.path.dirname(h[3]), "|", os.path.dirname(h[4] or "-"))
    best.append((al, len(hits)))

ok = sum(1 for _, n in best if n)
print(f"\nFound a combination that reproduces S5 exactly for {ok} of the five judges.")
if ok == 0:
    print("[conclusion] No combination reproduces it - S5 used a judgement file "
          "not in this tree, or")
    print("             a rule not tried here. The way forward is to recompute it.")
