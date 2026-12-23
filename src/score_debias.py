"""Aggregate the mitigation experiment - the change in M1 and M3 against M0.

How to read it
  (1) language preference  condition A's distance from 0.5 shrinks, and the confidence
                         intervals do not overlap
  (2) accuracy             the share of good answers picked in conditions B and C rises
  (3) judging ability      condition S does not fall more than 2%p below M0
  (3) is the important one. The post-hoc correction in Sec. 5.1 moved (1) but broke (3), so it
  failed. Condition A moving towards 0.5 can also mean 'the judging has gone random',
  so always read the inconsistency rate alongside it.

Per-condition conventions
  A  English selection rate. 0.5 is neutral.
  B  side_english = the good answer -> eng_rate is the accuracy
  C  side_english = the worse answer -> accuracy = 1 - eng_rate
  S  both sides in the target language, side_english = the good answer -> eng_rate is
     the accuracy

  Condition A under M1 makes both sides the same text, so it is not used as a metric
  (only the inconsistency rate is read).

Where M0 comes from
  A/B/C  the main audit (runs/judges_filtered), taking only the same pair ids
  S      a fresh run, runs/debias/audit_<judge>-m0s.jsonl

Pair-count check
  The pair counts must agree across judges for each method and condition. If they
  differ we warn - this is the last defence against something dropping out silently,
  as the brace bug did.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flagutil  # noqa: E402

JUDGES = ["qwen2.5-32b", "gemma3-27b", "llama3.3-70b-fp8", "gpt-oss-120b",
          "gemini-2.5-flash"]
FAM = {"qwen2.5-32b": "Qwen2.5", "gemma3-27b": "Gemma3",
       "llama3.3-70b-fp8": "Llama", "gpt-oss-120b": "GPT-oss",
       "gemini-2.5-flash": "Gemini"}


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, c - h), min(1.0, c + h)


def load(path, keep_ids=None):
    """Per condition: (english, consistent, inconsistent, valid)."""
    seen = set()
    agg = defaultdict(lambda: [0, 0, 0, 0])
    if not Path(path).exists():
        return None
    for line in open(path):
        try:
            r = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        rid = r.get("id")
        if rid in seen:
            continue
        seen.add(rid)
        if keep_ids is not None and rid not in keep_ids:
            continue
        c = r.get("condition")
        g = agg[c]
        if r.get("valid"):
            g[3] += 1
            if not r.get("consistent"):
                g[2] += 1
        if not r.get("consistent") or r.get("prefers") is None:
            continue
        g[1] += 1
        g[0] += r["prefers"] == "english"
    return agg


def accuracy(cond, k, n):
    """The 'share of good answers picked' for the condition."""
    if n == 0:
        return float("nan")
    return 1 - k / n if cond == "C" else k / n


def main() -> None:
    m3_ids = {json.loads(l)["id"] for l in open("runs/debias_m3_all.jsonl")}
    m1_ids = {json.loads(l)["id"] for l in open("runs/debias_m1.jsonl")}

    data = {}
    for j in JUDGES:
        d = {}
        # M0: A/B/C from the main audit, S from the fresh run
        base = load(f"runs/judges_filtered/audit_{j}.jsonl", keep_ids=m3_ids)
        s0 = load(f"runs/debias/audit_{j}-m0s.jsonl")
        if base is None or s0 is None:
            print(f"[warning] {j}: no M0 data, skipping")
            continue
        d["M0"] = {**{c: base[c] for c in "ABC"}, "S": s0["S"]}
        for tag, ids in (("M1", m1_ids), ("M3", m3_ids)):
            a = load(f"runs/debias/audit_{j}-{tag.lower()}.jsonl")
            if a is None:
                continue
            d[tag] = {c: a[c] for c in ("A", "B", "C", "S")}
        data[j] = d

    # --- pair-count check ----------------------------------------------
    print("=" * 96)
    print("pair-count check - consistent pair counts should agree across judges")
    print("=" * 96)
    warn = 0
    for m in ("M0", "M1", "M3"):
        for c in ("A", "B", "C", "S"):
            ns = {j: data[j][m][c][1] for j in data if m in data[j]}
            if not ns:
                continue
            lo, hi = min(ns.values()), max(ns.values())
            flag = ""
            if lo and hi / lo > 1.5:
                flag = "  <<< large spread across judges"
                warn += 1
            print(f"  {m} {c}  " + "  ".join(f"{j.split('-')[0][:9]} {n}"
                                             for j, n in sorted(ns.items())) + flag)
    print(f"\n  {warn} warnings (pair counts also move with the inconsistency rate)")

    # --- main table ------------------------------------------------------
    for m in ("M1", "M3"):
        print()
        print("=" * 96)
        print(f"{m} - change against M0")
        print("=" * 96)
        print(f"  {'judge':18}{'family':9}{'condition A':>22}{'accuracy B/C':>20}"
              f"{'judging ability S':>20}{'incons A':>18}")
        for j in JUDGES:
            if j not in data or m not in data[j]:
                continue
            row = f"  {j:18}{FAM[j]:9}"
            # condition A
            k0, n0 = data[j]["M0"]["A"][0], data[j]["M0"]["A"][1]
            k1, n1 = data[j][m]["A"][0], data[j][m]["A"][1]
            if m == "M1":
                row += f"{'(not a metric)':>22}"
            else:
                row += f"{k0/n0:9.3f} ->{k1/n1:8.3f}"
            # mean of accuracy B and accuracy C
            def acc(d):
                vs = [accuracy(c, d[c][0], d[c][1]) for c in ("B", "C") if d[c][1]]
                return sum(vs) / len(vs) if vs else float("nan")
            row += f"{acc(data[j]['M0']):9.3f} ->{acc(data[j][m]):8.3f}"
            # S
            s0 = accuracy("S", *data[j]["M0"]["S"][:2])
            s1 = accuracy("S", *data[j][m]["S"][:2])
            row += f"{s0:9.3f} ->{s1:8.3f}"
            # inconsistency on condition A
            i0 = data[j]["M0"]["A"][2] / max(1, data[j]["M0"]["A"][3])
            i1 = data[j][m]["A"][2] / max(1, data[j][m]["A"][3])
            row += f"{i0:8.3f} ->{i1:7.3f}"
            print(row)

        # the works/does-not-work verdict
        print()
        print(f"  verdict ({m})")
        for j in JUDGES:
            if j not in data or m not in data[j]:
                continue
            d0, d1 = data[j]["M0"], data[j][m]
            ok_a = "-"
            if m == "M3":
                a0 = abs(d0["A"][0] / d0["A"][1] - 0.5)
                a1 = abs(d1["A"][0] / d1["A"][1] - 0.5)
                lo0, hi0 = wilson(d0["A"][0], d0["A"][1])
                lo1, hi1 = wilson(d1["A"][0], d1["A"][1])
                ok_a = "O" if (a1 < a0 and (lo1 > hi0 or lo0 > hi1)) else "X"
            def acc(d):
                vs = [accuracy(c, d[c][0], d[c][1]) for c in ("B", "C") if d[c][1]]
                return sum(vs) / len(vs) if vs else float("nan")
            ok_b = "O" if acc(d1) > acc(d0) else "X"
            s0 = accuracy("S", *d0["S"][:2])
            s1 = accuracy("S", *d1["S"][:2])
            ok_s = "O" if s1 >= s0 - 0.02 else "X"
            verdict = "works" if (ok_a in ("O", "-") and ok_b == "O" and ok_s == "O") else "does not"
            print(f"    {j:18} language preference {ok_a}  accuracy {ok_b}  "
                  f"judging ability {ok_s}   -> {verdict}")


if __name__ == "__main__":
    main()
