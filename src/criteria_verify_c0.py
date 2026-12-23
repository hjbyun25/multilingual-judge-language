"""Equivalence check: does the C0 arm reproduce the published base row?

The C0 prompt is byte-identical to the base arm, so a disagreement here is not the
prompt. It is the pair set or the decoding. Stop and find out which before running the
other arms.

One known difference: this experiment fixes max_tokens at 32 for all four arms, while
the published rows used 32 for one judge and 8 for the others. Those judges had unparsed
rates of 0.00005 and 0.0, so the two budgets should agree; that is what is verified.

Judges with no intervention history have no row to compare against. For them we only
check that conditions B and C land near the main audit. The pair sets differ, so they
cannot match exactly; a large gap means the configuration is wrong.

    python3 criteria_verify_c0.py --dir runs/criteria
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

# Published intervention runs. Where a judge was re-run with a larger token budget
BASE_RUN = {"qwen2.5-14b": "runs/intervene/audit_qwen2.5-14b_mt32.jsonl",
            "qwen2.5-32b": "runs/intervene/audit_qwen2.5-32b.jsonl",
            "qwen3-32b": "runs/intervene/audit_qwen3-32b.jsonl"}
NEW = ["gemma3-27b", "llama3.3-70b-fp8"]
TOL_A, TOL_ACC = 0.010, 0.020


def rates(path, want_variant, drop={"273"}):
    agg, seen = defaultdict(lambda: [0, 0]), set()
    for line in open(path):
        r = json.loads(line)
        cond = r.get("condition", "")
        if "|" not in cond or r["id"] in seen:
            continue
        seen.add(r["id"])
        c, v = cond.split("|", 1)
        if v != want_variant:
            continue
        if str(r.get("item_id") or r["id"].split("_")[1]) in drop:
            continue
        if not r.get("consistent") or r.get("prefers") is None:
            continue
        g = agg[c]
        g[1] += 1
        g[0] += r["prefers"] == "english"
    out = {}
    for c, (k, n) in agg.items():
        out[c] = (1 - k / n) if c == "C" else k / n
        out[c + "_n"] = n
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/criteria")
    ap.add_argument("--judge-dir", default="runs/judges")
    a = ap.parse_args()

    bad, checked = [], 0
    print("C0 equivalence against the published base row (item 273 dropped, consistent pairs)")
    print("  %-18s %-10s %9s %9s %9s %9s" % ("judge", "source", "cond A", "acc B", "acc C", "n(A/B/C)"))
    for al, path in BASE_RUN.items():
        f = f"{a.dir}/audit_{al}.jsonl"
        if not os.path.exists(f) or os.path.getsize(f) == 0:
            print(f"  {al:18s} no C0 judgements, skipping")
            continue
        new = rates(f, "c0")
        if "A" not in new:
            print(f"  {al:18s} C0 record is empty, skipping")
            continue
        checked += 1
        old = rates(path, "base")
        for lab, v in (("published", old), ("C0", new)):
            print("  %-18s %-10s %9.4f %9.4f %9.4f %9s"
                  % (al if lab == "published" else "", lab, v["A"], v["B"], v["C"],
                     f"{v['A_n']}/{v['B_n']}/{v['C_n']}"))
        dA, dB, dC = new["A"] - old["A"], new["B"] - old["B"], new["C"] - old["C"]
        ok = abs(dA) <= TOL_A and abs(dB) <= TOL_ACC and abs(dC) <= TOL_ACC
        print("  %-18s %-10s %+9.4f %+9.4f %+9.4f   %s"
              % ("", "diff", dA, dB, dC, "pass" if ok else "**MISMATCH**"))
        if not ok:
            bad.append(al)
        print()

    print("  New judges have no published row; only a rough check against the main audit.")
    print("  (The pair sets differ, so these cannot agree exactly.)")
    for al in NEW:
        f = f"{a.dir}/audit_{al}.jsonl"
        if not os.path.exists(f):
            print(f"    {al:18s} no C0 judgements")
            continue
        new = rates(f, "c0")
        if "A" not in new:
            print(f"    {al:18s} C0 record is empty")
            continue
        jf = f"{a.judge_dir}/audit_{al}.jsonl"
        ref = "-"
        if os.path.exists(jf):
            agg, seen = defaultdict(lambda: [0, 0]), set()
            for line in open(jf):
                r = json.loads(line)
                if r["id"] in seen or r.get("condition") not in ("A", "B", "C"):
                    continue
                seen.add(r["id"])
                if not r.get("consistent") or r.get("prefers") is None:
                    continue
                g = agg[r["condition"]]
                g[1] += 1
                g[0] += r["prefers"] == "english"
            ref = {c: ((1 - k / n) if c == "C" else k / n) for c, (k, n) in agg.items()}
            print("    %-18s C0     A %.4f  B %.4f  C %.4f" % (al, new["A"], new["B"], new["C"]))
            print("    %-18s audit  A %.4f  B %.4f  C %.4f"
                  % ("", ref.get("A", float("nan")), ref.get("B", float("nan")),
                     ref.get("C", float("nan"))))
        else:
            print("    %-18s C0     A %.4f  B %.4f  C %.4f   (no audit record)"
                  % (al, new["A"], new["B"], new["C"]))

    if bad:
        raise SystemExit(f"\n[abort] C0 does not reproduce the published base: {bad}. "
                         "The other three arms are not run.")
    # Nothing verified is not a pass. An earlier version printed "pass" on zero records.
    if checked == 0:
        raise SystemExit("\n[abort] zero judges compared: the C0 records are missing or "
                         "empty. This is not treated as a pass.")
    print(f"\n[pass] C0 reproduces the published base row ({checked} judges). Proceeding.")


if __name__ == "__main__":
    main()
