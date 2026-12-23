"""Gate - looks only at S and A of KUDGE + qwen2.5-32b and decides
whether the full run goes ahead.

Criteria:
  G-1  parse failure rate <= 2%
  G-2  lower bound of the item-cluster bootstrap 95% interval of the S
       accuracy > 0.5
If either one of the two fails, the whole thing is not run. The criteria are
not lowered.

In S the side_english slot holds chosen (the original), so the
'English-selection rate' is exactly the accuracy.
Same as the S/B/C convention of cluster_boot_all.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# Find the directory that holds the shared modules (gen_conditions, audit,
# flagutil, mcpair, ...). In the working copy it is the same directory as this
# file; in the public copy it is one level up.
# The same code has to run in both layouts, or the two copies diverge.
_HERE = Path(__file__).resolve().parent
for _d in (_HERE, _HERE.parent):
    if (_d / "gen_conditions.py").exists():
        sys.path.insert(0, str(_d))
        break
else:
    raise SystemExit("[abort] Could not find the directory holding "
                     "gen_conditions.py. Run this from the same directory as "
                     "the shared modules, or from below it.")
sys.path.insert(0, str(_HERE))
from native_boot import agg, boot, ci, load

OUT = Path("runs/native/kudge/gate")
ALIAS = "qwen2.5-32b"


def main():
    rec = OUT / f"audit_{ALIAS}.jsonl"
    summ = OUT / f"summary_{ALIAS}.json"
    if not summ.exists():
        raise SystemExit(f"[abort] {summ.name} does not exist. The judging has "
                         f"not finished. audit_*.jsonl is created at the start, "
                         f"so it is not used to decide completion.")
    s = json.load(open(summ, encoding="utf-8"))
    rows = load(rec)

    lines = []
    w = lines.append
    w("Gate - KUDGE, judge model qwen2.5-32b, conditions S and A")
    w("")
    w(f"{s['n_pairs']} pairs x 2 orders = {s['n_pairs']*2} judgements")
    w("")

    # G-1 parse failure rate
    g1v = s["unparsed_rate"]
    g1 = g1v <= 0.02
    w(f"G-1 parse failure rate {g1v:.4f} ({s['unparsed']}/{s['n_pairs']*2})  "
      f"criterion <= 0.02  ->  {'pass' if g1 else 'fail'}")
    w(f"    output truncation rate {s['truncated_rate']:.4f}")

    # Parse failure rate per condition - the protocol requires a
    # per-condition record
    w("")
    w("    valid and order-consistent counts per condition")
    for cond in ("S", "A"):
        sub = [r for r in rows if r["condition"] == cond]
        nv = sum(1 for r in sub if r.get("valid"))
        nc = sum(1 for r in sub if r.get("consistent"))
        w(f"      {cond}: pairs {len(sub)}, both valid {nv}, "
          f"order-consistent {nc}, inconsistent {nv - nc} "
          f"({(nv-nc)/nv:.3f})" if nv else
          f"      {cond}: pairs {len(sub)}, both valid 0")

    # G-2 S accuracy
    S = [r for r in rows if r["condition"] == "S"]
    pt_b, bs_b = boot([agg(S, "both")], 101)
    pt_c, bs_c = boot([agg(S, "cons")], 101)
    lo_b, hi_b = ci(bs_b[:, 0])
    lo_c, hi_c = ci(bs_c[:, 0])
    g2 = lo_b > 0.5
    w("")
    w(f"G-2 S accuracy (both orders) {pt_b[0]:.4f} [{lo_b:.4f}, {hi_b:.4f}]  "
      f"criterion lower bound > 0.5  ->  {'pass' if g2 else 'fail'}")
    w(f"    S accuracy (consistent pairs only)  {pt_c[0]:.4f} "
      f"[{lo_c:.4f}, {hi_c:.4f}]")
    w(f"    {len(agg(S, 'both'))} clusters (instructions), 10,000 bootstraps")

    # Reference values - not a gate
    A = [r for r in rows if r["condition"] == "A"]
    pt_a, bs_a = boot([agg(A, "both"), agg(A, "cons")], 102)
    la, ha = ci(bs_a[:, 0])
    lc, hc = ci(bs_a[:, 1])
    w("")
    w("Reference (not a gate) - the English-selection rate of condition A")
    w(f"    both orders {pt_a[0]:.4f} [{la:.4f}, {ha:.4f}]")
    w(f"    consistent pairs only {pt_a[1]:.4f} [{lc:.4f}, {hc:.4f}]")
    three = {"target": 0, "order": 0, "english": 0}
    for r in A:
        vs = [r.get("vote_te"), r.get("vote_et")]
        if not all(v in ("english", "target") for v in vs):
            continue
        three["target" if vs == ["target", "target"] else
              "english" if vs == ["english", "english"] else "order"] += 1
    n = sum(three.values())
    if n:
        w("    three branches: " + "  ".join(f"{k} {v} ({v/n:.3f})"
                                             for k, v in three.items()))

    w("")
    verdict = "pass" if (g1 and g2) else "fail"
    w(f"Verdict: G-1 {'pass' if g1 else 'fail'}, G-2 "
      f"{'pass' if g2 else 'fail'}  -> gate {verdict}")
    if verdict != "pass":
        w("The full judging is not run. The criteria are not lowered.")
    txt = "\n".join(lines) + "\n"
    (Path("runs/native") / "GATE.txt").write_text(txt, encoding="utf-8")
    print(txt)
    sys.exit(0 if (g1 and g2) else 3)


if __name__ == "__main__":
    main()
