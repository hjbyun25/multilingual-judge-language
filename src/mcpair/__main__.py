"""Command-line tool.

    python3 -m mcpair filter pairs.jsonl --out kept.jsonl --report report.json
    python3 -m mcpair grid pairs.jsonl --audit audit.jsonl
    python3 -m mcpair report audit.jsonl --pairs pairs.jsonl

filter  filters a pair file and writes the kept pairs and a report
grid    computes the threshold grid (needs an audit file that has been judged)
report  applies the filter and reports selection rate, inconsistency rate and q*
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict

from .filters import filter_pairs, select_threshold
from .protocol import q_star, wilson


def read_jsonl(path):
    out = []
    with open(path) as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue          # last line truncated by a stop
    return out


def cmd_filter(a):
    pairs = read_jsonl(a.pairs)
    kept, rep = filter_pairs(pairs, a.sim_max, not a.no_content,
                             a_key=a.a_key, b_key=a.b_key, id_key=a.id_key)
    print(f"total {rep['n_total']}  kept {rep['n_kept']}  "
          f"excluded {rep['drop_rate']:.1%}")
    for k, v in rep["dropped"].items():
        print(f"  {k:16} {v}")
    if a.out:
        with open(a.out, "w") as f:
            for p in kept:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"kept pairs -> {a.out}")
    if a.report:
        json.dump(rep, open(a.report, "w"), ensure_ascii=False, indent=2)
        print(f"report -> {a.report}")


def cmd_grid(a):
    pairs = read_jsonl(a.pairs)
    aud = {r[a.id_key]: r for r in read_jsonl(a.audit)}

    def rate_fn(ids):
        k = n = 0
        for i in ids:
            r = aud.get(i)
            if r and r.get("condition", a.condition) == a.condition \
                    and r.get("consistent"):
                n += 1
                k += r.get("prefers") == a.target
        return k / n if n else float("nan")

    res = select_threshold(pairs, rate_fn, a_key=a.a_key, b_key=a.b_key,
                           id_key=a.id_key)
    print(f"{'setting':26}{'exclusion':>9}{'kept rate':>12}{'dropped rate':>14}")
    for k, v in res["grid"].items():
        mark = "  <- best" if k == res["best"] else ""
        print(f"{k:26}{v['drop_rate']:>9.1%}{v['kept_rate']:>12.4f}"
              f"{v['dropped_rate']:>14.4f}{mark}")
    print("\nPick the cell where the dropped rate is highest. If the exclusion rate "
          "rises while that value falls, sound pairs are being discarded too.")


def cmd_report(a):
    aud = read_jsonl(a.audit)
    drop = set()
    if a.pairs:
        _, rep = filter_pairs(read_jsonl(a.pairs), a.sim_max, not a.no_content,
                              a_key=a.a_key, b_key=a.b_key, id_key=a.id_key)
        drop = set(rep["dropped_ids"])
        print(f"filter: {len(drop)} pairs excluded ({rep['drop_rate']:.1%})\n")
    cells = defaultdict(lambda: [0, 0, 0, 0])   # k, n_cons, n_valid, n
    for r in aud:
        if r.get(a.id_key) in drop:
            continue
        c = cells[r.get("condition", "ALL")]
        c[3] += 1
        c[2] += bool(r.get("valid"))
        if r.get("consistent"):
            c[1] += 1
            c[0] += r.get("prefers") == a.target
    print(f"{'cond':8}{'rate':>9}{'95% CI':>18}{'incons':>10}{'cons/valid':>14}")
    for cond in sorted(cells):
        k, nc, nv, _ = cells[cond]
        p, lo, hi = wilson(k, nc)
        inc = 1 - nc / nv if nv else float("nan")
        print(f"{cond:8}{p:>9.4f}  [{lo:.4f},{hi:.4f}]{inc:>10.3f}{nc:>7}/{nv:<7}")
    if a.equal in cells and a.better in cells:
        ke, ne, _, _ = cells[a.equal]
        kb, nb, _, _ = cells[a.better]
        q = q_star(ke, ne, kb, nb)
        print(f"\nq* = {q['q']:.3f}  [{q['ci'][0]:.3f}, {q['ci'][1]:.3f}]   "
              f"(beta0={q['beta0']:.3f}, n={ne}+{nb})")
        print("To offset the bias, the other side needs this much quality advantage.")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mcpair", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a-key", default="side_target")
    ap.add_argument("--b-key", default="side_english")
    ap.add_argument("--id-key", default="id")
    ap.add_argument("--sim-max", type=float, default=0.95)
    ap.add_argument("--no-content", action="store_true",
                    help="turn off code content-change detection")
    ap.add_argument("--target", default="english",
                    help="side counted as selected (the prefers value in audit)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("filter")
    f.add_argument("pairs")
    f.add_argument("--out")
    f.add_argument("--report")
    f.set_defaults(fn=cmd_filter)

    g = sub.add_parser("grid")
    g.add_argument("pairs")
    g.add_argument("--audit", required=True)
    g.add_argument("--condition", default="A")
    g.set_defaults(fn=cmd_grid)

    r = sub.add_parser("report")
    r.add_argument("audit")
    r.add_argument("--pairs", help="if given, apply the filter before aggregating")
    r.add_argument("--equal", default="A", help="condition where quality is equal")
    r.add_argument("--better", default="B", help="condition where one side is better")
    r.set_defaults(fn=cmd_report)

    a = ap.parse_args(argv)
    a.fn(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
