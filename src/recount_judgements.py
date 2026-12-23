"""Total judgement count for the body - counted once per (experiment, judge).

The first attempt summed files across directories and double-counted three judges that
exist in both `runs/judges/` and `server_backup/judges/` with identical contents. Counting
by file is wrong whenever the same run is stored twice, which is the normal state of this
tree.

So the unit here is (experiment, alias). Where two paths hold the same alias for the same
experiment, the larger file is taken and the duplicate is reported rather than added.

A pair is judged twice, once in each order, so both the pair count and the judgement count
are printed. Whichever the paper says has to match the word it uses.

Invalid outputs are excluded by name and listed separately, so that the exclusion is
visible rather than implied.

    python3 recount_judgements.py
"""
from __future__ import annotations

import glob
import hashlib
import os
import re
from collections import OrderedDict, defaultdict

# Runs that were voided. Kept on disk with a README, never counted.
VOID = ("invalid_x3tr_iso_bug", "invalid_fix_v1_labels")

GROUPS = OrderedDict([
    ("main audit, conditions A/B/C/P",
     ["runs/judges/audit_*.jsonl", "server_backup/judges/audit_*.jsonl"]),
    ("prompt interventions",
     ["runs/intervene/audit_*.jsonl", "runs/intervene_api/audit_*.jsonl"]),
    ("mitigations M1, M3, debias",
     ["runs/debias/audit_*.jsonl", "runs/m3/audit_*.jsonl"]),
    ("criteria-clause ablation", ["runs/criteria/audit_*.jsonl"]),
    ("base models", ["runs/base/audit_*.jsonl"]),
    ("cross experiment X0/X1",
     ["runs/judges_cross_local/audit_*_cross.jsonl",
      "runs/judges_cross_local/audit_*_sw10x.jsonl",
      "runs/judges_cross04/audit_*.jsonl", "runs/judges_sw10x/audit_*.jsonl"]),
    ("third-language control X3a/X3b",
     ["runs/judges_cross_local/audit_*_x3.jsonl", "runs/judges_x3/audit_*.jsonl"]),
    ("substitution extension X3c/d/e",
     ["runs/judges/audit_*_x3ext.jsonl", "runs/judges_x3ext/audit_*.jsonl"]),
    ("Turkish X3f",
     ["runs/judges/audit_*_x3tr.jsonl", "runs/judges_x3tr/audit_*.jsonl"]),
    ("Japanese X3g",
     ["runs/judges/audit_*_x3ja.jsonl", "runs/judges_x3ja/audit_*.jsonl"]),
    ("judging-instruction language", ["runs/instrlang/judgments/audit_*.jsonl"]),
    ("instruction repair, re-judging, diagnostics",
     ["runs/instrlang/judgments_fix/audit_*.jsonl",
      "runs/instrlang/judgments_fix_api/audit_*.jsonl",
      "runs/instrlang/rejudge/audit_*.jsonl",
      "runs/instrlang/el_gpu/audit_*.jsonl",
      "runs/instrlang/el_gemini_fix/audit_*.jsonl",
      "runs/instrlang/id_retry/audit_*.jsonl"]),
])


def content_hash(path):
    """Hash of the whole file. Two stores of one run match; two runs never do.

    Earlier versions compared the path, then the line count, then the first record. Each
    failed differently. The first record is the weakest of the three: the voided Turkish
    run and its valid re-run both begin with ar_273_X3f, because the pair file is in the
    same order. Comparing first records separates different arms and not two runs of the
    same arm. A whole-file hash does not care about length, order or the first line.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lines(path):
    n = 0
    with open(path, errors="replace") as f:
        for _ in f:
            n += 1
    return n


def main() -> None:
    L = []

    def p(s=""):
        print(s)
        L.append(s)

    p("Total judgements, counted once per (experiment, judge)")
    p("")
    p("  A pair is judged twice, once in each order. Both counts are given.")
    p("  A duplicate is the same alias stored twice with identical content. Two")
    p("  directories holding the same alias for different arms are not duplicates and are")
    p("  both counted.")
    p("")
    grand_pairs = 0
    dupes = []
    voided = []
    for name, pats in GROUPS.items():
        best = {}
        for pat in pats:
            for f in sorted(glob.glob(pat)):
                base = os.path.basename(f)
                if "/summary_" in f or "/cost_" in f:
                    continue
                if any(v in f for v in VOID):
                    voided.append((f, lines(f)))
                    continue
                n = lines(f)
                # The key is (directory, basename), not the basename alone. Two
                # directories can hold the same alias for **different** experiments:
                # judges_cross04 is the 0.4 substitution ratio and judges_sw10x is 1.0,
                # and the four instrlang directories are four different arms. Keying on
                # the basename merged those and silently dropped 5,398 pairs.
                #
                # A real duplicate is the same alias for the same experiment stored twice,
                # which is detected by identical content, not by name.
                key = (os.path.dirname(f), base)
                best[key] = (f, n)
                # Identical length is not enough. The Arabic repair arm and the Greek
                # repair arm are both 297 pairs and are different languages, so a
                # length match merged them and lost 297 pairs. Compare the first line:
                # two stores of one run agree on it, two different arms do not.
                for (d0, b0), (f0, n0) in list(best.items()):
                    if b0 == base and (d0, b0) != key and n0 == n \
                            and content_hash(f0) == content_hash(f):
                        dupes.append((name, base, f0, n0, f, n))
                        best.pop(key, None)
                        break
        tot = sum(n for _, n in best.values())
        grand_pairs += tot
        p("  %-42s %9s pairs  (%d files)" % (name, f"{tot:,}", len(best)))
    p("")
    p("  %-42s %9s" % ("total pairs", f"{grand_pairs:,}"))
    p("  %-42s %9s" % ("total judgements (pairs x 2)", f"{grand_pairs * 2:,}"))
    p("")
    if dupes:
        p(f"  Duplicates found and counted once: {len(dupes)}")
        for name, base, p1, n1, p2, n2 in dupes:
            p(f"    {base}  in {os.path.dirname(p1)} and {os.path.dirname(p2)}  "
              f"(identical, {n1:,} lines)")
        p("")
    if voided:
        p(f"  Voided runs excluded: {len(voided)} file(s), "
          f"{sum(n for _, n in voided):,} pairs")
        for f, n in voided:
            p(f"    {f}  {n:,}")
    else:
        p("  No voided-run files were found under this tree. They are on the server, so")
        p("  this exclusion is vacuous here and the server copy must be checked separately.")
    open("runs/JUDGEMENT_TOTAL.txt", "w").write("\n".join(L) + "\n")
    print("\nwritten -> runs/JUDGEMENT_TOTAL.txt")


if __name__ == "__main__":
    main()
