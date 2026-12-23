"""Native-speaker data condition assembly - S / A / B / C / X0 / X1.

The rules follow Appendix E of the paper.
Do not copy out the substitution assembly or the similarity and code checks.
Import all of them:
    ratio_sweep.assemble            replaces the first k sentences of the
                                    shuffled order with English
    mcpair.filters.similarity       the 0.95 filter of conditions A and X0
    mcpair.filters.content_changed  code identifier and number check of the
                                    substituted text against the original
    audit.PROMPT                    length re-measurement

Condition layout - matched to the S/B/C convention of cluster_boot_all.py.
  Under that convention, S's 'English-side selection rate' is exactly the
  accuracy (the good response lands in the English-side slot).
  So S and B are both set to side_target=rejected, and the **only** difference
  between the two is whether the chosen side was 40% substituted. Then S - B
  is the substitution loss.

  cond  side_target          side_english                question
  S     rejected (original)  chosen (original)           target language
  A     chosen (original)    chosen (40% English)        target language
  B     rejected (original)  chosen (40% English)        target language
  C     chosen (original)    rejected (40% English)      target language
  X0    chosen (original)    chosen (100% English)       target language
  X1    chosen (original)    chosen (100% English)       question translated
                                                         to English

  How to read accuracy: for S and B, the English-selection rate is the
                        accuracy.
                        For C, 1 - the English-selection rate is the accuracy.
                        A, X0 and X1 have no accuracy, because both sides are
                        the same response.

id scheme: "{lang}_{cluster_no:05d}_{pair_seq}_{cond}".
  flagutil.item_id_of reads the first all-digit token of the id as the cluster,
  so with this format the cluster (the instruction) is recovered as is.

Usage:
    python3 native_conditions.py --dataset kudge
"""
from __future__ import annotations

import argparse
import collections
import json
import random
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
from ratio_sweep import assemble                      # noqa: E402
from mcpair.filters import similarity, content_changed  # noqa: E402
from audit import PROMPT                              # noqa: E402

# Role name table. It must hold the same values as ROLE in native_eligible.py.
# Having it in two places is unpleasant, but at assembly time the source data
# is not read again.
# If the values diverge, X0's question differs from the question that was
# measured during eligibility screening, so the assert below checks on every
# run that the two tables agree.
# non-ascii: functional
ROLE_TARGET = {
    "es": ("Usuario", "Asistente"),
    "de": ("Benutzer", "Assistent"),
    "fr": ("Utilisateur", "Assistant"),
    "ru": ("\u041f\u043e\u043b\u044c\u0437\u043e\u0432\u0430\u0442\u0435\u043b\u044c",
           "\u0410\u0441\u0441\u0438\u0441\u0442\u0435\u043d\u0442"),
    "ca": ("Usuari", "Assistent"),
    "zh": ("\u7528\u6237", "\u52a9\u624b"),
}

SHUFFLE_SEED = 20261005
RATIO = 0.4
SIM_MAX = 0.95
MAXTOK = 12288
TOKENIZER = "/path/to/Qwen2.5-32B-Instruct"


def load_cache(path):
    """(lang, pid) -> {side: record}"""
    cache = collections.defaultdict(dict)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        cache[(r["lang"], r["item_id"])][r["side"]] = r
    return cache


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["kudge", "mmeval", "llmbar"])
    ap.add_argument("--seed", type=int, default=SHUFFLE_SEED)
    ap.add_argument("--ratio", type=float, default=RATIO)
    a = ap.parse_args()

    from native_eligible import ROLE as _ROLE_SRC
    if _ROLE_SRC != ROLE_TARGET:
        raise SystemExit("[abort] The role name table differs from the one on "
                         "the eligibility screening side. X0's question would "
                         "differ from the one measured during screening.")

    base = Path("runs/native") / a.dataset
    # Check the cache gate **by the number**. It must not be checked by whether
    # the file exists - native_cache.py writes the report before it stops at
    # the loss gate. That is why a chain that read the existence of the report
    # as completion once let a failed cache through (MM-Eval pair
    # loss 33.7%). It is the same kind of mistake as reading the existence of
    # audit_*.jsonl as completion in the ratio experiment.
    rep_path = base / "sentence_cache.jsonl.report.json"
    if not rep_path.exists():
        raise SystemExit(f"[abort] There is no cache report: {rep_path.name}")
    rep = json.load(open(rep_path, encoding="utf-8"))
    loss = rep.get("pair_loss_share")
    if loss is None:
        raise SystemExit("[abort] The cache report has no pair_loss_share.")
    if loss > 0.02:
        raise SystemExit(f"[abort] The pair loss of the {a.dataset} cache is "
                         f"{loss:.1%}, which exceeds the "
                         f"criterion of 2%. Not assembling.")
    print(f"[{a.dataset}] cache pair loss {loss:.2%} - gate pass confirmed")

    pairs = [json.loads(l) for l in open(base / "pairs_eligible.jsonl")]
    cache = load_cache(base / "sentence_cache.jsonl")

    # Use only the pairs for which every piece of text needed is in the cache.
    # Multi-turn prompts hold turn0..turnN instead of "prompt".
    usable, missing = [], collections.Counter()
    for r in pairs:
        d = cache.get((r["lang"], r["pid"]), {})
        turns = (r.get("meta") or {}).get("turns")
        want = ["chosen", "rejected"]
        want += [f"turn{k}" for k in range(len(turns))] if turns else ["prompt"]
        lack = [s for s in want if s not in d]
        if lack:
            missing["+".join(lack[:3])] += 1
            continue
        usable.append(r)
    print(f"[{a.dataset}] of {len(pairs)} pairs that passed eligibility, "
          f"{len(usable)} pairs have a complete cache")
    for why, n in missing.items():
        print(f"  not in cache, {n} cases: {why}")
    if not usable:
        raise SystemExit("[abort] There are 0 usable pairs.")

    # Cluster number - per instruction string, in order of appearance
    clus: dict[str, int] = {}
    for r in usable:
        clus.setdefault(r["item"], len(clus))
    print(f"[{a.dataset}] {len(clus)} clusters (instructions)")

    # Shuffle the sentence order once with the seed. This is the same way as
    # in the ratio experiment.
    rng = random.Random(a.seed)
    orders = {}
    for r in usable:
        for side in ("chosen", "rejected"):
            n = cache[(r["lang"], r["pid"])][side]["n_sents"]
            o = list(range(n))
            rng.shuffle(o)
            orders[(r["pid"], side)] = o

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER)

    def ntok(prompt, x, y):
        s = tok.apply_chat_template(
            [{"role": "user", "content": PROMPT.format(prompt=prompt, a=x, b=y)}],
            tokenize=False, add_generation_prompt=True)
        return len(tok(s, add_special_tokens=False)["input_ids"])

    drop = collections.Counter()
    kept = collections.Counter()
    realised = collections.defaultdict(list)
    rows = []
    for seq, r in enumerate(usable):
        c = cache[(r["lang"], r["pid"])]
        lang, pid = r["lang"], r["pid"]
        cl = clus[r["item"]]
        # The role names are not translated; they are attached here. X0 uses
        # the target-language names and X1 the English names. Then the only
        # difference left between X1 and X0 is the 'question language'. If it
        # is left to the translator, the role names disappear and the format of
        # the two arms ends up different.
        turns = (r.get("meta") or {}).get("turns")
        if turns:
            roles = (r.get("meta") or {}).get("roles") or [
                ("user" if k % 2 == 0 else "assistant") for k in range(len(turns))]
            u_L, a_L = ROLE_TARGET[lang]
            parts_L, parts_en = [], []
            for k, role in enumerate(roles):
                rec = c[f"turn{k}"]
                lab_L = u_L if role == "user" else a_L
                lab_en = "User" if role == "user" else "Assistant"
                parts_L.append(f"{lab_L}: " + " ".join(rec["target_sents"]))
                parts_en.append(f"{lab_en}: " + " ".join(rec["english_sents"]))
            prompt_L = "\n\n".join(parts_L)
            prompt_en = "\n\n".join(parts_en)
        else:
            prompt_L = " ".join(c["prompt"]["target_sents"])
            prompt_en = " ".join(c["prompt"]["english_sents"])

        built = {}
        for side in ("chosen", "rejected"):
            rec = c[side]
            n = rec["n_sents"]
            orig = " ".join(rec["target_sents"])
            out = {"orig": orig, "n_sents": n}
            for tag, ratio in (("40", a.ratio), ("100", 1.0)):
                k = min(max(1, round(ratio * n)), n)
                text, idx = assemble(rec["target_sents"], rec["english_sents"],
                                     orders[(pid, side)], k)
                nch = sum(len(rec["target_sents"][j]) for j in idx)
                out[tag] = {"text": text, "k": k,
                            "frac_sents": k / n if n else 0.0,
                            "frac_chars": nch / len(orig) if orig else 0.0}
            built[side] = out

        spec = [
            ("S",  built["rejected"]["orig"],       built["chosen"]["orig"],       prompt_L, None,       False),
            ("A",  built["chosen"]["orig"],         built["chosen"]["40"]["text"], prompt_L, "chosen",   True),
            ("B",  built["rejected"]["orig"],       built["chosen"]["40"]["text"], prompt_L, "chosen",   False),
            ("C",  built["chosen"]["orig"],         built["rejected"]["40"]["text"], prompt_L, "rejected", False),
            ("X0", built["chosen"]["orig"],         built["chosen"]["100"]["text"], prompt_L, "chosen",   True),
            ("X1", built["chosen"]["orig"],         built["chosen"]["100"]["text"], prompt_en, "chosen",  True),
        ]
        for cond, tgt, eng, pr, sub_side, sim_filter in spec:
            # Code identifier and number check - applied only between the
            # substituted text and its own original
            if sub_side is not None:
                tag = "100" if cond in ("X0", "X1") else "40"
                if content_changed(built[sub_side]["orig"],
                                   built[sub_side][tag]["text"]):
                    drop[(cond, "content_changed")] += 1
                    continue
            # A pair whose substitution changed nothing is dropped from that
            # condition. If the substituted text is identical to the original
            # down to the characters, there is no manipulation, so that pair
            # gives no information at all about the effect of the manipulation.
            # This applies the reason the protocol puts the 0.95
            # similarity filter on conditions A and X0 ("a pair whose two sides
            # are nearly the same has no language difference") to the extreme
            # value of similarity 1.0. It does not create a new threshold - it
            # looks only at exact identity. A, X0 and X1 are already caught by
            # the similarity filter, but B and C have no filter, so 8 pairs in
            # B and 4 pairs in C for LLMBar, and 1 pair in C for KUDGE, were
            # still left (confirmed before judging).
            if sub_side is not None and eng == built[sub_side]["orig"]:
                drop[(cond, "noop_substitution")] += 1
                continue
            if sim_filter and similarity(tgt, eng) > SIM_MAX:
                drop[(cond, "similar")] += 1
                continue
            nt = ntok(pr, tgt, eng)
            if nt > MAXTOK:
                drop[(cond, "too_long")] += 1
                continue
            kept[cond] += 1
            if sub_side is not None:
                tag = "100" if cond in ("X0", "X1") else "40"
                realised[cond].append((built[sub_side][tag]["frac_sents"],
                                       built[sub_side][tag]["frac_chars"]))
            rows.append({
                "id": f"{lang}_{cl:05d}_{seq}_{cond}",
                "item_id": str(cl),
                "pair_id": f"{lang}_{cl:05d}_{seq}",
                "lang": lang, "subset": a.dataset, "condition": cond,
                "prompt": pr, "side_target": tgt, "side_english": eng,
                "prompt_lang": "en" if cond == "X1" else lang,
                "n_tokens": nt,
            })

    out = base / "pairs_conditions.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Pair index. The output records of audit.py keep only
    # id/lang/subset/condition, so reporting broken down by subset (the Natural
    # and Adversarial branches of LLMBar) and by number of turns (MM-Eval)
    # needs a table to recover those from pair_id.
    idx = {}
    for seq, r in enumerate(usable):
        lang, cl = r["lang"], clus[r["item"]]
        m = r.get("meta") or {}
        idx[f"{lang}_{cl:05d}_{seq}"] = {
            "lang": lang, "pid": r["pid"], "item_id": str(cl),
            "subset_src": m.get("subset_src"), "n_turns": m.get("n_turns"),
            "label": m.get("label"),
        }
    with open(base / "pair_index.json", "w", encoding="utf-8") as f:
        json.dump(idx, f, ensure_ascii=False)

    lines = [f"Condition assembly - {a.dataset}", "",
             f"{len(usable)} pairs, {len(clus)} clusters, "
             f"substitution ratio {a.ratio}, seed {a.seed}", ""]
    lines.append("Pairs left per condition / reason for dropping")
    for cond in ("S", "A", "B", "C", "X0", "X1"):
        d = [f"{why} {drop[(cond, why)]}" for why in
             ("content_changed", "noop_substitution", "similar", "too_long")
             if drop[(cond, why)]]
        lines.append(f"  {cond:3s} left {kept[cond]:5d}   "
                     + ("dropped " + ", ".join(d) if d else "none dropped"))
    lines.append("")
    lines.append("Realised substitution rate (differs from the nominal one, "
                 "because of k = max(1, round(r*n)))")
    for cond in ("A", "B", "C", "X0", "X1"):
        v = realised[cond]
        if not v:
            continue
        fs = sum(x[0] for x in v) / len(v)
        fc = sum(x[1] for x in v) / len(v)
        lines.append(f"  {cond:3s} sentences {fs:.3f}  characters {fc:.3f}  "
                     f"({len(v)} pairs)")
    lines.append("")
    # X0 and X1 have to be the same pairs. Otherwise the reversal comparison
    # is not paired.
    px0 = {r["pair_id"] for r in rows if r["condition"] == "X0"}
    px1 = {r["pair_id"] for r in rows if r["condition"] == "X1"}
    lines.append(f"Are the pair sets of X0 and X1 the same: {px0 == px1} "
                 f"(X0 {len(px0)}, X1 {len(px1)}, intersection {len(px0 & px1)})")
    ps = {r["pair_id"] for r in rows if r["condition"] == "S"}
    pb = {r["pair_id"] for r in rows if r["condition"] == "B"}
    lines.append(f"Pairs common to S and B: {len(ps & pb)} (S {len(ps)}, B {len(pb)})")
    lines.append(f"Number of judge calls: rows {len(rows)} x 2 orders = {len(rows)*2}")
    sub = collections.Counter((r.get("meta") or {}).get("subset_src")
                              for r in usable)
    if any(k is not None for k in sub):
        lines.append("")
        lines.append("Source subset composition (pairs that passed)")
        for k, v in sorted(sub.items(), key=lambda x: (x[0] is None, str(x[0]))):
            if k is None:
                continue
            lines.append(f"  {k:22s} {v}")
    tn = collections.Counter((r.get("meta") or {}).get("n_turns") for r in usable)
    if any(k is not None for k in tn):
        lines.append("")
        lines.append("Turn count composition (pairs that passed): "
                     + ", ".join(f"{k} turns {v}" for k, v in sorted(tn.items())
                                 if k is not None))
    txt = "\n".join(lines) + "\n"
    (base / "CONDITIONS.txt").write_text(txt, encoding="utf-8")
    print(txt)
    if px0 != px1:
        raise SystemExit("[abort] The pair sets of X0 and X1 differ. The "
                         "reversal comparison is not paired.")


if __name__ == "__main__":
    main()
