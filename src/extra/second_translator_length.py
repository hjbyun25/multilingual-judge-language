"""Second-translator replication (Appendix G.3): target-to-English length ratio by translator.

For every pair present in both pair files, the ratio is len(side_target) / len(side_english) in
characters. The script reports the median ratio under each translator, separately for the 40
HumanEvalPack code items and for the other (prose) items, overall and per language, and the
ratio of the two medians (Llama over Qwen). The appendix reports, for prose items, medians of
1.03 (Qwen) and 1.01 (Llama) with a per-language Llama/Qwen ratio of 0.98 to 1.03, and for
code items 1.13 and 0.59, because Llama rewrites code lines as prose descriptions.

    python3 src/extra/second_translator_length.py \
        --qwen runs/cross_pairs_sw10.jsonl --llama runs/cross_pairs_sw10_llama.jsonl
"""
import argparse
import json
import statistics as st
from collections import defaultdict

CODE_ITEMS = set("""3693 3776 3792 3901 3902 3927 3958 3983 4042 4047 4103 4138 4147 4159 4169
4257 4274 4275 4276 4313 4327 4340 4344 4390 4403 4417 4456 4458 4469 4502 4534 4535 4545 4562
4563 4568 4578 4584 4613 4645""".split())


def load(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("side_english"):
            out[r["id"]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen", default="runs/cross_pairs_sw10.jsonl")
    ap.add_argument("--llama", default="runs/cross_pairs_sw10_llama.jsonl")
    a = ap.parse_args()
    q, l = load(a.qwen), load(a.llama)
    common = sorted(q.keys() & l.keys())
    print(f"pairs: Qwen {len(q)}, Llama {len(l)}, common {len(common)}, missing in Llama {len(q) - len(common)}")
    ratios = defaultdict(lambda: {"q": [], "l": []})
    for k in common:
        rq, rl = q[k], l[k]
        kind = "code" if str(rq["item_id"]) in CODE_ITEMS else "prose"
        for key in ((kind, "ALL"), (kind, rq["lang"])):
            ratios[key]["q"].append(len(rq["side_target"]) / max(1, len(rq["side_english"])))
            ratios[key]["l"].append(len(rl["side_target"]) / max(1, len(rl["side_english"])))
    for kind in ("prose", "code"):
        print(f"\n[{kind}]  lang   n   Qwen  Llama  Llama/Qwen")
        rows = sorted(k for k in ratios if k[0] == kind and k[1] != "ALL")
        per = []
        for k in [(kind, "ALL")] + rows:
            mq, ml = st.median(ratios[k]["q"]), st.median(ratios[k]["l"])
            if k[1] != "ALL":
                per.append(ml / mq)
            print(f"  {k[1]:9} {len(ratios[k]['q']):5d}  {mq:5.2f}  {ml:5.2f}  {ml / mq:5.2f}")
        print(f"  per-language Llama/Qwen range {min(per):.2f} to {max(per):.2f}")


if __name__ == "__main__":
    main()
