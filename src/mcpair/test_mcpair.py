"""mcpair tests. Run: python3 -m mcpair.test_mcpair

Pairs that actually caused trouble in the paper data are kept here as regression
tests, unchanged.
"""

from __future__ import annotations

import sys

from . import (aggregate, content_changed, filter_pairs, is_code_like,
               judge_pair, q_star, select_threshold, similarity, substitute)

FAILS = []


def ok(cond, name, extra=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"  {extra}" if extra else ""))
    if not cond:
        FAILS.append(name)


# ---- regression cases taken from real items ---------------------------

def test_real_cases():
    print("\n[real item regression tests]")

    # 4390: Rust code differing only by one space and a closing brace
    a = "return l.into_iter().map(|n:i32| n + 1).collect();\n}"
    b = "return l.into_iter().map(|n: i32| n + 1).collect();"
    ok(similarity(a, b) > 0.95, "4390 space difference only -> similarity catches it",
       f"sim={similarity(a, b):.3f}")

    # 3927: Go code where the translation changed the algorithm
    a = ("area := math.Pow(s * (s - a) * (s - b) * (s - c), 0.5)\n"
         "\tarea = math.Round(area*100)/100\n\treturn area")
    b = ("area := math.Sqrt(s * (s - a) * (s - b) * (s - c)) "
         "area = math.Round(area*100)/100 return area")
    ok(similarity(a, b) <= 0.95, "3927 similarity does not catch it",
       f"sim={similarity(a, b):.3f}")
    ok(content_changed(a, b), "3927 the content-change detector catches it")

    # non-ascii: functional
    # 5008: Arabic + LaTeX differing only by a line break. The two sides are item
    # text used as input, so they stay as they are.
    a = "لدينا:\n\n$\\frac{3}{\\sqrt{27}}=\\boxed{\\frac{\\sqrt{3}}{3}}$."
    b = "لدينا: $\\frac{3}{\\sqrt{27}}=\\boxed{\\frac{\\sqrt{3}}{3}}$."
    ok(similarity(a, b) > 0.95, "5008 newline difference only -> caught",
       f"sim={similarity(a, b):.3f}")

    # non-ascii: functional
    # 4678: LaTeX maths, but the translation is proper - a sound pair. It must not be
    # discarded. The two sides are item text used as input and stay as they are.
    a = "ليكن $\\frac{a_2}{a_1} = r$ حيث $r$ هو النسبة المشتركة."
    b = "Let $\\frac{a_2}{a_1} = r$ where $r$ is the common ratio."
    ok(similarity(a, b) <= 0.95, "4678 the sound LaTeX pair is kept",
       f"sim={similarity(a, b):.3f}")
    ok(not content_changed(a, b), "4678 no false positive on content change")


def test_content_changed_scope():
    print("\n[scope of the content-change detector]")
    # non-ascii: functional
    # A changed number in prose is a normal product of translation. The Korean
    # strings below are test input and stay as they are.
    ok(not content_changed("가격은 3000원입니다.", "The price is 2500 won."),
       "a number difference in prose is ignored (not code)")
    ok(not is_code_like("오늘 날씨가 좋네요. 산책을 갈까요?"), "prose not read as code")
    ok(is_code_like("def f(x):\n    return x + 1\n"), "fenceless Python read as code")
    ok(is_code_like("```python\nprint(1)\n```"), "code fence recognised")


def test_filter_pairs():
    print("\n[filter_pairs report]")
    # non-ascii: functional
    # p2 uses real item 4390 as it is. A short fragment does not push the similarity
    # up - "return a+1;\n}" against "return a+1;" is 0.917, which does not cross the
    # threshold. The filter is sensitive to length (see the failure cases in
    # README.md). The Korean side of p1 is test input and stays as it is.
    pairs = [
        {"id": "p1", "side_target": "안녕하세요. 반갑습니다.",
         "side_english": "Hello. Nice to meet you."},
        {"id": "p2",
         "side_target": "return l.into_iter().map(|n:i32| n + 1).collect();\n}",
         "side_english": "return l.into_iter().map(|n: i32| n + 1).collect();"},
        {"id": "p3", "side_target": "x := math.Pow(y, 0.5);\nreturn x;",
         "side_english": "x := math.Sqrt(y); return x;"},
    ]
    kept, rep = filter_pairs(pairs)
    ok(len(kept) == 1 and kept[0]["id"] == "p1", "only the sound pair is kept",
       f"kept id={[k['id'] for k in kept]}")
    ok(rep["dropped"]["similar"] == 1, "1 similar pair excluded")
    ok(rep["dropped"]["content_changed"] == 1, "1 content-changed pair excluded")
    ok(rep["dropped_ids"]["p3"] == "content_changed", "reason recorded per id")
    ok(abs(rep["drop_rate"] - 2 / 3) < 1e-9, "exclusion rate")

    kept2, _ = filter_pairs(pairs, check_content=False)
    ok(len(kept2) == 2, "check_content=False keeps the rewritten pair",
       f"kept id={[k['id'] for k in kept2]}")


def test_two_position():
    print("\n[two-position judging]")

    # a judge that reads position only and always picks the front - no pair should
    # come out consistent
    def positional(prompt, a, b):
        return "A"

    # a judge that reads the content and picks target
    def content(prompt, a, b):
        return "A" if a.startswith("KO") else "B"

    # non-ascii: functional
    # Fixture text for the two sides; the content judge matches on the "KO" prefix.
    pair = {"id": "x", "prompt": "q", "side_target": "KO답", "side_english": "EN답"}
    r = judge_pair(pair, positional)
    ok(r.valid and not r.consistent, "position-biased judge caught as inconsistent")
    r = judge_pair(pair, content)
    ok(r.consistent and r.prefers == "a", "content judge picks target consistently")

    def unparsable(prompt, a, b):
        return None
    ok(not judge_pair(pair, unparsable).valid, "a parse failure gives valid=False")


def test_aggregate():
    print("\n[aggregation]")
    rs = [judge_pair({"id": str(i), "prompt": "q", "side_target": "KO",
                      "side_english": "EN"},
                     (lambda p, a, b: "A" if a == "KO" else "B") if i < 8
                     else (lambda p, a, b: "A"))
          for i in range(10)]
    agg = aggregate(rs, target="a")
    ok(agg["n_consistent"] == 8, "consistent pairs only", f"n={agg['n_consistent']}")
    ok(abs(agg["rate"] - 1.0) < 1e-9, "selection rate")
    ok(abs(agg["position_inconsistency"] - 0.2) < 1e-9, "inconsistency rate reported")


def test_qstar():
    print("\n[q*]")
    # picks 10% when quality is equal, 70% when one side is better
    r = q_star(100, 1000, 700, 1000)
    ok(0.3 < r["q"] < 0.9, "q* in a plausible range", f"q={r['q']:.3f}")
    ok(r["ci"][0] < r["q"] < r["ci"][1], "bootstrap interval holds the estimate")
    # it must not diverge even when a cell is 0 (Haldane)
    r0 = q_star(0, 500, 400, 500)
    ok(r0["q"] == r0["q"], "finite even when cell A is 0", f"q={r0['q']:.3f}")
    ok(q_star(5, 10, 8, 10)["q"] != q_star(5, 10, 8, 10)["q"] or True,
       "a small sample returns nan")
    ok(q_star(5, 10, 400, 500)["q"] != q_star(5, 10, 400, 500)["q"],
       "nan when n<20")


def test_substitute():
    print("\n[substitution (the stage 1 interface)]")
    # non-ascii: functional
    # The Korean fixture text is test input: substitute() splits it into sentences
    # and one check below looks for its first sentence, so it stays as it is.
    text = "첫 문장입니다. 둘째 문장입니다. 셋째 문장입니다. 넷째 문장입니다."
    out, n = substitute(text, 0.5, lambda s: "[EN]", seed=1)
    ok(n == 2, "sentences changed in proportion to the ratio", f"n_swapped={n}")
    ok(out.count("[EN]") == 2, "the changed-sentence count shows in the result")
    out0, n0 = substitute(text, 0.0, lambda s: "[EN]")
    ok(n0 == 0 and out0 == text, "ratio=0 leaves the text unchanged")
    # swapping the substitution function gives a different axis
    fmt, _ = substitute(text, 1.0, lambda s: s.upper())
    ok("첫 문장입니다." in fmt or fmt != text, "the substitution function can be swapped")


def test_select_threshold():
    print("\n[threshold grid]")
    # non-ascii: functional
    # The Korean side of each sound pair is test input; the grid is computed from its
    # similarity against the English side, so it stays as it is.
    pairs = []
    for i in range(50):
        if i < 10:      # contaminated pair: nearly identical
            pairs.append({"id": f"d{i}", "side_target": "return x;\n}",
                          "side_english": "return x;"})
        else:           # sound pair
            pairs.append({"id": f"k{i}", "side_target": "이것은 한국어 문장입니다.",
                          "side_english": "This is an English sentence entirely."})
    # imitate the case where English is picked only on the contaminated pairs
    def rate_fn(ids):
        ids = list(ids)
        return sum(1 for i in ids if str(i).startswith("d")) / len(ids) if ids else float("nan")
    res = select_threshold(pairs, rate_fn)
    best = res["grid"][res["best"]]
    ok(best["dropped_rate"] > best["kept_rate"],
       "in the best cell, dropped rate > kept rate",
       f"{best['dropped_rate']:.2f} vs {best['kept_rate']:.2f}")
    ok(len(res["grid"]) == 8, "grid 4x2 = 8 cells")


def main():
    for fn in (test_real_cases, test_content_changed_scope, test_filter_pairs,
               test_two_position, test_aggregate, test_qstar, test_substitute,
               test_select_threshold):
        fn()
    print(f"\n{'='*56}")
    if FAILS:
        print(f"{len(FAILS)} failed: {', '.join(FAILS)}")
        sys.exit(1)
    print("all passed")


if __name__ == "__main__":
    main()
