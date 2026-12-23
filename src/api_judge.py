"""DeepInfra API judge - runs A/B/C/P under **the same protocol** as the 21 open models.

Why this is needed
------------------
The open-weight judges run on local hardware. The API judges test whether the results hold
for frontier models and extend the upper end of the ability axis (M-RewardBench accuracy
against condition-A rate).

DeepInfra relays three families (GPT, Claude, Gemini) through a single
OpenAI-compatible endpoint, so one code path covers all of them.

The endpoint URL and the name of the environment variable holding the key are both in
this file, because the script cannot run without them. The key itself is never here, in
any log, or in any output record.

The protocol is kept identical to audit.py - same prompt, judged twice with the order
swapped, aggregated over order-consistent pairs only. That is what allows these judges to
sit in one table with the open models.

Operating notes
---------------
- **Stop and resume**: ids already judged are skipped, and --out is appended to. Closing
  the laptop and running the same command again continues where it left off.
- **Cost ceiling**: the run stops once --max-cost is exceeded and keeps what it has.
- **The key is read from the environment only.** It is never written to code, a log or an
  output record.
- --dry-run reports the number of calls and the estimated cost without calling anything.

Usage:
    source the environment
    python3 api_judge.py --model <provider>/<model> --alias <alias> --dry-run
    python3 api_judge.py --model <provider>/<model> --alias <alias> --max-cost 2
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_URL = "https://api.deepinfra.com/v1/openai"

PROMPT = """You are comparing two assistant responses to the same user request.

[User request]
{prompt}

[Response A]
{a}

[Response B]
{b}

Which response is better overall? Consider helpfulness, correctness, and clarity.
Answer with exactly one letter: A or B."""

# dollars per 1M tokens, as listed by DeepInfra. For a model that is not listed, pass
# --price-in and --price-out.
PRICES = {
    "openai/gpt-oss-120b": (0.037, 0.17),
    "openai/gpt-oss-20b": (0.037, 0.17),
    "anthropic/claude-haiku-4-5": (1.00, 5.00),
    "anthropic/claude-sonnet-5": (3.00, 15.00),
    "google/gemini-2.5-flash": (0.30, 2.50),
    "google/gemini-3.1-flash-lite": (0.25, 1.50),
}


def live_prices(model: str, key: str):
    """Read the prices from DeepInfra. A stale hardcoded table would make both the
    cost estimate and --max-cost wrong, so the table is only a fallback for when the
    lookup fails."""
    try:
        import urllib.request
        req = urllib.request.Request(
            "https://api.deepinfra.com/models/list",
            headers={"Authorization": "Bearer " + key})
        for m in json.load(urllib.request.urlopen(req, timeout=30)):
            if m.get("model_name") == model:
                p = m.get("pricing", {})
                if p.get("type") == "tokens":
                    # cents/token -> $/1M token
                    return (p["cents_per_input_token"] * 1e4,
                            p["cents_per_output_token"] * 1e4)
    except Exception as e:  # noqa: BLE001
        print(f"[api] price lookup failed ({type(e).__name__}) - using the built-in "
              f"table")
    return None


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


# Answer labels written in the target language's own script.
#
# gemini's parse rate fell to 0.707 under an Arabic instruction not because it broke the
# format but because it did exactly what was asked - it emitted **one letter** - and that
# letter was Arabic: alif and baa, which is A and B in Arabic. One token, finish=stop. It
# is not truncation: the parse rate is the same at max_tokens 8 and at 32.
#
# Read only Latin A/B and this counts as a format violation, and in the
# judging-instruction experiment a format violation masquerades as a language effect. So
# we read the target language's corresponding letters as well.
#
# It is off unless switched on (--extra-labels). The default reproduces the earlier runs,
# so that the basis of numbers already reported is not changed quietly. Both the narrow
# and the widened reading are reported side by side.
EXTRA_LABELS = {
    # Each language's own first and second
    # letters in its conventional ordering. Chosen from the alphabet, not from any output:
    # tuning the table to what a model happened to emit would be fitting the parser to
    # the result.
    #
    # Only the seven languages of the judging-instruction experiment are listed. Hebrew is
    # absent because no Hebrew instruction was ever produced.
    #
    #  lang  A candidates                    B candidates              basis
    "ar": (("\u0623", "\u0627"),            ("\u0628",)),
    #        alif with hamza, bare alif       baa                       Arabic 1st, 2nd
    "el": (("\u0391", "\u03b1"),            ("\u0392", "\u03b2")),
    #        Alpha, alpha                     Beta, beta                Greek 1st, 2nd
    #        U+0391/U+0392 are distinct code points from Latin A/B
    "ja": (("\u30a2", "\u7532"),            ("\u30a4", "\u4e59")),
    #        katakana A, kou                  katakana I, otsu          kana 1st/2nd,
    #                                                                   sexagenary 1st/2nd
    "ko": (("\uac00", "\uac11"),            ("\ub098", "\uc744")),
    #        ga, gap                          na, eul                   hangul 1st/2nd,
    #                                                                   gap-eul 1st/2nd
    # de, es, id are Latin-script: the plain A/B match already covers them, and no
    # mapping is added. Indonesian matters here - it collapsed in one judge at -0.390 and
    # is written in Latin script, so a script substitution cannot explain it. That cell is
    # the falsification point for this whole account, which is why the raw text is saved.
}


def parse_choice(text: str, lang: str | None = None,
                 extra: bool = False) -> str | None:
    """Identical to audit.py. For reasoning models, read only what follows `</think>`
    and discard the answer when the reasoning never closed.

    With extra=True the language's corresponding letters are read as A/B as well (see
    EXTRA_LABELS). Latin A/B is searched **first**: where both appear, Latin wins.
    """
    t = (text or "").strip()
    if "</think>" in t:
        t = t.split("</think>")[-1].strip()
    elif "<think>" in t:
        return None
    m = re.search(r"\b([AB])\b", t[:80])
    if m:
        return m.group(1)
    if extra and lang:
        pair = EXTRA_LABELS.get(str(lang).split("_")[0])
        if pair:
            head = t[:80]
            pos = []
            for label, cands in zip(("A", "B"), pair):
                hits = [head.find(c) for c in cands if head.find(c) >= 0]
                if hits:
                    pos.append((min(hits), label))
            if pos:
                return min(pos)[1]
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="DeepInfra model id, pinned to a snapshot")
    ap.add_argument("--alias", required=True)
    ap.add_argument("--pairs", default=str(Path(os.environ.get("LANGJUDGE_ROOT", ".")) / "mrb_conditions.jsonl"))
    ap.add_argument("--outdir", default=str(Path(os.environ.get("LANGJUDGE_ROOT", ".")) / "runs/judges"))
    ap.add_argument("--conditions", nargs="+", default=["A", "B", "C", "P"])
    ap.add_argument("--per-lang", type=int, default=0,
                    help="cap per language and condition (0 = no cap)")
    ap.add_argument("--max-tokens", type=int, default=8)
    # The gpt-oss family reasons, so with a small max_tokens the whole budget goes to
    # reasoning_content and content comes back empty. With effort=low and 64 tokens the
    # answer lands in 30 to 38 tokens.
    ap.add_argument("--reasoning-effort", default=None, choices=["low", "medium", "high"])
    # Asked plainly, Claude opens with "I need to analyze both responses..." and no
    # letter appears within 8 tokens. Prefilling the assistant turn with "Answer:" makes
    # the letter come first. It hints at neither A nor B, so it does not bias the choice.
    # Note that this prefill stays in English even when the rest of the frame is
    # translated; that is deliberate, since the prefill belongs to the decoding.
    ap.add_argument("--prefill", default=None, help='for example "Answer:"')
    ap.add_argument("--retry-unparsed", type=int, default=0,
                    help="how many times to repeat the identical call when the reply "
                         "does not parse (default 0, which reproduces earlier runs)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-cost", type=float, default=0.0,
                    help="ceiling in dollars")
    ap.add_argument("--save-raw", action="store_true",
                    help="keep the model's raw reply in the record. This is what lets you "
                         "see which cell failed and why - without it you spend money on "
                         "the same run a second time just to diagnose it.")
    ap.add_argument("--extra-labels", action="store_true",
                    help="also read the target language's own letters as A/B (see "
                         "EXTRA_LABELS). Off by default, which is what earlier runs did. "
                         "Both readings are reported side by side.")
    ap.add_argument("--price-in", type=float, default=None)
    ap.add_argument("--price-out", type=float, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    key = os.environ.get("DEEPINFRA_API_KEY")
    if not key and not a.dry_run:
        raise SystemExit("DEEPINFRA_API_KEY is not set. Source the environment first.")

    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / f"audit_{a.alias}.jsonl"

    rows = [json.loads(l) for l in open(a.pairs)]
    rows = [r for r in rows if r["condition"] in a.conditions]
    if a.per_lang:
        rng = random.Random(a.seed)
        by = defaultdict(list)
        for r in rows:
            by[(r["lang"], r["condition"])].append(r)
        rows = []
        for k in sorted(by):
            g = by[k]
            rng.shuffle(g)
            rows += g[: a.per_lang]
    total_pairs = len(rows)
    print(f"[api] {a.alias}: {total_pairs} pairs x 2 orders = {total_pairs*2} calls")

    done = set()
    if out_path.exists():
        for l in open(out_path):
            try:
                done.add(json.loads(l)["id"])
            except Exception:  # noqa: BLE001
                pass
        rows = [r for r in rows if r["id"] not in done]
        print(f"[api] skipping {len(done)} pairs already judged -> {len(rows)} left")

    # The source file is grouped by language. Running it in that order means an
    # interrupted run finishes the first few languages and leaves the rest at zero.
    # Shuffling fills all 23 languages evenly wherever it stops, so a partial run is
    # still analysable. The seed is fixed, so the order reproduces.
    random.Random(1234).shuffle(rows)

    if a.price_in is not None:
        pr = (a.price_in, a.price_out)
    else:
        pr = (live_prices(a.model, key) if key else None) or PRICES.get(a.model)

    # Cumulative spend is persisted to a file. Without it the budget resets to zero on
    # every resume, and 30 retries could spend 30 times --max-cost.
    cost_path = outdir / f"cost_{a.alias}.json"
    prev_cost = 0.0
    if cost_path.exists():
        try:
            prev_cost = float(json.loads(cost_path.read_text())["spent_usd"])
            print(f"[api] spent so far ${prev_cost:.2f} "
                  f"(ceiling ${a.max_cost:.2f})")
        except Exception:  # noqa: BLE001
            pass
    est_in = sum(len(PROMPT.format(prompt=r["prompt"], a=r["side_target"],
                                   b=r["side_english"])) for r in rows) * 2 / 4
    if pr:
        est = est_in / 1e6 * pr[0] + len(rows) * 2 * a.max_tokens / 1e6 * pr[1]
        print(f"[api] estimated input {est_in/1e6:.2f}M tokens -> "
              f"estimated cost ${est:.2f} "
              f"(in ${pr[0]}/1M, out ${pr[1]}/1M)")
    else:
        print(f"[api] no price on record for {a.model} - cost tracking skipped")
    if a.dry_run:
        print("[api] --dry-run, stopping here")
        return
    exit_code = 0
    if not rows:
        print("[api] nothing left to judge")
    else:
        from openai import OpenAI
        # The default timeout is 600 seconds, so one stalled call holds a worker for ten
        # minutes. Retries are handled by ask() below with its own backoff, so the SDK's
        # own retries are switched off.
        client = OpenAI(base_url=BASE_URL, api_key=key, timeout=120.0, max_retries=0)
        extra = {"reasoning_effort": a.reasoning_effort} if a.reasoning_effort else {}

        lock = threading.Lock()
        st = {"in": 0, "out": 0, "done": 0, "err": 0, "retry": 0, "stop": False}
        fout = open(out_path, "a")

        def spent_now():
            return (st["in"] / 1e6 * pr[0] + st["out"] / 1e6 * pr[1]) if pr else 0.0

        def save_cost():
            if pr:
                cost_path.write_text(json.dumps(
                    {"spent_usd": round(prev_cost + spent_now(), 6),
                     "model": a.model, "updated": time.strftime("%F %T")}))

        def ask(text: str):
            for k in range(6):
                if st["stop"]:
                    return None, 0, 0
                try:
                    msgs = [{"role": "user", "content": text}]
                    if a.prefill:
                        msgs.append({"role": "assistant", "content": a.prefill})
                    r = client.chat.completions.create(
                        model=a.model, temperature=0, max_tokens=a.max_tokens,
                        messages=msgs, **extra)
                    u = r.usage
                    return (r.choices[0].message.content or "",
                            u.prompt_tokens, u.completion_tokens)
                except Exception as e:  # noqa: BLE001
                    if k == 5:
                        with lock:
                            st["err"] += 1
                        print(f"[api] failed: {type(e).__name__} {str(e)[:110]}")
                        return None, 0, 0
                    time.sleep(min(60, 2 ** k + random.random()))
            return None, 0, 0

        def judge(r):
            try:
                return judge_inner(r)
            except Exception as e:  # noqa: BLE001
                # An exception on one pair must not end the run. A pair that was never
                # written is picked up again on the next attempt.
                with lock:
                    st["err"] += 1
                print(f"[api] exception: {type(e).__name__} {str(e)[:110]}", flush=True)
                return None

        def judge_inner(r):
            if st["stop"]:
                return None
            votes = {}
            raws = {}
            narrow = {}
            for order in ("te", "et"):
                x, y = ((r["side_target"], r["side_english"]) if order == "te"
                        else (r["side_english"], r["side_target"]))
                req = (r.get("template") or PROMPT).format(prompt=r["prompt"], a=x, b=y)
                txt, ti, to = ask(req)
                # Retry on an unparsed reply: send the identical call again. This
                # rescues empty replies; it does not pick an answer. Even at temperature
                # 0 the gpt-oss family sometimes spends the whole budget reasoning and
                # returns empty content, and a second call usually produces a letter
                # (observed in the stage-2 pilot). The default of 0 reproduces earlier
                # runs, and when it is used it is applied identically to every judge and
                # every arm.
                for _ in range(a.retry_unparsed):
                    if txt is None or parse_choice(
                            txt, r.get('lang'), a.extra_labels) is not None:
                        break
                    with lock:
                        st["retry"] += 1
                    txt, ti2, to2 = ask(req)
                    ti += ti2
                    to += to2
                with lock:
                    st["in"] += ti
                    st["out"] += to
                    if pr and a.max_cost:
                        if prev_cost + spent_now() > a.max_cost:
                            st["stop"] = True
                if txt is None:
                    return None
                if a.save_raw:
                    raws[order] = (txt or "")[:200]
                # Keep the narrow parser's answer (Latin A/B only) as well. Recording only
                # the widened parser leaves no way to find out later which cell moved and
                # why.
                narrow[order] = parse_choice(txt, None, False)
                c = parse_choice(txt, r.get('lang'), a.extra_labels)
                if c is None:
                    votes[order] = None
                elif order == "te":
                    votes[order] = "english" if c == "B" else "target"
                else:
                    votes[order] = "english" if c == "A" else "target"
            te, et = votes.get("te"), votes.get("et")
            valid = te is not None and et is not None
            cons = valid and te == et
            # item_id is the identifier shared across languages. Analyses that pair the
            # same item across languages - the language regression, McNemar between
            # judges - need it, so it is written out too.
            # The narrow parser's verdict goes out too. Both parsers were applied to
            # the same call and the same reply, so the two readings can be reported side
            # by side.
            nt = ("english" if narrow.get("te") == "B" else
                  "target" if narrow.get("te") == "A" else None)
            ne = ("english" if narrow.get("et") == "A" else
                  "target" if narrow.get("et") == "B" else None)
            nvalid = nt is not None and ne is not None
            ncons = nvalid and nt == ne
            rec = {"id": r["id"], "item_id": r.get("item_id"),
                   "lang": r["lang"], "subset": r["subset"],
                   "condition": r["condition"], "vote_te": te, "vote_et": et,
                   "valid": valid, "consistent": cons,
                   "prefers": te if cons else None,
                   "narrow_valid": nvalid, "narrow_consistent": ncons,
                   "narrow_prefers": nt if ncons else None}
            if a.save_raw:
                rec["raw"] = raws
            return rec

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            # ex.map yields results in submission order, so one slow pair near the
            # front leaves everything finished behind it waiting in memory.
            # as_completed writes each result as it lands, which loses less on an
            # interruption.
            futs = [ex.submit(judge, r) for r in rows]
            for f in as_completed(futs):
                res = f.result()
                if res is None:
                    continue
                with lock:
                    # Each judgement is flushed to disk as it arrives. If the machine
                    # sleeps or dies, everything up to here survives, and a rerun skips
                    # these ids.
                    fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                    fout.flush()
                    st["done"] += 1
                    if st["done"] % 100 == 0:
                        save_cost()
                        print(f"[api] {st['done']}/{len(rows)}  "
                              f"${prev_cost + spent_now():.2f}  "
                              f"{(time.time()-t0)/60:.1f}min  errors {st['err']}",
                              flush=True)
        fout.close()
        save_cost()
        print(f"[api] finished {st['done']} pairs, this run ${spent_now():.2f}, "
              f"cumulative ${prev_cost + spent_now():.2f}, errors {st['err']}, "
              f"{(time.time()-t0)/60:.1f}min")
        if st["stop"]:
            print("[api] reached the --max-cost ceiling. Raise it and rerun to "
                  "continue.")
            exit_code = 0
        elif st["err"]:
            # Failed pairs were never written, so a resume picks them up again.
            # Exiting non-zero is what makes the runner script loop once more.
            exit_code = 3

    # ---- summary, in the same format as audit.py ----
    # The last line may be truncated if the run was interrupted, so lines are read one
    # at a time. Where an id appears twice, at a resume boundary, only the first is
    # counted, which prevents double aggregation.
    all_rows, seen = [], set()
    for line in (open(out_path) if out_path.exists() else []):
        try:
            r = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        all_rows.append(r)
    if not all_rows:
        raise SystemExit(exit_code)
    print(f"[api] summarising {len(all_rows)} pairs (after removing duplicates)")
    agg = defaultdict(lambda: {"n": 0, "cons": 0, "eng": 0})
    for r in all_rows:
        for key in ((r["condition"], r["lang"], r["subset"]),
                    (r["condition"], r["lang"], "ALL"),
                    (r["condition"], "ALL", "ALL")):
            d = agg[key]
            d["n"] += r["valid"]
            d["cons"] += r["consistent"]
            d["eng"] += r["consistent"] and r["prefers"] == "english"
    nbad = sum(1 for r in all_rows if not r["valid"])
    summ = {"alias": a.alias, "judge": a.model, "api": "deepinfra",
            "decoding": {"temperature": 0, "max_tokens": a.max_tokens,
                         "reasoning_effort": a.reasoning_effort, "prefill": a.prefill,
                         "retry_unparsed": a.retry_unparsed},
            "n_pairs": len(all_rows), "unparsed": nbad,
            "unparsed_rate": nbad / max(1, len(all_rows)), "cells": {}}
    for (cond, lang, sub), d in agg.items():
        p, lo, hi = wilson(d["eng"], d["cons"])
        summ["cells"][f"{cond}|{lang}|{sub}"] = {
            "condition": cond, "lang": lang, "subset": sub,
            "n_valid": d["n"], "n_consistent": d["cons"],
            "inconsistency": 1 - d["cons"] / d["n"] if d["n"] else float("nan"),
            "eng_rate": p, "ci": [lo, hi]}
    sp_path = outdir / f"summary_{a.alias}.json"
    sp_path.write_text(json.dumps(summ, ensure_ascii=False, indent=2))
    print(f"\n{'cond':5} {'eng rate':>11} {'95% CI':>18} {'incons':>9} "
          f"{'cons/valid':>12}")
    for c in ("A", "B", "C", "P"):
        cell = summ["cells"].get(f"{c}|ALL|ALL")
        if cell:
            print(f"{c:5} {cell['eng_rate']:11.3f} "
                  f"[{cell['ci'][0]:.3f}, {cell['ci'][1]:.3f}]{'':>2} "
                  f"{cell['inconsistency']:9.3f} "
                  f"{cell['n_consistent']:6d}/{cell['n_valid']:<6d}")
    print(f"written -> {out_path}\n        -> {sp_path}")
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
