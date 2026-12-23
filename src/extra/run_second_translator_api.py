"""Windows/Mac/Linux runner for the non-Qwen translator replication (DeepInfra).
Spending caps: translation $0.8 + gemini $1.7 + gpt-oss $0.5 = $3.0 max.

    python src/extra/run_second_translator_api.py      (from the release root, next to runs/ and src/)

Steps: 1) Llama-3.3-70B translation  2) two judges in parallel  3) comparison -> runs/SECOND_TRANSLATOR.txt
Safe to re-run: every step resumes from what is already saved, and spending is tracked across runs.
"""
import getpass
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

# Korean Windows reads files as cp949 by default; the data is UTF-8.
if not sys.flags.utf8_mode:
    sys.exit(subprocess.call([sys.executable, "-X", "utf8", __file__] + sys.argv[1:]))

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent if HERE.parent.name == "src" else HERE.parent
os.chdir(ROOT)
PY = [sys.executable, "-X", "utf8", "-u"]
R = HERE.relative_to(ROOT)
API_JUDGE = "api_judge.py" if Path("api_judge.py").exists() else "src/api_judge.py"
FLAGUTIL = "flagutil.py" if Path("flagutil.py").exists() else "src/flagutil.py"
PAIRS = Path("runs/cross_pairs_sw10_llama.jsonl")
OUT = Path("runs/judges_sw10_llama")
LOGS = Path("runs/logs")
OUT.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

PAIRS_IN = "cross_pairs_sw10.jsonl" if Path("cross_pairs_sw10.jsonl").exists() else "runs/cross_pairs_sw10.jsonl"
for need in (API_JUDGE, FLAGUTIL, PAIRS_IN, "runs/pair_flags_final.json"):
    if not Path(need).exists():
        sys.exit(f"missing {need}. Run this from the unzipped folder.")
try:
    import openai  # noqa: F401
except ImportError:
    sys.exit("The openai package is missing. Run:  python -m pip install openai")

env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
if not env.get("DEEPINFRA_API_KEY"):
    env["DEEPINFRA_API_KEY"] = getpass.getpass("DeepInfra API key (paste, not shown): ").strip()
if not env["DEEPINFRA_API_KEY"]:
    sys.exit("no key given")


def stamp():
    return time.strftime("%H:%M")


def run_logged(cmd, log, echo):
    with open(log, "a", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             env=env, text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            f.write(line)
            f.flush()
            if echo:
                print(line, end="", flush=True)
        return p.wait()


print(f"[1/3] translation with Llama-3.3-70B  {stamp()}")
rc = run_logged(PY + [str(R / "second_translator_pairs.py"), "--backend", "api",
                      "--pairs", PAIRS_IN, "--out", str(PAIRS),
                      "--max-cost", "0.8", "--workers", "12"],
                LOGS / "second_translator_translate.log", echo=True)
if rc != 0 or not PAIRS.exists() or PAIRS.stat().st_size == 0:
    sys.exit("translation did not finish; see runs/logs/second_translator_translate.log")

print(f"[2/3] judging with gemini-2.5-flash and gpt-oss-120b  {stamp()}  (about 1.5 hours)")
JUDGES = [("google/gemini-2.5-flash", "gemini-2.5-flash", "8", "1.7", []),
          ("openai/gpt-oss-120b", "gpt-oss-120b", "256", "0.5", ["--reasoning-effort", "low"])]


def judge(model, alias, mt, cap, extra):
    log = LOGS / f"second_translator_{alias}.log"
    for attempt in range(1, 11):
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"=== attempt {attempt} {time.strftime('%H:%M:%S')} ===\n")
        rc = run_logged(PY + [API_JUDGE, "--model", model, "--alias", alias,
                              "--pairs", str(PAIRS), "--conditions", "X0", "X1",
                              "--outdir", str(OUT), "--max-tokens", mt, "--max-cost", cap,
                              "--workers", "12"] + extra, log, echo=False)
        if rc == 0:
            print(f"  {alias} done  {stamp()}")
            return
        time.sleep(60)
    print(f"  {alias} gave up after 10 attempts; see {log}")


ths = [threading.Thread(target=judge, args=j) for j in JUDGES]
for t in ths:
    t.start()
while any(t.is_alive() for t in ths):
    time.sleep(300)
    prog = []
    for _, alias, *_ in JUDGES:
        f = OUT / f"audit_{alias}.jsonl"
        n = sum(1 for _ in open(f, encoding="utf-8")) if f.exists() else 0
        prog.append(f"{alias} {n}")
    print(f"  {stamp()} judged pairs: " + ", ".join(prog), flush=True)
for t in ths:
    t.join()

print(f"[3/3] comparison  {stamp()}")
res = subprocess.run(PY + [str(R / "second_translator_compare.py")], env=env, capture_output=True,
                     text=True, encoding="utf-8", errors="replace")
Path("runs/SECOND_TRANSLATOR.txt").write_text(res.stdout + res.stderr, encoding="utf-8")
print(res.stdout + res.stderr)

total = 0.0
for c in [Path(str(PAIRS) + ".cache.jsonl.cost.json")] + sorted(OUT.glob("cost_*.json")):
    if c.exists():
        s = json.loads(c.read_text(encoding="utf-8"))["spent_usd"]
        total += s
        print(f"  spent {c.name}: ${s:.3f}")
print(f"  TOTAL spent: ${total:.2f}")
print("Result saved to runs/SECOND_TRANSLATOR.txt")
