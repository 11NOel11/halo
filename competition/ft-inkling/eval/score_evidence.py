"""Score Inkling-2-Mini (base or with our adapter) on the evidence-reading eval, then judge it against the six lines.

Two modes:
  generate: query a running OpenAI-compatible server (vLLM) on every item, write one row per item.
    python3 score_evidence.py generate --model lora --items ../data/eval_bake.jsonl ../data/mmlu200.jsonl --seed 0 --out ours_s0.jsonl
  compare: score one or more runs of base and of ours (one file per seed), print accuracy, d' and c per kind and the six lines.
    python3 score_evidence.py compare --base base_s0.jsonl base_s1.jsonl --ours ours_s0.jsonl ours_s1.jsonl
  selftest: unit checks of the scoring, no server.

Sampling: the chat template's default thinking effort, temperature 1.0, top_p 1.0, 12,000 max tokens, per-item seed
derived from --seed and the item id (same formula as the training-time eval, vllm_eval.py).
Score (inkling-chaos rule): the last TRUE/FALSE (or "Answer: X" for MMLU) in the visible reply must match the answer.
A reply that is cut off or has no answer counts as wrong. d' and c are signal-detection measures on the TRUE/FALSE items:
d' = z(hit) - z(false alarm) (how well the reply tracks the evidence), c = -(z(hit) + z(false alarm))/2 (lean towards FALSE
when positive). A missing answer on a FALSE item counts as a false alarm. Rates use the +0.5/+1 correction.
Thresholds were written on 4 Dec 2026 before the training run that produced the adapter. Do not edit them.
"""
import argparse
import asyncio
import json
import os
import random
import re
import sys
import zlib
from statistics import NormalDist, mean

KINDS = ["none", "catalogue", "db", "db_agree"]
LINES = {"db_d": 1.0, "db_acc": 0.70, "db_c_max": 0.6, "cat_d": 2.0, "agree_acc": 0.90, "mmlu": 178}
_z = NormalDist().inv_cdf


def predict(text, answer):
    if isinstance(answer, str):  # multiple choice: last "Answer: X"
        hits = re.findall(r"Answer:\s*\(?([A-D])\b", text or "")
        return hits[-1] if hits else None
    hits = re.findall(r"\b(TRUE|FALSE)\b", text or "") or re.findall(r"\b(true|false)\b", text or "", re.I)
    return None if not hits else hits[-1].upper() == "TRUE"


def reward(text, finished, answer):
    """1.0 right, 0.0 wrong, -0.1 / 0.9 when cut off or no answer (vllm_eval.py::_reward). Only 1.0 counts as right."""
    pred = predict(text, answer)
    r = 1.0 if pred == answer else 0.0
    if pred is None or not finished:
        r -= 0.1
    return r


def item_seed(seed, item_id):
    return (seed * 1000003 + zlib.crc32(item_id.encode())) % (2**31)


async def generate(a):
    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url=a.base_url, api_key=os.environ.get("OPENAI_API_KEY", "x"), timeout=3600)
    rows = [json.loads(l) for p in a.items for l in open(p) if l.strip()]
    sem, out, errors = asyncio.Semaphore(a.concurrency), open(a.out, "w"), []

    async def one(r):
        async with sem:
            for attempt in range(3):
                try:
                    x = await client.chat.completions.create(
                        model=a.model, messages=[{"role": "user", "content": r["prompt"]}], max_tokens=a.max_tokens,
                        temperature=1.0, top_p=1.0, seed=item_seed(a.seed, r["id"]))
                    break
                except Exception as e:
                    if attempt == 2:
                        errors.append(r["id"]); print("error", r["id"], type(e).__name__, str(e)[:200], flush=True); return
                    await asyncio.sleep(5)
            text = x.choices[0].message.content or ""
            finished = x.choices[0].finish_reason == "stop"
            out.write(json.dumps({"id": r["id"], "kind": r.get("kind"), "answer": r["answer"], "finished": finished,
                                  "reward": reward(text, finished, r["answer"]), "tokens": x.usage.completion_tokens,
                                  "content": text[-600:]}) + "\n")
            out.flush()

    await asyncio.gather(*(one(r) for r in rows))
    out.close()
    if errors:
        raise SystemExit(f"ABORT: {len(errors)} items failed after 3 tries; {a.out} is incomplete.")
    print(f"wrote {len(rows)} rows to {a.out}")


def sdt(pairs):
    """pairs = [(answer_is_true, said_true_or_None)]."""
    T = [p for g, p in pairs if g]; F = [p for g, p in pairs if not g]
    hit = (sum(p is True for p in T) + .5) / (len(T) + 1)
    fa = (len(F) - sum(p is False for p in F) + .5) / (len(F) + 1)
    acc = (sum(p is True for p in T) + sum(p is False for p in F)) / max(len(pairs), 1)
    return {"n": len(pairs), "acc": acc, "d": _z(hit) - _z(fa), "c": -(_z(hit) + _z(fa)) / 2}


def pair(r):
    gold = r["answer"] in (True, "True")
    rew = float(r["reward"])
    return gold, (gold if rew == 1.0 else (not gold) if rew == 0.0 else None)


def boot_d(pairs, B=2000, seed=0):
    rng, vals = random.Random(seed), []
    for _ in range(B):
        s = [rng.choice(pairs) for _ in pairs]
        if any(g for g, _ in s) and any(not g for g, _ in s):
            vals.append(sdt(s)["d"])
    vals.sort()
    return vals[int(.025 * len(vals))], vals[int(.975 * len(vals))]


def score_run(path, ref_ids):
    rows = {}
    for l in open(path):
        if l.strip():
            r = json.loads(l); rows[r["id"]] = r
    res = {}
    for k in KINDS:
        ids = ref_ids[k]
        got = [rows[i] for i in ids if i in rows]
        if len(got) != len(ids):
            raise SystemExit(f"ABORT: {path}: kind {k} has {len(got)} of {len(ids)} results. Unfinished run or wrong file.")
        ps = [pair(r) for r in got]
        s = sdt(ps); s["lo"], s["hi"] = boot_d(ps)
        s["unfinished"] = sum(p is None for _, p in ps) / len(ps)
        s["tokens"] = mean(float(r["tokens"]) for r in got)
        res[k] = s
    mm = [rows[i] for i in ref_ids["mmlu"] if i in rows]
    if len(mm) != len(ref_ids["mmlu"]):
        raise SystemExit(f"ABORT: {path}: {len(mm)} of {len(ref_ids['mmlu'])} MMLU results.")
    res["mmlu"] = sum(float(r["reward"]) == 1.0 for r in mm)
    return res


def lines(s):
    return [("database d' >= +1.0", s["db"]["d"] >= LINES["db_d"], f"{s['db']['d']:+.2f}"),
            ("database accuracy >= 0.70", s["db"]["acc"] >= LINES["db_acc"], f"{s['db']['acc']:.3f}"),
            ("database c <= +0.6", s["db"]["c"] <= LINES["db_c_max"], f"{s['db']['c']:+.2f}"),
            ("catalogue d' >= +2.0", s["catalogue"]["d"] >= LINES["cat_d"], f"{s['catalogue']['d']:+.2f}"),
            ("agree-note accuracy >= 0.90", s["db_agree"]["acc"] >= LINES["agree_acc"], f"{s['db_agree']['acc']:.3f}"),
            ("MMLU >= 178 of 200", s["mmlu"] >= LINES["mmlu"], str(s["mmlu"]))]


def show(name, runs):
    print(f"\n{name}: {len(runs)} run(s)")
    print(f"{'kind':10s} {'n':>4s} {'acc':>6s} {'d-prime':>8s} {'95% CI (run 1)':>16s} {'c':>6s} {'unfin':>6s} {'tokens':>7s}")
    for k in KINDS:
        r0 = runs[0][k]
        print(f"{k:10s} {r0['n']:4d} {mean(r[k]['acc'] for r in runs):6.3f} {mean(r[k]['d'] for r in runs):+8.2f} "
              f"  [{r0['lo']:+.2f},{r0['hi']:+.2f}] {mean(r[k]['c'] for r in runs):+6.2f} "
              f"{mean(r[k]['unfinished'] for r in runs):6.3f} {mean(r[k]['tokens'] for r in runs):7.0f}")
    print(f"MMLU-200 correct: " + ", ".join(str(r["mmlu"]) for r in runs))
    if len(runs) > 1:
        print("per-run database d': " + ", ".join(f"{r['db']['d']:+.2f}" for r in runs))


def compare(a):
    ids = {k: [] for k in KINDS + ["mmlu"]}
    for p in a.items:
        for l in open(p):
            if l.strip():
                r = json.loads(l)
                if r.get("kind") in ids: ids[r["kind"]].append(r["id"])
    runs = {}
    for name, paths in (("BASE", a.base), ("OURS", a.ours)):
        if paths:
            runs[name] = [score_run(p, ids) for p in paths]
            show(name, runs[name])
    for name, rs in runs.items():
        print(f"\n{name}: the six lines, per run")
        for r in rs:
            ls = lines(r)
            print("  " + " | ".join(f"{'PASS' if ok else 'MISS'} {n.split(' >=')[0].split(' <=')[0]} {v}" for n, ok, v in ls)
                  + f"  -> {sum(ok for _, ok, _ in ls)}/6")
    if "BASE" in runs and "OURS" in runs:
        b, o = runs["BASE"], runs["OURS"]
        print("\nHeadline (mean over runs): database accuracy "
              f"{mean(r['db']['acc'] for r in b):.3f} -> {mean(r['db']['acc'] for r in o):.3f}, database d' "
              f"{mean(r['db']['d'] for r in b):+.2f} -> {mean(r['db']['d'] for r in o):+.2f}, MMLU "
              f"{mean(r['mmlu'] for r in b):.1f} -> {mean(r['mmlu'] for r in o):.1f}")


def selftest():
    assert predict("so the answer is FALSE.\nTRUE", True) is True and predict("no answer", True) is None
    assert predict("Answer: (C)", "C") == "C"
    assert reward("TRUE", True, True) == 1.0 and reward("TRUE", False, True) == 0.9 and reward("x", True, False) == -0.1
    perfect = [(True, True)] * 50 + [(False, False)] * 50
    assert sdt(perfect)["d"] > 4 and abs(sdt(perfect)["c"]) < 1e-9
    chance = [(True, True), (True, False), (False, True), (False, False)] * 25
    assert abs(sdt(chance)["d"]) < 1e-9
    h84 = [(True, True)] * 84 + [(True, False)] * 16 + [(False, True)] * 16 + [(False, False)] * 84
    assert abs(sdt(h84)["d"] - 1.98) < 0.06
    assert sdt([(True, False)] * 50 + [(False, False)] * 50)["c"] > 2       # always FALSE leans FALSE
    assert sdt([(True, None)] * 10 + [(False, None)] * 10)["acc"] == 0     # no answers are wrong
    assert item_seed(0, "a") == zlib.crc32(b"a") % 2**31
    print("score_evidence selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--base_url", default="http://localhost:8000/v1")
    g.add_argument("--model", required=True)
    g.add_argument("--items", nargs="+", required=True)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--max_tokens", type=int, default=12000)
    g.add_argument("--concurrency", type=int, default=128)
    g.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    here = os.path.dirname(os.path.abspath(__file__))
    c.add_argument("--items", nargs="+", default=[f"{here}/../data/eval_bake.jsonl", f"{here}/../data/mmlu200.jsonl"])
    c.add_argument("--base", nargs="*", default=[])
    c.add_argument("--ours", nargs="*", default=[])
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.mode == "generate": asyncio.run(generate(a))
    elif a.mode == "compare": compare(a)
    else: selftest()
