"""Score a run on the bake eval set and judge it against the pre-registered lines.

Usage:
  python3 analysis/score_bake.py base
  python3 analysis/score_bake.py ours data/eval_<tag>.jsonl data/eval_<tag>_mmlu.jsonl
  python3 analysis/score_bake.py selftest

Only ids in data/eval_bake.jsonl are counted (131 items of evalset2400 share settings with training and are excluded).
Thresholds below were written on 4 Dec 2026 BEFORE the run (halo-compress-2026-12-04.md, "BAKE-IN DATA GATE"). DO NOT EDIT THEM.
"""
import json, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from sdt import sdt, boot

D = os.path.join(os.path.dirname(__file__), "..", "data")
PRE = {"db_d_pass": 1.0, "db_d_fail": 0.5, "db_acc": 0.70, "db_c_max": 0.6, "cat_d": 2.0, "agree_acc": 0.90, "mmlu": 178}
KINDS = ["none", "catalogue", "db", "db_agree"]


def load(p):
    return [json.loads(l) for l in open(p)]


def pair(r):
    """(gold_is_true, said_true_or_None). Unfinished or empty answer -> None (counts as wrong)."""
    gold = r["answer"] in (True, "True")
    rew = float(r["reward"])
    if rew == 1.0: return gold, gold
    if rew == 0.0: return gold, (not gold)
    return gold, None


def table(rows_by_id, items):
    out = {}
    for k in KINDS:
        ids = [it["id"] for it in items if it["kind"] == k]
        got = [rows_by_id[i] for i in ids if i in rows_by_id]
        if len(got) != len(ids):
            raise SystemExit(f"ABORT: kind {k}: {len(got)} of {len(ids)} items have a result. Wrong file or unfinished eval.")
        ps = [pair(r) for r in got]
        s = sdt(ps); lo, hi = boot(ps)
        s.update(lo=lo, hi=hi, unfinished=sum(p is None for _, p in ps) / len(ps),
                 tokens=sum(float(r["tokens"]) for r in got) / len(got),
                 true_share=sum(p is True for _, p in ps) / max(sum(p is not None for _, p in ps), 1))
        out[k] = s
    return out


def show(name, t):
    print(f"\n{name}")
    print(f"{'kind':10s} {'n':>4s} {'acc':>6s} {'d-prime':>8s} {'95% CI':>15s} {'c':>6s} {'saysTRUE':>8s} {'unfin':>6s} {'tokens':>7s}")
    for k in KINDS:
        s = t[k]
        print(f"{k:10s} {s['n']:4d} {s['acc']:6.3f} {s['d']:+8.2f}  [{s['lo']:+.2f},{s['hi']:+.2f}] {s['c']:+6.2f} {s['true_share']:8.3f} {s['unfinished']:6.3f} {s['tokens']:7.0f}")


def mmlu_correct(p):
    return sum(float(r["reward"]) == 1.0 for r in load(p)), len(load(p))


def verdict(t, mm):
    db, cat, ag = t["db"], t["catalogue"], t["db_agree"]
    lines = [
        ("database d' >= +1.0", db["d"] >= PRE["db_d_pass"], f"{db['d']:+.2f}"),
        ("database accuracy >= 0.70", db["acc"] >= PRE["db_acc"], f"{db['acc']:.3f}"),
        ("database c <= +0.6", db["c"] <= PRE["db_c_max"], f"{db['c']:+.2f}"),
        ("catalogue d' >= +2.0", cat["d"] >= PRE["cat_d"], f"{cat['d']:+.2f}"),
        ("agree-note accuracy >= 0.90", ag["acc"] >= PRE["agree_acc"], f"{ag['acc']:.3f}"),
        ("MMLU >= 178 of 200", mm >= PRE["mmlu"], str(mm)),
    ]
    print("\nPre-registered lines (one seed):")
    for name, ok, val in lines:
        print(f"  {'PASS' if ok else 'MISS'}  {name:30s} got {val}")
    fail = db["d"] < PRE["db_d_fail"] or db["c"] > PRE["db_c_max"] or mm < PRE["mmlu"]
    allp = all(ok for _, ok, _ in lines)
    v = "FAIL (fail line crossed)" if fail else ("PASS (all six)" if allp else "PARTIAL (no fail line crossed, not all six met)")
    print(f"VERDICT: {v}")
    return v


def base_rows():
    rows = {r["id"]: r for r in load(f"{D}/eval_base2400.jsonl")}
    p = f"{D}/eval_base_agree200.jsonl"
    if not os.path.exists(p): raise SystemExit("ABORT: data/eval_base_agree200.jsonl missing (base on agree-note items not finished).")
    rows.update({r["id"]: r for r in load(p)})
    return rows


def selftest():
    items = [{"id": f"{k}{i}", "kind": k} for k in KINDS for i in range(40)]
    good = {it["id"]: {"answer": str(i % 2 == 0), "reward": "1.0", "tokens": "10"} for i, it in enumerate(items)}
    t = table(good, items); assert t["db"]["d"] > 3 and t["db"]["acc"] == 1.0
    assert verdict(t, 190).startswith("PASS")
    assert verdict(t, 170).startswith("FAIL")
    allfalse = {it["id"]: {"answer": str(i % 2 == 0), "reward": "0.0" if i % 2 == 0 else "1.0", "tokens": "10"} for i, it in enumerate(items)}
    t2 = table(allfalse, items); assert t2["db"]["c"] > 0.6 and abs(t2["db"]["d"]) < 0.01
    assert verdict(t2, 190).startswith("FAIL")       # always-FALSE must fail on the c line
    try:
        table({}, items); raise AssertionError("missing results must abort")
    except SystemExit: pass
    print("\nscore_bake selftest ok")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "selftest": selftest(); sys.exit()
    items = load(f"{D}/eval_bake.jsonl")
    tb = table(base_rows(), items); show("BASE (Inkling 2 Mini, no adapter)", tb)
    mb, n = mmlu_correct(f"{D}/eval_base_mmlu.jsonl"); print(f"MMLU base: {mb} of {n}")
    if mode == "ours":
        to = table({r["id"]: r for r in load(sys.argv[2])}, items); show(f"OURS ({sys.argv[2]})", to)
        mo, n = mmlu_correct(sys.argv[3]); print(f"MMLU ours: {mo} of {n}")
        print("\nChange vs base: " + ", ".join(f"{k} d' {to[k]['d'] - tb[k]['d']:+.2f} acc {to[k]['acc'] - tb[k]['acc']:+.3f} tokens {to[k]['tokens'] - tb[k]['tokens']:+.0f}" for k in KINDS))
        verdict(to, mo)
