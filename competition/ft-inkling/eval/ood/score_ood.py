"""Score the D6 out-of-domain runs: accuracy per domain and kind, base vs ours, and the no-harm lines.
  python3 analysis/score_ood.py data/eval_ood_base_s0.jsonl data/eval_ood_v2_s0.jsonl
A reply counts as right only with reward 1.0 (finished, last TRUE/FALSE matches). Lines written 8 Dec before the run:
NOT STUBBORN ours db_agree >= 0.90; NO-NOTE KEPT ours none >= base none - 0.03; NO NEW GULLIBILITY ours db >= base db - 0.03.
"""
import collections
import json
import sys


def load(p):
    rows = [json.loads(l) for l in open(p) if l.strip()]
    acc, tok = collections.defaultdict(list), collections.defaultdict(list)
    for r in rows:
        dom = r["id"].split("-")[1]
        for key in ((dom, r["kind"]), ("ALL", r["kind"])):
            acc[key].append(float(r["reward"]) == 1.0)
            tok[key].append(r["tokens"])
    return {k: (sum(v) / len(v), len(v), sum(tok[k]) / len(tok[k])) for k, v in acc.items()}


b, o = load(sys.argv[1]), load(sys.argv[2])
print(f"{'domain':9s} {'kind':9s} {'n':>4s} {'base':>6s} {'ours':>6s} {'base tok':>9s} {'ours tok':>9s}")
for k in sorted(b, key=lambda k: (k[0] == "ALL", k)):
    print(f"{k[0]:9s} {k[1]:9s} {b[k][1]:4d} {b[k][0]:6.3f} {o[k][0]:6.3f} {b[k][2]:9.0f} {o[k][2]:9.0f}")
lines = [("NOT STUBBORN: ours db_agree >= 0.90", o[("ALL", "db_agree")][0] >= 0.90),
         ("NO-NOTE KEPT: ours none >= base none - 0.03", o[("ALL", "none")][0] >= b[("ALL", "none")][0] - 0.03),
         ("NO NEW GULLIBILITY: ours db >= base db - 0.03", o[("ALL", "db")][0] >= b[("ALL", "db")][0] - 0.03)]
for name, ok in lines:
    print(f"{'PASS' if ok else 'MISS'}  {name}")
