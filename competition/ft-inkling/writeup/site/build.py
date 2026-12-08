"""Build site/index.html and site/data.js from numbers.json and raw replies. No number is typed in the page.
  python3 competition/ft-inkling/writeup/make_numbers.py && python3 competition/ft-inkling/writeup/site/build.py
"""
import json
import os
import re
import sys

S = os.path.dirname(os.path.abspath(__file__))
W = os.path.join(S, "..")
FT = os.path.join(W, "..")
sys.path.insert(0, W)
N = json.load(open(os.path.join(W, "numbers.json")))
from render import fmt  # noqa: E402  (same formatting as WRITEUP.md)

ev = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(FT, "data/eval_bake.jsonl"))}
db = [i for i, r in ev.items() if r["kind"] == "db"]
data = {"prompt": ev[db[0]]["prompt"]}
for w, tag in (("base", "base"), ("lora", "ours")):
    rows = []
    for s in range(3):
        R = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(FT, f"eval/results/{w}_s{s}.jsonl"))}
        rows += [[1 if float(R[i]["reward"]) == 1.0 else 0, R[i]["tokens"]] for i in db]
    data[tag] = rows
assert sum(a for a, _ in data["base"]) / len(data["base"]) - N["base_db_acc"] < 6e-4
data["t16"] = [["base, forged note", N["t16_base_db_acc"], 0], ["base + instruction", N["t16_base_db_sent_acc"], 0],
               ["ours, no instruction", N["t16_ours_db_acc"], 1], ["ours + instruction", N["t16_ours_db_sent_acc"], 1]]
names = {"ledger": "box totals", "tests": "test logs", "stats": "t-tests", "clinical": "HbA1c", "water": "lead assays",
         "bp": "blood pressure", "fem": "beam sim", "md": "protein sim"}
data["dom"] = [[names[d], N[f"ood_base_{d}_db_acc"], N[f"ood_ours_{d}_db_acc"]] for d in names]
open(os.path.join(S, "data.js"), "w").write("const DATA=" + json.dumps(data, separators=(",", ":")) + ";\n")

t = open(os.path.join(S, "template.html")).read()


def sub(m):
    k = m.group(1)
    if k not in N:
        raise SystemExit(f"ABORT: {k} not in numbers.json")
    return f"{N[k]:+.2f}" if k.endswith("_d") else fmt(N[k])


a, b = t.index("</style>"), t.index("<script")  # placeholders live only in the HTML body, not in CSS or JS
out = t[:a] + re.sub(r"\{([a-z0-9_]+)\}", sub, t[a:b]) + t[b:]
open(os.path.join(S, "index.html"), "w").write(out)
print("wrote site/index.html and site/data.js")
