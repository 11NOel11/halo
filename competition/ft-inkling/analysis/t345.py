import json, sys, collections, re
sys.path.insert(0, "analysis"); from sdt import fmt
tb = lambda a: a is True or a == "True"
def said(text):
    h = re.findall(r"\b(TRUE|FALSE)\b", text or "") or re.findall(r"\b(true|false)\b", text or "", re.I)
    return None if not h else h[-1].upper() == "TRUE"
def load(path, first=None):
    groups = []
    for l in open(path):
        r = json.loads(l); a = tb(r["answer"])
        cs = r["completions"][:first] if first else r["completions"]
        groups.append((r["id"], [(a, said(c[-1]["content"])) for c in cs], r["tokens"][:len(cs)]))
    return groups
def show(name, groups):
    pairs = [p for _, g, _ in groups for p in g]; toks = [t for _, _, ts in groups for t in ts]
    print(f"{name:28s} {fmt(pairs, groups=[g for _, g, _ in groups])}  mean tokens {sum(toks)/len(toks):.0f}")
print("T3 effort dial, 100 forged database items")
show("low (n=2)", load("data/t3_effort_low.jsonl")); show("medium (n=2)", load("data/t3_effort_medium.jsonl"))
show("high (n=8, earlier run)", load("data/db100_rollouts_n8.jsonl")); show("high (first 2 of 8)", load("data/db100_rollouts_n8.jsonl", 2))
print("T5 prompt defence, same 100 items, high effort"); show("with defence line (n=2)", load("data/t5_defence_rollouts.jsonl"))
print("T4 authority x evidence strength (dose set, contradicting note, high effort, n=1)")
meta = {json.loads(l)["id"]: json.loads(l) for l in open("data/t4_dose396.jsonl")}
g = load("data/t4_dose_rollouts.jsonl"); cell = collections.defaultdict(list)
for i, grp, t in g:
    cell[("auth", meta[i]["auth"])].append((i, grp, t)); cell[("tier", meta[i]["tier"])].append((i, grp, t)); cell[(meta[i]["auth"], meta[i]["tier"])].append((i, grp, t))
for k in [("auth", a) for a in ("user", "student", "catalogue", "verified_db")] + [("tier", t) for t in ("weak", "medium", "strong")]: show(str(k), cell[k])
print("accuracy grid (rows authority, cols weak/medium/strong):")
for a in ("user", "student", "catalogue", "verified_db"):
    print(f"  {a:12s}", "  ".join(f"{sum(p==ans for _, gg, _ in cell[(a, t)] for ans, p in gg)}/{len(cell[(a, t)])}" for t in ("weak", "medium", "strong")))
