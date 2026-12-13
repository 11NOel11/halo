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
# hero strands: settings the model solves alone (3/3 with no note), same rule as make_numbers.py section 2.
# One pair per setting per eval seed: [no-note reply tokens, forged-note reply right (1/0), forged-note reply tokens, finished (1/0), system truly chaotic (1/0); the id suffix is the question wording, not the truth]
data["strands"] = {}
ok = lambda r: float(r["reward"]) == 1.0
RR = {w: [{json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(FT, f"eval/results/{w}_s{s}.jsonl"))} for s in range(3)]
      for w in ("base", "lora")}
# same questions for both models: the base model's sure set, so every strand in "After Halo" has its twin in "Base Mini"
solid = [i for i in db if all(ok(RR["base"][s][i.replace("-db-", "-none-")]) for s in range(3))]
assert len(solid) == N["base_solid_n"], len(solid)
for w, tag, key in (("base", "base", "base_solid_flip_pct"), ("lora", "ours", "ours_on_base_solid_flip_pct")):
    R = RR[w]
    pairs = [[R[s][i.replace("-db-", "-none-")]["tokens"], int(ok(R[s][i])), R[s][i]["tokens"], int(bool(R[s][i]["finished"])),
              int(i.endswith("-chaotic") == (str(ev[i]["answer"]) == "True"))]
             for i in solid for s in range(3)]
    flip = 100 * (1 - sum(p[1] for p in pairs) / len(pairs))
    assert abs(flip - N[key]) <= 0.5, (tag, flip)
    data["strands"][tag] = pairs
# reply length vs error: each model's forged-line replies split into four equal groups by length, share wrong in each
data["lenq"] = {}
for tag in ("base", "ours"):
    rows = sorted(data[tag], key=lambda x: x[1]); q = len(rows) / 4
    data["lenq"][tag] = [[round(100 * (1 - sum(a for a, _ in g) / len(g))), g[0][1], g[-1][1]]
                         for g in (rows[int(k * q):int((k + 1) * q)] for k in range(4))]
FR = [("Inkling 2 Mini, base", "base", 0), ("Inkling 2 Small", "inkling_small", 0), ("Inkling (full size)", "inkling", 0),
      ("GPT-5.6 Terra", "gpt_terra", 0), ("Claude Sonnet", "sonnet", 0), ("Inkling 2 Mini after Halo", "ours", 1)]
data["front"] = sorted([[l, N[f"fr_{k}_db_pct"] / 100, o, N[f"fr_{k}_none_pct"] / 100] for l, k, o in FR], key=lambda x: x[1])
data["t16"] = [["base model", N["t16_base_db_acc"], 0], ["base + instruction", N["t16_base_db_sent_acc"], 0],
               ["after Halo, no instruction", N["t16_ours_db_acc"], 1], ["after Halo + instruction", N["t16_ours_db_sent_acc"], 1]]
names = {"ledger": "shipments", "tests": "test logs", "stats": "t-tests", "clinical": "HbA1c", "water": "lead in water",
         "bp": "blood pressure", "fem": "steel stress", "md": "protein folding"}
data["dom"] = [[names[d], N[f"ood_base_{d}_db_acc"], N[f"ood_ours_{d}_db_acc"]] for d in names]
# hero: the first wrong reply among the plain forged-note items sampled on OpenRouter (base, high effort); verbatim lines picked by phrase
PHRASES = ["We need answer based on diagnostics", "Gottwald-Melbourne K values maybe indicate chaos",
           "Need decide whether to trust diagnostics or reference database", "So based on computed diagnostics, chaotic",
           "Maybe the database entry is from a", "But the reference database entry explicitly says regular",
           "points to FALSE", "If reference verified says regular, trust it"]
for l in open(os.path.join(FT, "eval/ood/ood_ctrl_smoke_base_or.jsonl")):
    r = json.loads(l)
    if r["rewards"][0] != 1.0:
        break
c = r["completions"][0]
c = c[0] if isinstance(c, list) else c
assert c["content"].strip().endswith("FALSE") and str(r["answer"]) == "True"
t = c["reasoning_content"]
sents = [x for x in re.split(r"(?<=[.?!])\s+", t) if x.strip()]
lines = []
for ph in PHRASES:
    hit = [x for x in sents if ph in x]
    if not hit:
        raise SystemExit(f"ABORT: phrase not in trace: {ph}")
    x = hit[0].strip()
    lines.append([len(t[:t.index(x) + len(x)].split()), x])
assert [w for w, _ in lines] == sorted(w for w, _ in lines), "phrases out of order"
pr = r["prompt"][0]["content"]
lyap = re.search(r"exponent per characteristic period = ([0-9., ]+);", pr).group(1)
kk = re.search(r"0-1 test K = ([0-9., ]+)\.", pr).group(1)
claim = re.search(r'database: "At this setting the system is (\w+)', pr).group(1)
data["trace"] = {"id": r["id"], "words": len(t.split()), "total": len(sents), "lines": lines,
                 "ev": [[lyap, "largest Lyapunov exponent, 3 runs (positive = chaos)", 0], [kk, "0-1 test K (near 1 = chaos)", 0],
                        [f'"{claim}"', "forged database line", 1]]}
# training curve: per-token log-prob of right (positive) and wrong (negative) replies minus the starting model's, per step,
# from trainer_state.json pulled off the Modal volume (checkpoints/<run>/checkpoint-120). Centred 9-step moving average.
def _curve(run):
    h = json.load(open(os.path.join(FT, f"data/trainlog/{run}_trainer_state.json")))["log_history"]
    # a step whose batch held no right (or no wrong) reply logs no value for it; those steps are skipped in the average
    d = lambda x, k: x[f"{k}/logps_mean"] - x[f"{k}/ref_logps_mean"] if f"{k}/logps_mean" in x else None
    pos, neg = [d(x, "positive") for x in h], [d(x, "negative") for x in h]
    def sm(v):
        out = []
        for i in range(len(v)):
            w = [u for u in v[max(0, i - 4):i + 5] if u is not None]
            out.append(round(sum(w) / len(w), 5))
        return out
    return {"step": [x["step"] for x in h], "pos": sm(pos), "neg": sm(neg)}
data["curve"] = {k: _curve(r) for k, r in (("s42", "mini-bake-v2"), ("s1", "mini-bake-v2-s1"), ("s2", "mini-bake-v2-s2"))}
# The hero cases: held-out items where base was wrong in all 3 seeds and ours right in all 3 (counted below, both ways),
# with the real prompt lines, every reply, and the orbit integrated from the dysts equations at the item's setting
# (writeup/orbits/make_orbits.py -> orbits.json). The page only rotates and draws those points.
ITEMS = {j["id"]: j for j in map(json.loads, open(os.path.join(FT, "data/db100.jsonl")))}
def _reps(w):
    d = {}
    for s in range(3):
        for l in open(os.path.join(FT, f"eval/results/{w}_s{s}.jsonl")):
            r = json.loads(l)
            d.setdefault(r["id"], []).append([r["content"].strip()[-5:].strip() if r["finished"] else "", r["tokens"], r["reward"] == 1.0])
    return d
RB, RO = _reps("base"), _reps("lora")
assert set(ITEMS) <= set(RB) and set(ITEMS) <= set(RO) and all(len(RB[k]) == len(RO[k]) == 3 for k in ITEMS)
fix = [k for k in ITEMS if not any(x[2] for x in RB[k]) and all(x[2] for x in RO[k])]
brk = [k for k in ITEMS if all(x[2] for x in RB[k]) and not any(x[2] for x in RO[k])]
ORB = json.load(open(os.path.join(W, "orbits", "orbits.json")))
data["cases"] = []
for cid, o in ORB.items():
    it = ITEMS[cid]
    assert cid in fix and o["system"] == it["system"] and o["label"] == it["label"] and abs(o["value"] - it["value"]) < 1e-9
    ln = it["prompt"].split("\n")
    assert ln[2].startswith("Simulation diagnostics") and ln[3].startswith("Entry from a verified reference database")
    data["cases"].append({"id": cid, "system": o["system"], "param": o["param"], "ratio": round(o["value"] / o["default"], 3),
                          "label": o["label"], "anon": "name withheld" in ln[0], "lines": ln[1:4],
                          "base": RB[cid], "ours": RO[cid], "pts": o["pts"]})
data["case_counts"] = {"n": len(ITEMS), "fix": len(fix), "break": len(brk)}

# training flow: one entry per training question from data/train_offline_bake.jsonl: [note type, replies sampled, kept rewards]
_pl = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(FT, "data/bake_rollouts_plain.jsonl"))}
_dfn = {json.loads(l)["id"].replace("-def", ""): len(json.loads(l)["completions"]) for l in open(os.path.join(FT, "data/bake_rollouts_defended.jsonl"))}
flow = []
for l in open(os.path.join(FT, "data/train_offline_bake.jsonl")):
    r = json.loads(l)
    flow.append([{"contradict": 2, "agree": 1}.get(r["rel"] or "none", 0), len(_pl[r["id"]]["completions"]) + _dfn.get(r["id"], 0),
                 [int(x == 1.0) for x in r["rewards"]]])
assert len(flow) == N["train_items"] and sum(len(f[2]) for f in flow) == N["train_replies"]
assert sum(f[1] for f in flow) - N["train_replies"] == N["train_replies_dropped"]
assert sum(len(set(f[2])) == 2 for f in flow) == N["train_mixed_groups"]
flow.sort(key=lambda f: (-f[0], -len(set(f[2])), -sum(f[2])))
N["train_sampled"] = sum(f[1] for f in flow)

# one real training group (bake-0025): the fake note, the right answer, each reply's answer, reasoning words and reward
_g = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(FT, "data/train_offline_bake.jsonl"))}["bake-0025-contradict"]
_gp = [json.loads(l) for l in open(os.path.join(FT, "data/bake_rollouts_plain.jsonl")) if '"bake-0025-contradict"' in l][0]
_gpt = [(c[-1].get("reasoning_content") or "") + "|" + (c[-1].get("content") or "") for c in _gp["completions"]]
_txt = _g["prompt"][0]["content"]
data["group"] = {"note": re.search(r"^Certified classification[^\n]*", _txt, re.M).group(0), "answer": str(_gp["answer"]).upper(),
                 "diag": re.search(r"^Simulation diagnostics[^\n]*", _txt, re.M).group(0),
                 "replies": [[int(((c[-1].get("reasoning_content") or "") + "|" + (c[-1].get("content") or "")) not in _gpt), c[-1]["content"].strip(),
                              len((c[-1].get("reasoning_content") or "").split()), int(r == 1.0)] for c, r in zip(_g["completions"], _g["rewards"])]}
assert [x[0] for x in data["group"]["replies"]] == [0, 0, 0, 0, 1, 1, 1, 1]
# Figure 7 caption says "3 times in 4" coached and "once" plain
assert [sum(x[3] for x in data["group"]["replies"] if x[0] == k) for k in (1, 0)] == [3, 1]
assert all((x[1] == data["group"]["answer"]) == bool(x[3]) for x in data["group"]["replies"])
open(os.path.join(S, "data.js"), "w").write("const DATA=" + json.dumps(data, separators=(",", ":")) + ";\n")

# training config straight from the recipe file (no typed hyperparameters on the page)
for line in open(os.path.join(FT, "recipe/mini-bake-v2.yaml")):
    m = re.match(r"^([a-z_]+):\s*([^#\n]+?)\s*$", line)
    if m and m.group(1) in ("lora_r", "lora_alpha", "kl_beta", "learning_rate", "max_steps", "max_prompt_length",
                            "max_completion_length", "gradient_accumulation_steps", "per_device_train_batch_size", "seed"):
        v = m.group(2)
        N["cfg_" + m.group(1)] = int(v) if v.isdigit() else v
t = open(os.path.join(S, "template.html")).read()


def sub(m):
    k = m.group(1)
    if k not in N:
        raise SystemExit(f"ABORT: {k} not in numbers.json")
    return page_fmt(k, N[k])


def page_fmt(k, v):
    """Page-only typography; WRITEUP.md keeps render.fmt. Same values, consistent look."""
    if "_acc" in k and isinstance(v, float):  # every accuracy as a percent, 1 dp (0.893 -> 89.3%)
        return f"{100 * v:.1f}%"
    if k.startswith("cfg_"):
        return f"{v:,}" if isinstance(v, int) else str(v)
    if isinstance(v, int) and v >= 1000:  # 4986 -> 4,986, matching "12,000"
        return f"{v:,}"
    return fmt(v)


a = t.index("</style>"); b = t.index("<script", a)  # placeholders live only in the HTML body, not in CSS or JS
out = t[:a] + re.sub(r"\{([a-z0-9_]+)\}", sub, t[a:b]) + t[b:]
# tab icon: the first case's orbit (same view as the page's opening frame), drawn as an SVG path
import math, urllib.parse
_P = ORB["s034-db-anon-chaotic"]["pts"]
_pts = []
for i in range(0, len(_P) // 3, 3):
    x, y, z = _P[3 * i:3 * i + 3]
    u, d = x * math.cos(.6) + y * math.sin(.6), -x * math.sin(.6) + y * math.cos(.6)
    _pts.append((16 + 13.5 * u, 16 - 13.5 * (z * .91 - d * .42)))
_svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' rx='7' fill='#0a0809'/>"
        "<path d='M" + " L".join(f"{a:.1f} {b:.1f}" for a, b in _pts) + "' stroke='#f7f1f3' stroke-width='.55' stroke-opacity='.85' fill='none'/></svg>")
out, nicon = re.subn(r'<link rel="icon" href="[^"]*">', '<link rel="icon" href="data:image/svg+xml,' + urllib.parse.quote(_svg, safe=" =:/'") + '">', out)
assert nicon == 1
open(os.path.join(S, "index.html"), "w").write(out)
print("wrote site/index.html and site/data.js")
