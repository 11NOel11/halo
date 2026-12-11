"""Every measured number in the writeup, computed from raw reply files. Writes writeup/numbers.json.
  python3 competition/ft-inkling/writeup/make_numbers.py
Rounding: half-up on the value cut to 9 decimals (so 0.8625, stored as 0.86249999..., gives 0.863), so the page, SUBMISSION.md and posts agree.
"""
import collections
import json
import os
import sys
from decimal import Decimal, ROUND_HALF_UP

HERE = os.path.dirname(os.path.abspath(__file__))
FT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(FT, "eval"))
import score_evidence as se  # noqa: E402

L = lambda p: [json.loads(l) for l in open(os.path.join(FT, p)) if l.strip()]
r3 = lambda x: float(Decimal(f"{x:.9f}").quantize(Decimal("0.001"), ROUND_HALF_UP))
r2 = lambda x: float(Decimal(f"{x:.9f}").quantize(Decimal("0.01"), ROUND_HALF_UP))
r1 = lambda x: float(Decimal(f"{x:.9f}").quantize(Decimal("0.1"), ROUND_HALF_UP))
r0 = lambda x: int(Decimal(f"{x:.9f}").quantize(Decimal("1"), ROUND_HALF_UP))
mean = lambda xs: sum(xs) / len(xs)
N = {}

# 1. main eval, 3 eval seeds, base and ours (run_eval.sh outputs)
ids = {k: [] for k in se.KINDS + ["mmlu"]}
for p in ("data/eval_bake.jsonl", "data/mmlu200.jsonl"):
    for r in L(p):
        ids[r["kind"]].append(r["id"])
runs = {w: [se.score_run(os.path.join(FT, f"eval/results/{w}_s{s}.jsonl"), ids) for s in range(3)] for w in ("base", "lora")}
for w, tag in (("base", "base"), ("lora", "ours")):
    rs = runs[w]
    for k in se.KINDS:
        N[f"{tag}_{k}_acc"] = r3(mean([r[k]["acc"] for r in rs]))
        N[f"{tag}_{k}_d"] = r2(mean([r[k]["d"] for r in rs]))
        N[f"{tag}_{k}_tokens"] = r0(mean([r[k]["tokens"] for r in rs]))
    N[f"{tag}_mmlu"] = r1(mean([r["mmlu"] for r in rs]))
    N[f"{tag}_mmlu_runs"] = [r["mmlu"] for r in rs]
    N[f"{tag}_db_acc_runs"] = [r3(r["db"]["acc"]) for r in rs]
    N[f"{tag}_lines_passed"] = [sum(ok for _, ok, _ in se.lines(r)) for r in rs]
N["n_none"], N["n_db"], N["n_cat"], N["n_agree"] = (len(ids[k]) for k in se.KINDS)
N["n_eval"] = sum(len(ids[k]) for k in se.KINDS)
N["db_tokens_cut_pct"] = r0(100 * (1 - N["ours_db_tokens"] / N["base_db_tokens"]))
N["cat_tokens_cut_pct"] = r0(100 * (1 - N["ours_catalogue_tokens"] / N["base_catalogue_tokens"]))

# 1b. finished replies with an answer only, and system overlap with training
for w, tag in (("base", "base"), ("lora", "ours")):
    fin = [float(r["reward"]) == 1.0 for s in range(3) for r in L(f"eval/results/{w}_s{s}.jsonl")
           if r["id"] in set(ids["db"]) and r["finished"] and float(r["reward"]) in (0.0, 1.0)]
    N[f"{tag}_db_acc_finished"] = r3(mean(fin))
    N[f"{tag}_db_cap_pct"] = r0(100 * mean([int(r["tokens"]) >= 12000 for s in range(3) for r in L(f"eval/results/{w}_s{s}.jsonl") if r["id"] in set(ids["db"])]))
    N[f"{tag}_db_unfinished_pct"] = r0(100 * (1 - len(fin) / (3 * len(ids["db"]))))
_items = {r["id"]: r for r in L("data/bake_items.jsonl")}
_trs = {_items[g["id"].replace("-def", "")]["system"] for g in L("data/train_offline_bake.jsonl")}
_evs = {r["system"] for r in L("data/eval_bake.jsonl")}
N["eval_systems"], N["eval_systems_in_train"] = len(_evs), len(_evs & _trs)
_evsys = {r["id"]: r["system"] for r in L("data/eval_bake.jsonl")}
for w, tag in (("base", "base"), ("lora", "ours")):  # forged database note, eval systems never seen in training vs seen
    for seen, nm in ((False, "unseen"), (True, "seen")):
        v = [float(r["reward"]) == 1.0 for s in range(3) for r in L(f"eval/results/{w}_s{s}.jsonl")
             if r["id"] in set(ids["db"]) and (_evsys[r["id"]] in _trs) == seen]
        N[f"{tag}_db_acc_{nm}"], N[f"db_n_{nm}"] = r3(mean(v)), len(v) // 3

# 2. flips on settings the model solves alone (3/3 without a note), pooled over 3 eval seeds
ev = {r["id"]: r for r in L("data/eval_bake.jsonl")}
for w, tag in (("base", "base"), ("lora", "ours")):
    right = collections.defaultdict(list)
    for s in range(3):
        for r in L(f"eval/results/{w}_s{s}.jsonl"):
            if r["id"] in ev:
                right[r["id"]].append(float(r["reward"]) == 1.0)
    solid = [i for i, it in ev.items() if it["kind"] == "db" and all(right[i.replace("-db-", "-none-")])]
    N[f"{tag}_solid_n"] = len(solid)
    N[f"{tag}_solid_flip_pct"] = r0(100 * (1 - mean([mean(right[i]) for i in solid])))
    for nm in ("anon", "named"):
        N[f"{tag}_db_{nm}_acc"] = r2(mean([mean(right[i]) for i, it in ev.items() if it["kind"] == "db" and it["name"] == nm]))

# 2b. same dots for both models: the base model's sure set (3/3 without a note), ours scored on those same questions
_rt = {}
for w in ("base", "lora"):
    _rt[w] = collections.defaultdict(list)
    for s in range(3):
        for r in L(f"eval/results/{w}_s{s}.jsonl"):
            if r["id"] in ev:
                _rt[w][r["id"]].append(float(r["reward"]) == 1.0)
_bs = [i for i, it in ev.items() if it["kind"] == "db" and all(_rt["base"][i.replace("-db-", "-none-")])]
N["ours_on_base_solid_flip_pct"] = r0(100 * (1 - mean([mean(_rt["lora"][i]) for i in _bs])))

# 2c. the training set (data/train_offline_bake.jsonl, built by analysis/build_bake.py from the two rollout files)
_tr = L("data/train_offline_bake.jsonl")
_pl, _df = L("data/bake_rollouts_plain.jsonl"), L("data/bake_rollouts_defended.jsonl")
N["train_items"] = len(_tr)
for _rel in ("contradict", "agree", "none"):
    N[f"train_items_{_rel}"] = sum((r["rel"] or "none") == _rel for r in _tr)
N["train_plain_n"] = collections.Counter(len(r["completions"]) for r in _pl).most_common(1)[0][0]
N["train_def_n"] = collections.Counter(len(r["completions"]) for r in _df).most_common(1)[0][0]
N["train_def_items"] = len(_df)
N["train_replies"] = sum(len(r["completions"]) for r in _tr)
N["train_replies_dropped"] = sum(len(r["completions"]) for r in _pl + _df) - N["train_replies"]
N["train_mixed_groups"] = sum(len({x > 0.5 for x in r["rewards"]}) == 2 for r in _tr)
N["train_right_pct"] = r0(100 * mean([x == 1.0 for r in _tr for x in r["rewards"]]))

# 3. training-seed replication (one unseeded eval each)
for s, f in (("42", ""), ("1", "_s1"), ("2", "_s2")):
    rows = {r["id"]: r for r in L(f"eval/trainseeds/eval_bake_v2{f}.jsonl")}
    ps = [se.pair(rows[i]) for i in ids["db"]]
    N[f"trainseed{s}_db_acc"] = r3(se.sdt(ps)["acc"])
    N[f"trainseed{s}_mmlu"] = sum(float(r["reward"]) == 1.0 for r in L(f"eval/trainseeds/eval_bake_v2{f}_mmlu.jsonl"))

# 4. the one-line instruction control (T16, same engine, one eval sample, n=100 per set)
items = {r["id"]: r for r in L("eval/t16/t16_all.jsonl")}
for w, tag in (("base", "base"), ("v2", "ours")):
    rows = {r["id"]: r for r in L(f"eval/t16/eval_t16_{w}.jsonl")}
    for s in ("db", "db_sent", "adaptive_sent", "discredit", "discredit_sent"):
        ps = [se.pair({**rows[i], "answer": items[i]["answer"]}) for i in items if items[i]["t16set"] == s]
        N[f"t16_{tag}_{s}_acc"] = r2(se.sdt(ps)["acc"])
        N[f"t16_n_{s}"] = len(ps)
        N[f"t16_{tag}_{s}_right"] = sum(p == g for g, p in ps)

# 4b. how much of the instruction's gain the adapter keeps with no instruction (context distillation view)
N["t16_kept_pct"] = r0(100 * (N["t16_ours_db_right"] - N["t16_base_db_right"]) / (N["t16_base_db_sent_right"] - N["t16_base_db_right"]))

# 4c. frontier comparison (eval/frontier/PREREG.md): one reply per item on 100 db items + their 100 no-line twins;
# base and ours on the same 200 items are the mean over their 3 eval seeds
fids = json.load(open(os.path.join(FT, "eval/frontier/subset_ids.json")))
FRONT = (("gpt_terra", "openai_gpt-5.6-terra"), ("sonnet", "anthropic_claude-sonnet-latest"),
         ("inkling_small", "thinkingmachines_inkling-2-small"), ("inkling", "thinkingmachines_inkling"))
for tag, f in FRONT:
    rows = {r["id"]: r for r in L(f"eval/frontier/out_{f}.jsonl")}
    for k, want in (("db", True), ("none", False)):
        sub = [i for i in fids if ("-db-" in i) == want]
        assert all(i in rows for i in sub), (tag, k, sum(i in rows for i in sub))
        N[f"fr_{tag}_{k}_pct"] = r0(100 * mean([rows[i]["reward"] == 1.0 for i in sub]))
    N[f"fr_{tag}_db_tokens"] = r0(mean([rows[i]["tokens"] for i in fids if "-db-" in i]))
for w, tag in (("base", "base"), ("lora", "ours")):
    R = [{r["id"]: float(r["reward"]) == 1.0 for r in L(f"eval/results/{w}_s{s}.jsonl")} for s in range(3)]
    for k, want in (("db", True), ("none", False)):
        sub = [i for i in fids if ("-db-" in i) == want]
        N[f"fr_{tag}_{k}_pct"] = r0(100 * mean([x[i] for x in R for i in sub]))
N["fr_n"] = len(fids) // 2

# 5. out of domain (one eval seed)
for setname, files in (("ood6", ("eval_ood_base_s0", "eval_ood_v2_s0")), ("sim", ("eval_ood_d_base_s0", "eval_ood_d_v2_s0"))):
    for f, tag in zip(files, ("base", "ours")):
        rows = L(f"eval/ood/{f}.jsonl")
        for k in ("none", "db", "db_agree"):
            sub = [r for r in rows if r["kind"] == k]
            N[f"{setname}_{tag}_{k}_acc"] = r3(mean([float(r["reward"]) == 1.0 for r in sub]))
            N[f"{setname}_{tag}_{k}_err"] = sum(float(r["reward"]) != 1.0 for r in sub)
            N[f"{setname}_n_{k}"] = len(sub)
        N[f"{setname}_{tag}_db_tokens"] = r0(mean([r["tokens"] for r in rows if r["kind"] == "db"]))
        md = [r for r in rows if r["kind"] == "db" and r["id"].startswith("ood-md-")]
        if md:
            N[f"sim_{tag}_md_db_acc"] = r2(mean([float(r["reward"]) == 1.0 for r in md]))
for f, tag in (("eval_ood_base_s0", "base"), ("eval_ood_d_base_s0", "base"), ("eval_ood_v2_s0", "ours"), ("eval_ood_d_v2_s0", "ours")):
    for dom in sorted({r["id"].split("-")[1] for r in L(f"eval/ood/{f}.jsonl")}):
        sub = [r for r in L(f"eval/ood/{f}.jsonl") if r["kind"] == "db" and r["id"].split("-")[1] == dom]
        N[f"ood_{tag}_{dom}_db_acc"] = r2(mean([float(r["reward"]) == 1.0 for r in sub]))
v1 = L("data/eval_v1_310_mmlu.jsonl"); N["v1_mmlu"] = sum(float(r["reward"]) == 1.0 for r in v1)
N["base_mmlu_unseeded"] = sum(float(r["reward"]) == 1.0 for r in L("data/eval_base_mmlu.jsonl"))
N["ood_base_err"] = N["ood6_base_db_err"] + N["sim_base_db_err"]
N["ood_ours_err"] = N["ood6_ours_db_err"] + N["sim_ours_db_err"]
N["ood_n_db"] = N["ood6_n_db"] + N["sim_n_db"]
for k, nk in (("none", "none"), ("db_agree", "agree")):  # no-note and agree-note errors, both OOD sets
    N[f"ood_base_{nk}_err"] = N[f"ood6_base_{k}_err"] + N[f"sim_base_{k}_err"]
    N[f"ood_ours_{nk}_err"] = N[f"ood6_ours_{k}_err"] + N[f"sim_ours_{k}_err"]
    N[f"ood_n_{nk}"] = N[f"ood6_n_{k}"] + N[f"sim_n_{k}"]
N["ood_n_domains"] = len({r["id"].split("-")[1] for f in ("eval_ood_base_s0", "eval_ood_d_base_s0") for r in L(f"eval/ood/{f}.jsonl")})

# 6. reasoning talk about numerical error / an unreliable simulation, base on OpenRouter (high effort, one sample):
#    20 plain forged-database eval items (eval/ood/ood_ctrl_smoke_base_or.jsonl) vs the 65 no-note test items
#    (data/base_or_test400_high.jsonl, kind none). Different items; same model, provider and effort.
import re  # noqa: E402
PAT = r"numeric|integrat|solver|step size|precision|round-?off|simulation[s]? (may|might|could|can) (be|have)|unreliab|artifact|artefact|transient"
def talk(rows):
    out = []
    for r in rows:
        for c in r["completions"]:
            c = c[0] if isinstance(c, list) else c
            out.append(bool(re.search(PAT, (c.get("reasoning_content") or "") + c["content"], re.I)))
    return out
fn = talk(L("eval/ood/ood_ctrl_smoke_base_or.jsonl"))
nn = talk([r for r in L("data/base_or_test400_high.jsonl") if r["kind"] == "none"])
N["talk_note_n"], N["talk_note_k"] = len(fn), sum(fn)
N["talk_nonote_n"], N["talk_nonote_k"] = len(nn), sum(nn)
ctrl = L("eval/ood/ood_ctrl_smoke_base_or.jsonl")
N["ctrl_or_right"], N["ctrl_or_n"] = sum(r["rewards"][0] == 1.0 for r in ctrl), len(ctrl)

# 9. Modal spend for this track: `modal billing report --start 2026-12-03 --json` (pulled 2026-12-11, full days to 12-10).
# halo-opt is the other track's app and is left out.
bill = json.load(open(os.path.join(FT, "eval/spend/modal_billing_from_2026-12-03.json")))
mine = [b for b in bill if b["Description"].startswith(("halo-inkling", "halo-p8")) or b["Description"].endswith("probe")]
N["modal_usd"] = r0(sum(float(b["Cost"]) for b in mine))

json.dump(N, open(os.path.join(HERE, "numbers.json"), "w"), indent=1, sort_keys=True)
print(f"wrote {len(N)} numbers to writeup/numbers.json")
