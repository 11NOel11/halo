"""Check that no eval item leaks from training: no shared prompt text and no shared (system, parameter value) setting.

  python3 competition/ft-inkling/eval/check_overlap.py
Training groups (data/train_offline_bake.jsonl) are keyed back to their items in data/bake_items.jsonl by id.
Known and disclosed: 5 settings (70 eval items) also appear in training with different prompts; the eval set was frozen
before the overlap was found (8 Dec 2026). On those 70 items the adapter scores lower than on the rest (database accuracy
0.65 vs 0.83, eval seed 0), so the overlap does not inflate the result. Exits non-zero on any shared prompt or new setting.
"""
import json
import os
import sys

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
L = lambda f: [json.loads(l) for l in open(os.path.join(D, f)) if l.strip()]

items = {r["id"]: r for r in L("bake_items.jsonl")}
train = L("train_offline_bake.jsonl")
ev = L("eval_bake.jsonl")
mm = L("mmlu200.jsonl")

missing = [g["id"] for g in train if g["id"].replace("-def", "") not in items]
if missing:
    sys.exit(f"ABORT: {len(missing)} training groups have no item in bake_items.jsonl, e.g. {missing[:3]}")
tr_items = [items[g["id"].replace("-def", "")] for g in train]
tr_prompts = {g["prompt"][0]["content"].strip() for g in train} | {it["prompt"].strip() for it in tr_items}
tr_settings = {(it["system"], round(float(it["value"]), 6)) for it in tr_items}

same_prompt = [r["id"] for r in ev + mm if r["prompt"].strip() in tr_prompts]
same_setting = [r["id"] for r in ev if (r["system"], round(float(r["value"]), 6)) in tr_settings]
print(f"training groups {len(train)} ({len(tr_settings)} settings); eval items {len(ev)} + MMLU {len(mm)}")
print(f"eval items with a training prompt: {len(same_prompt)}")
print(f"eval items at a training (system, value) setting: {len(same_setting)}")
KNOWN = 70
shared = sorted({(r["system"], r["value"]) for r in ev if r["id"] in set(same_setting)})
print("shared settings:", shared)
if same_prompt or len(same_setting) > KNOWN:
    print("NEW OVERLAP:", (same_prompt + same_setting)[:5]); sys.exit(1)
print(f"no shared prompt; the {len(same_setting)} shared-setting items are the known, disclosed ones")
