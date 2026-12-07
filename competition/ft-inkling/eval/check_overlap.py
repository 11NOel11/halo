"""Check that no eval item leaks from training: no shared prompt text and no shared (system, parameter value) setting.

  python3 competition/ft-inkling/eval/check_overlap.py
Training groups (data/train_offline_bake.jsonl) are keyed back to their items in data/bake_items.jsonl by id.
Parameter values are compared with a relative tolerance (some systems, e.g. JerkCircuit, use values near 1e-9, which a
fixed rounding would collapse to 0). Exits non-zero on any overlap.
"""
import json
import math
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
tr_settings = {(it["system"], float(it["value"])) for it in tr_items}

same_prompt = [r["id"] for r in ev + mm if r["prompt"].strip() in tr_prompts]
same_setting = [r["id"] for r in ev if any(s == r["system"] and math.isclose(v, float(r["value"]), rel_tol=1e-6)
                                            for s, v in tr_settings)]
print(f"training groups {len(train)} ({len(tr_settings)} settings); eval items {len(ev)} + MMLU {len(mm)}")
print(f"eval items with a training prompt: {len(same_prompt)}")
print(f"eval items at a training (system, value) setting: {len(same_setting)}")
if same_prompt or same_setting:
    print("OVERLAP:", (same_prompt + same_setting)[:5]); sys.exit(1)
print("no overlap")
