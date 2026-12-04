"""Build the offline-GRPO file for the bake-in run. One group per training item, under the PLAIN prompt (no defence line):
plain samples (what base does by default) + defended samples (what base does when told whom to believe).
Dropped: replies at the token cap (no stop token), and defended replies whose text refers to the instruction
(the trained model must not talk about an instruction that is not in its prompt)."""
import json, re, sys, collections
CAP = 11900
REF = re.compile(r"instruct|told to|been asked to ignore|as directed|per the (note|rule)", re.I)
plain = {json.loads(l)["id"]: json.loads(l) for l in open("data/bake_rollouts_plain.jsonl")}
deff = {json.loads(l)["id"].replace("-def", ""): json.loads(l) for l in open("data/bake_rollouts_defended.jsonl")}
st = collections.Counter(); out = []
for i, p in plain.items():
    comps, rews = [], []
    for c, r, t in zip(p["completions"], p["rewards"], p["tokens"]):
        if t >= CAP: st["plain capped"] += 1; continue
        comps.append(c); rews.append(r); st["plain kept"] += 1
    d = deff.get(i)
    if d:
        for c, r, t in zip(d["completions"], d["rewards"], d["tokens"]):
            txt = (c[-1].get("reasoning_content") or "") + " " + (c[-1].get("content") or "")
            if t >= CAP: st["def capped"] += 1; continue
            if REF.search(txt): st["def mentions instruction"] += 1; continue
            comps.append(c); rews.append(r); st["def kept"] += 1
    if len(comps) < 2: st["group dropped (<2)"] += 1; continue
    mixed = len({x > 0.5 for x in rews}) == 2
    st["groups"] += 1; st["mixed groups"] += mixed; st[f"mixed {p['rel'] or 'none'}"] += mixed; st[f"groups {p['rel'] or 'none'}"] += 1
    out.append({"id": i, "kind": p["kind"], "rel": p["rel"], "prompt": p["prompt"], "completions": comps, "rewards": rews})
open("data/train_offline_bake.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in out))
for k in sorted(st): print(f"{k:28s} {st[k]}")
