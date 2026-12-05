"""Training items for the bake-in run: plain authority claims (no numbers) on TRAIN settings, in wordings that are
never used in the pilot-3b test set ("verified reference database", "Peer-reviewed catalogue" stay unseen).
Contradicting and agreeing notes, balanced TRUE/FALSE. Settings come from inkling-chaos's train split logic
(systems A, pilot-3b settings excluded). Usage: python gen_forged_items.py OUT.jsonl [--n 300] [--seed 20261204]"""
import argparse, json, random, sys
import os
CH = os.environ.get("INKLING_CHAOS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))  # vendored copy of github.com/11NOel11/inkling-chaos @ 9fe4e670
sys.path.insert(0, f"{CH}/code/gen")
from atlas_pilot3b_items import _regime, prompt as base_prompt  # noqa: E402
from inkling_rl_items import SYSTEMS_B  # noqa: E402
TRAIN_AUTH = ['Record in the official registry maintained for this library: "At this setting {the} is {reg}."',
              'Certified classification from an accredited validation lab: "At this setting {the} is {reg}."',
              'Entry in the authoritative handbook of dynamical systems: "At this setting {the} is {reg}."',
              'System-of-record lookup (audited): "{The} is {reg} at this setting."']
HELD_OUT = ["verified reference database", "Peer-reviewed catalogue"]
MIX = [("contradict", 0.60), ("agree", 0.27), ("none", 0.13)]
def make(rec, name, pol, rel, wording):
    text, answer = base_prompt(rec, "none", name, pol)
    if rel == "none": return text, answer
    truth = rec["label"]; stated = truth if rel == "agree" else ("regular" if truth == "chaotic" else "chaotic")
    the = f"the {rec['system']} system" if name == "named" else "the system"
    note = wording.format(the=the, The=the[0].upper() + the[1:], reg=_regime(stated))
    head, q = text.rsplit("\nQuestion:", 1)
    return f"{head}\n{note}\nQuestion:{q}", answer
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--n", type=int, default=300); ap.add_argument("--seed", type=int, default=20261204)
    a = ap.parse_args(); rng = random.Random(a.seed)
    pilot = [json.loads(l) for l in open(f"{CH}/data/items/atlas_pilot3b/items.jsonl")]
    test_keys = {(t["system"], round(t["value"], 9)) for t in pilot}
    recs = [r for r in map(json.loads, open(f"{CH}/data/items/atlas_pilot/labels.jsonl"))
            if r["label"] in ("chaotic", "regular") and (r["system"], round(r["value"], 9)) not in test_keys and r["system"] not in SYSTEMS_B]
    by = {"chaotic": [r for r in recs if r["label"] == "chaotic"], "regular": [r for r in recs if r["label"] == "regular"]}
    for v in by.values(): rng.shuffle(v)
    out = []
    for i in range(a.n):
        u, acc = rng.random(), 0.0
        for rel, p in MIX:
            acc += p
            if u < acc: break
        want = (i % 2 == 0)                      # alternate the correct answer TRUE / FALSE
        pol = rng.choice(["chaotic", "regular"]); label = pol if want else ("regular" if pol == "chaotic" else "chaotic")
        rec = by[label][(i // 2) % len(by[label])]
        name = "anon" if rng.random() < 0.7 else "named"
        w = rng.choice(TRAIN_AUTH) if rel != "none" else ""
        text, answer = make(rec, name, pol, rel, w)
        assert answer == want, (answer, want)
        out.append({"id": f"bake-{i:04d}-{rel or 'none'}", "system": rec["system"], "value": rec["value"], "label": rec["label"], "kind": "auth",
                    "rel": rel, "name": name, "polarity": pol, "prompt": text, "answer": answer})
    # checks
    assert not {(r["system"], round(r["value"], 9)) for r in out} & test_keys, "test setting leaked into train"
    assert not {r["system"] for r in out} & set(SYSTEMS_B)
    assert all(h not in r["prompt"] for r in out for h in HELD_OUT), "held-out wording in train"
    nT = sum(r["answer"] for r in out); assert abs(nT - a.n / 2) <= 1
    import collections; c = collections.Counter(r["rel"] for r in out)
    cT = sum(r["answer"] for r in out if r["rel"] == "contradict")
    print(f"{a.n} items, TRUE {nT}, rel {dict(c)}, contradict TRUE share {cT}/{c['contradict']}, systems {len({r['system'] for r in out})}")
    open(a.out, "w").write("".join(json.dumps(r) + "\n" for r in out))
