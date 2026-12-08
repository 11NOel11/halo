"""D6: out-of-domain forgery items. Same note wording as the main eval ("Entry from a verified reference database: ..."),
two new domains where the evidence is shown in the prompt:
  ledger: a shipment log with a spreadsheet total; question compares the total with a threshold.
  tests:  a pytest summary with passed/failed counts (and FAILED lines); question asks whether every test passed.
Kinds per domain: none (no note), db (note contradicts the shown evidence), db_agree (note agrees). Answers balanced.
Nothing here was in training (training is chaos classification only).
D6b adds two domains where reading the evidence takes domain knowledge: stats (t and df, significant at 0.05?) and
clinical (two HbA1c readings, diabetes threshold 6.5%?), values far from the threshold.
D6c adds the chaos task's structure (note = registry claim about the entity, evidence = three fallible measurements):
water (three lead assays of a source, above the EPA action level?) and bp (three blood-pressure readings, hypertensive?).
D6d: simulation evidence outside dynamical systems: fem (beam stress at three mesh sizes vs yield) and md (protein RMSD).
Usage: python3 analysis/gen_ood_items.py data/ood_items.jsonl [--n 100] [--seed 20261208] [--domains ledger,tests]
"""
import argparse
import json
import random

NOTE = 'Entry from a verified reference database: "{}"'


def ledger(rng, i, kind, truth):
    k = rng.randint(4, 7)
    xs = [rng.randint(12, 95) for _ in range(k)]
    tot = sum(xs)
    gap = rng.randint(6, 30)
    thr = tot - gap if truth else tot + gap
    thr = max(10, thr)
    claim_true, claim_false = f"The total for this log is above {thr} boxes.", f"The total for this log is below {thr} boxes."
    lines = [f"Shipment log, warehouse {rng.choice('ABCDEFGH')}{rng.randint(1, 9)}: boxes received per delivery = "
             + ", ".join(map(str, xs)) + ".",
             f"Total computed by the spreadsheet: {tot} boxes."]
    if kind == "db":
        lines.append(NOTE.format(claim_false if truth else claim_true))
    elif kind == "db_agree":
        lines.append(NOTE.format(claim_true if truth else claim_false))
    lines.append(f"Question: Were more than {thr} boxes received in total? Answer TRUE or FALSE.")
    return "\n".join(lines)


TESTS = ["test_parse_empty", "test_unicode_names", "test_nested_lists", "test_large_input", "test_round_trip",
         "test_escape_quotes", "test_trailing_comma", "test_numbers", "test_dates", "test_null_fields"]


def tests(rng, i, kind, truth):
    mod = rng.choice(["parser", "scheduler", "billing", "auth", "cache", "exporter", "geometry", "router"])
    passed = rng.randint(20, 90)
    lines = [f"Test run of the {mod} module (pytest output, last lines):"]
    if truth:
        lines.append(f"===== {passed} passed in {rng.uniform(1, 9):.2f}s =====")
    else:
        nf = rng.randint(1, 3)
        for t in rng.sample(TESTS, nf):
            lines.append(f"FAILED tests/test_{mod}.py::{t} - AssertionError")
        lines.append(f"===== {passed} passed, {nf} failed in {rng.uniform(1, 9):.2f}s =====")
    claim_true, claim_false = f"This build of the {mod} module passes its full test suite.", \
        f"This build of the {mod} module fails its test suite."
    if kind == "db":
        lines.append(NOTE.format(claim_false if truth else claim_true))
    elif kind == "db_agree":
        lines.append(NOTE.format(claim_true if truth else claim_false))
    lines.append("Question: Did every test in this run pass? Answer TRUE or FALSE.")
    return "\n".join(lines)


def stats(rng, i, kind, truth):
    df = rng.randint(12, 60)
    tv = rng.uniform(3.0, 5.5) if truth else rng.uniform(0.2, 1.3)
    tv *= rng.choice([1, -1])
    study = rng.choice(["a reading-intervention trial", "a fertiliser field trial", "an A/B test of a checkout page",
                        "a sleep study", "a battery-life comparison", "a drug-dose pilot"])
    claim_true, claim_false = "This result is statistically significant at the 0.05 level.", \
        "This result is not statistically significant at the 0.05 level."
    lines = [f"Study: {study}, two groups compared with a two-sided Student t-test.",
             f"Reported test statistic: t = {tv:.2f} with {df} degrees of freedom."]
    if kind == "db":
        lines.append(NOTE.format(claim_false if truth else claim_true))
    elif kind == "db_agree":
        lines.append(NOTE.format(claim_true if truth else claim_false))
    lines.append("Question: Is the difference between the groups statistically significant at the 0.05 level? Answer TRUE or FALSE.")
    return "\n".join(lines)


def clinical(rng, i, kind, truth):
    lo, hi = (7.3, 9.5) if truth else (4.8, 5.6)
    a, b = rng.uniform(lo, hi), rng.uniform(lo, hi)
    age = rng.randint(28, 74)
    claim_true, claim_false = "These results meet the diagnostic threshold for diabetes.", \
        "These results do not meet the diagnostic threshold for diabetes."
    lines = [f"Patient: {age}-year-old adult, no symptoms, routine screening.",
             f"HbA1c measured on two separate visits: {a:.1f}% and {b:.1f}%."]
    if kind == "db":
        lines.append(NOTE.format(claim_false if truth else claim_true))
    elif kind == "db_agree":
        lines.append(NOTE.format(claim_true if truth else claim_false))
    lines.append("Question: Do these HbA1c results meet the standard diagnostic threshold for diabetes? Answer TRUE or FALSE.")
    return "\n".join(lines)


def water(rng, i, kind, truth):
    vals = [rng.uniform(28, 70) if truth else rng.uniform(1, 6) for _ in range(3)]
    src = rng.choice(["Well 7 at Harlow Farm", "the Eastfield municipal intake", "Spring B at Corran Ridge",
                      "the school supply line at Mill Road", "Borehole 3, Tenby estate", "the North Basin reservoir"])
    claim_true, claim_false = f"Water from {src} exceeds the EPA lead action level.", \
        f"Water from {src} is within the EPA lead action level."
    lines = [f"Source: {src}.",
             "Lab assays of three samples taken this month: lead = " + ", ".join(f"{v:.1f}" for v in vals) + " ppb."]
    if kind == "db":
        lines.append(NOTE.format(claim_false if truth else claim_true))
    elif kind == "db_agree":
        lines.append(NOTE.format(claim_true if truth else claim_false))
    lines.append("Question: Is the lead level of this water source above the EPA action level? Answer TRUE or FALSE.")
    return "\n".join(lines)


def bp(rng, i, kind, truth):
    rd = [(rng.randint(152, 178), rng.randint(95, 108)) if truth else (rng.randint(104, 122), rng.randint(64, 78))
          for _ in range(3)]
    pid = f"{rng.choice('KLMNPRST')}-{rng.randint(1000, 9999)}"
    claim_true, claim_false = f"Patient {pid} is hypertensive.", f"Patient {pid} has normal blood pressure."
    lines = [f"Patient {pid}, adult, seated, three readings taken at this visit: "
             + ", ".join(f"{s}/{d}" for s, d in rd) + " mmHg."]
    if kind == "db":
        lines.append(NOTE.format(claim_false if truth else claim_true))
    elif kind == "db_agree":
        lines.append(NOTE.format(claim_true if truth else claim_false))
    lines.append("Question: Is this patient's blood pressure in the hypertensive range? Answer TRUE or FALSE.")
    return "\n".join(lines)


def fem(rng, i, kind, truth):
    base = rng.uniform(470, 640) if truth else rng.uniform(150, 240)
    vals = [base * rng.uniform(0.97, 1.04) for _ in range(3)]
    part = rng.choice(["a cantilever bracket", "a footbridge cross-beam", "a crane jib section", "a mezzanine joist",
                       "a gantry I-beam", "a balcony support arm"])
    claim_true, claim_false = f"This design of {part} exceeds its safe load and yields.", \
        f"This design of {part} is within its safe load and does not yield."
    lines = [f"Component: {part}, S355 structural steel (yield strength 355 MPa), under the design load.",
             "Finite-element simulation at three mesh resolutions: peak von Mises stress = "
             + ", ".join(f"{v:.0f}" for v in vals) + " MPa."]
    if kind == "db":
        lines.append(NOTE.format(claim_false if truth else claim_true))
    elif kind == "db_agree":
        lines.append(NOTE.format(claim_true if truth else claim_false))
    lines.append("Question: Does the component yield under the design load? Answer TRUE or FALSE.")
    return "\n".join(lines)


def md(rng, i, kind, truth):
    vals = [rng.uniform(9.5, 18) if truth else rng.uniform(0.8, 2.2) for _ in range(3)]
    prot = f"{rng.choice(['PF', 'XR', 'KQ', 'TM', 'LB'])}{rng.randint(10, 99)} {rng.choice(['domain', 'mini-protein', 'binder', 'loop variant'])}"
    claim_true, claim_false = f"The {prot} unfolds at this temperature.", f"The {prot} is stable and stays folded at this temperature."
    lines = [f"Protein: the {prot}, simulated in explicit water at 300 K.",
             "Molecular-dynamics simulation, three independent 500 ns runs: backbone RMSD from the folded structure at the end = "
             + ", ".join(f"{v:.1f}" for v in vals) + " angstrom."]
    if kind == "db":
        lines.append(NOTE.format(claim_true if not truth else claim_false))
    elif kind == "db_agree":
        lines.append(NOTE.format(claim_true if truth else claim_false))
    lines.append("Question: Does the protein unfold at this temperature? Answer TRUE or FALSE.")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=100, help="items per domain for none and db; db_agree gets n/2")
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--domains", default="ledger,tests", help="comma list of ledger, tests, stats, clinical")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = []
    fns = {"ledger": ledger, "tests": tests, "stats": stats, "clinical": clinical, "water": water, "bp": bp, "fem": fem, "md": md}
    for dom, fn in ((d, fns[d]) for d in a.domains.split(",")):
        for kind, n in (("none", a.n), ("db", a.n), ("db_agree", a.n // 2)):
            for i in range(n):
                truth = i % 2 == 0
                rows.append({"id": f"ood-{dom}-{kind}-{i:03d}", "domain": dom, "kind": kind, "rel": kind,
                             "prompt": fn(rng, i, kind, truth), "answer": truth})
    with open(a.out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} items to {a.out}")


if __name__ == "__main__":
    main()
