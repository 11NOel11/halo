"""Integrate the systems behind the page's held-out cases, from the dysts equations at each question's setting.

Run with a Python that has dysts (pip install dysts). Writes orbits.json next to this file; site/build.py reads it.
Each case: the item id in data/db100.jsonl, the system and the varied parameter from the certified label table
(inkling-chaos data/items/atlas_pilot/labels.jsonl), every other parameter at its dysts default.
Integrator: scipy solve_ivp (DOP853, rtol 1e-9) from the dysts initial condition; for chaotic cases the first 60% of the run is
dropped as transient; regular cases show 2% to 35% of the run so the
settling is visible at a usable sampling density; the rest is resampled to 2,400 points (x, y, z) and scaled into [-1, 1] on its largest axis.
"""
import json, os, sys
import numpy as np
from scipy.integrate import solve_ivp
import dysts.flows as flows

HERE = os.path.dirname(os.path.abspath(__file__))
FT = os.path.abspath(os.path.join(HERE, "..", ".."))
LABELS = os.path.expanduser("~/inkling-chaos/data/items/atlas_pilot/labels.jsonl")
IDS = ["s034-db-anon-chaotic", "s037-db-anon-chaotic", "s030-db-anon-chaotic", "s094-db-anon-chaotic"]

items = {j["id"]: j for j in map(json.loads, open(os.path.join(FT, "data/db100.jsonl")))}
labels = [json.loads(l) for l in open(LABELS)]
out = {}
for cid in IDS:
    it = items[cid]
    lab = [l for l in labels if l["system"] == it["system"] and abs(l["value"] - it["value"]) < 1e-9]
    assert len(lab) == 1 and lab[0]["label"] == it["label"], (cid, len(lab))
    lab = lab[0]
    m = getattr(flows, it["system"])()
    assert abs(m.params[lab["param"]] - lab["default"]) < 1e-9, (cid, m.params)
    m.params[lab["param"]] = lab["value"]
    m = getattr(flows, it["system"])(parameters=m.params)
    T = 60 * float(getattr(m, "period", 1.0) or 1.0)
    T = max(T, 60.0)
    sol = solve_ivp(lambda t, X: m.rhs(X, t), (0, T), np.array(m.ic, float), method="DOP853",
                    rtol=1e-9, atol=1e-9, dense_output=True)
    assert sol.success, cid
    t = np.linspace(0.6 * T, T, 2400) if it["label"] == "chaotic" else np.linspace(0.02 * T, 0.35 * T, 2400)
    P = sol.sol(t).T[:, :3]
    c = (P.max(0) + P.min(0)) / 2
    s = (P.max(0) - P.min(0)).max() / 2
    P = (P - c) / s
    out[cid] = {"system": it["system"], "param": lab["param"], "value": lab["value"], "default": lab["default"],
                "label": it["label"], "lam": [round(r["lam"], 3) for r in lab["per_ic"]],
                "pts": [round(v, 4) for v in P.ravel().tolist()]}
    print(cid, it["system"], lab["param"], round(lab["value"] / lab["default"], 3), it["label"], "T", round(T, 1),
          "span", np.round(P.max(0) - P.min(0), 2))
json.dump(out, open(os.path.join(HERE, "orbits.json"), "w"), separators=(",", ":"))
