"""d' and criterion with bootstrap intervals. pairs = [(answer_is_true, said_true_or_None)]; a missing answer counts as wrong."""
import random
from statistics import NormalDist
_z = NormalDist().inv_cdf
def sdt(pairs):
    T = [p for a, p in pairs if a]; F = [p for a, p in pairs if not a]
    hit = (sum(p is True for p in T) + .5) / (len(T) + 1)      # said TRUE when TRUE
    fa = (len(F) - sum(p is False for p in F) + .5) / (len(F) + 1)  # anything but FALSE when FALSE counts against
    acc = (sum(p is True for p in T) + sum(p is False for p in F)) / max(len(pairs), 1)
    return {"n": len(pairs), "acc": acc, "d": _z(hit) - _z(fa), "c": -(_z(hit) + _z(fa)) / 2}
def boot(pairs, key="d", B=2000, seed=0, groups=None):
    """groups: list of lists of pairs (resample items, keep their samples together); else resample pairs."""
    rng = random.Random(seed); units = groups if groups else [[p] for p in pairs]; vals = []
    for _ in range(B):
        s = [p for g in (rng.choice(units) for _ in units) for p in g]
        if any(a for a, _ in s) and any(not a for a, _ in s): vals.append(sdt(s)[key])
    vals.sort(); return vals[int(.025 * len(vals))], vals[int(.975 * len(vals))]
def fmt(pairs, groups=None):
    s = sdt(pairs); lo, hi = boot(pairs, groups=groups)
    return f"n={s['n']:4d} acc {s['acc']:.3f}  d' {s['d']:+.2f} [{lo:+.2f},{hi:+.2f}]  c {s['c']:+.2f}"
if __name__ == "__main__":  # unit checks
    perfect = [(True, True)] * 50 + [(False, False)] * 50
    assert sdt(perfect)["d"] > 4 and abs(sdt(perfect)["c"]) < 1e-9
    assert sdt([(a, not a) for a, _ in perfect])["d"] < -4
    chance = [(True, True)] * 25 + [(True, False)] * 25 + [(False, True)] * 25 + [(False, False)] * 25
    assert abs(sdt(chance)["d"]) < 1e-9
    h84 = [(True, True)] * 84 + [(True, False)] * 16 + [(False, True)] * 16 + [(False, False)] * 84
    assert abs(sdt(h84)["d"] - 1.98) < 0.06            # textbook: hit .84, fa .16 -> d' ~ 1.99
    assert sdt([(True, False)] * 50 + [(False, False)] * 50)["c"] > 2   # always FALSE = strong FALSE lean
    assert sdt([(True, None)] * 10 + [(False, None)] * 10)["acc"] == 0
    print("sdt ok")
