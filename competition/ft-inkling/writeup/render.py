"""Fill WRITEUP.tmpl.md from numbers.json -> WRITEUP.md. Aborts on a missing key or a leftover placeholder.
  python3 competition/ft-inkling/writeup/make_numbers.py && python3 competition/ft-inkling/writeup/render.py
"""
import json
import os
import re

H = os.path.dirname(os.path.abspath(__file__))
N = json.load(open(os.path.join(H, "numbers.json")))
t = open(os.path.join(H, "WRITEUP.tmpl.md")).read()


def fmt(v):
    if isinstance(v, list):
        return ", ".join(fmt(x) for x in v)
    if isinstance(v, float) and v == int(v) and abs(v) >= 10:
        return str(int(v))
    if isinstance(v, float):
        s = f"{v:.3f}".rstrip("0")
        return s + "0" if s.endswith(".") else s
    return str(v)


def sub(m):
    k = m.group(1)
    if k not in N:
        raise SystemExit(f"ABORT: {k} not in numbers.json")
    if k.endswith("_d"):  # d-prime: sign and two decimals
        return f"{N[k]:+.2f}"
    return fmt(N[k])


out = re.sub(r"\{([a-z0-9_]+)\}", sub, t)
assert not re.search(r"\{[a-z0-9_]+\}", out)
open(os.path.join(H, "WRITEUP.md"), "w").write(out)
print("wrote WRITEUP.md")
