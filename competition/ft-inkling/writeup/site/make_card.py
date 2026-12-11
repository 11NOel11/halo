"""Share card (site/og.png, 1200x630) for link previews: the page title and the first case's real orbit
(writeup/orbits/orbits.json, same rotation as the page's opening frame). Needs matplotlib."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = os.path.dirname(os.path.abspath(__file__))
o = json.load(open(os.path.join(S, "..", "orbits", "orbits.json")))["s034-db-anon-chaotic"]
P = np.array(o["pts"]).reshape(-1, 3)
a, ce, se = 0.6, 0.91, 0.42
u = P[:, 0] * np.cos(a) + P[:, 1] * np.sin(a)
d = -P[:, 0] * np.sin(a) + P[:, 1] * np.cos(a)
v = P[:, 2] * ce - d * se
dd = d * ce + P[:, 2] * se
k = 2.6 / (2.6 + dd * 0.55)
X, Y = u * k, v * k
BG, INK, MUTE, PINK = "#0a0809", "#f7f1f3", "#a8999e", "#ff9ebb"
fig = plt.figure(figsize=(12, 6.3), dpi=100, facecolor=BG)
ax = fig.add_axes([0.53, 0.06, 0.45, 0.88]); ax.set_facecolor(BG); ax.axis("off"); ax.set_aspect("equal")
near = 1 - (dd - dd.min()) / (dd.max() - dd.min())
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
segs = np.stack([np.c_[X[:-1], Y[:-1]], np.c_[X[1:], Y[1:]]], 1)
rgba = np.c_[np.tile(to_rgb(MUTE), (len(segs), 1)), 0.15 + 0.65 * near[1:]]  # far is faint, near is bright, as on the page
ax.add_collection(LineCollection(segs, colors=rgba, linewidths=0.8)); ax.autoscale()
ax.plot(X[-260:], Y[-260:], color=INK, lw=1.6, alpha=0.95); ax.plot(X[-1], Y[-1], "o", color=INK, ms=5)
for t, y, c, sz, w in (("One forged line beats", 0.74, INK, 44, "bold"), ("the evidence for", 0.64, INK, 44, "bold"),
                       ("Inkling 2 Mini.", 0.54, INK, 44, "bold"), ("After Halo, it mostly", 0.38, PINK, 36, "bold"),
                       ("reads the evidence.", 0.30, PINK, 36, "bold")):
    fig.text(0.06, y, t, color=c, fontsize=sz, fontweight=w, family=["Inter", "Helvetica Neue", "Arial"], va="center")
fig.text(0.06, 0.12, "Noel Thomas · White Circle Halo, ft-inkling track", color=MUTE, fontsize=17, family=["Inter", "Helvetica Neue", "Arial"])
fig.savefig(os.path.join(S, "og.png"), facecolor=BG)
print("wrote og.png")
