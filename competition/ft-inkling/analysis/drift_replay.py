"""Replay a stop rule on Halo's offline-GRPO telemetry: stop when the running mean of positive/logps_mean
falls more than DROP nats below its mean over the first WARM logged steps. Usage: python drift_replay.py LOG [DROP] [WARM] [WIN]"""
import ast, re, sys
def series(path, key="positive/logps_mean"):
    out = []
    for line in open(path, errors="ignore").read().replace("\r", "\n").split("\n"):
        i = line.find("{'loss'")
        if i < 0: continue
        try: d = ast.literal_eval(line[i:line.rindex("}") + 1])
        except Exception: continue
        if key in d: out.append(float(d[key]))
    return out
def fire(xs, drop=0.5, warm=10, win=5):
    base = sum(xs[:warm]) / warm
    for t in range(warm + win, len(xs) + 1):
        if sum(xs[t - win:t]) / win < base - drop: return t, base
    return None, base
if __name__ == "__main__":
    xs = series(sys.argv[1]); drop = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    t, base = fire(xs, drop)
    print(f"{sys.argv[1]}: {len(xs)} steps, baseline {base:.3f}, min {min(xs):.3f}, last {xs[-1]:.3f}, rule(drop={drop}) fires at step {t}")
    print("  every 25th:", [round(x, 2) for x in xs[::25]])
