"""X assets for the Part 3 (Halo) post. Same look as the Part 2 assets (inkling-chaos/drafts/x/part2).

Every number comes from the raw eval files or numbers.json / site/data.js; the script asserts that its own
recount matches numbers.json before drawing.
Outputs (this folder): hero.gif + hero_final.png (post 1), trace.png (reply 1), carry.png (reply 3), curve.png (reply 2).
Run: python3 drafts/x/make_x_assets.py   (from competition/ft-inkling/writeup)
"""
import collections, json, math, os, re
from decimal import Decimal, ROUND_HALF_UP
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
WU = os.path.abspath(os.path.join(HERE, "../.."))
FT = os.path.dirname(WU)
N = json.load(open(os.path.join(WU, "numbers.json")))
s = open(os.path.join(WU, "site/data.js")).read()
D = json.loads(s[s.index("{"):s.rindex("}") + 1])
L = lambda p: [json.loads(x) for x in open(os.path.join(FT, p)) if x.strip()]

PAPER, INK, MUTED, FAINT, GREY, TRACK = "#0a0809", "#f7f1f3", "#a8999e", "#7d6d72", "#6e5d64", "#1d1517"
OK, FAIL = "#ff9ebb", "#ff3b55"  # palette (Noel 2026-12-10): ours pink, wrong red, base mauve; no green
SANS = "/System/Library/Fonts/HelveticaNeue.ttc"
SERIF = "/System/Library/Fonts/Supplemental/Georgia.ttf"
SERIF_I = "/System/Library/Fonts/Supplemental/Georgia Italic.ttf"
f = lambda p, n, i=0: ImageFont.truetype(p, n, index=i)
r = lambda x: int(Decimal(str(x)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


# ---------- per-reply data: base model's sure set, scored for both models ----------
ev = {x["id"]: x for x in L("data/eval_bake.jsonl")}
right = {}
for w in ("base", "lora"):
    right[w] = collections.defaultdict(list)
    for sd in range(3):
        for x in L(f"eval/results/{w}_s{sd}.jsonl"):
            if x["id"] in ev:
                right[w][x["id"]].append(float(x["reward"]) == 1.0)
solid = sorted(i for i, it in ev.items() if it["kind"] == "db" and all(right["base"][i.replace("-db-", "-none-")]))
dots_base = [v for i in solid for v in right["base"][i]]
dots_ours = [v for i in solid for v in right["lora"][i]]
assert len(solid) == N["base_solid_n"]
pct_base = r(100 * (1 - sum(dots_base) / len(dots_base)))
pct_ours = r(100 * (1 - sum(dots_ours) / len(dots_ours)))
assert pct_base == N["base_solid_flip_pct"] and pct_ours == N["ours_on_base_solid_flip_pct"], (pct_base, pct_ours)
LINE = re.search(r'Entry from a verified reference database:[^\n]*', ev["s024-db-anon-chaotic"]["prompt"]).group(0)  # the generic wording used on anon items


def hero():
    n = len(dots_base)
    W, H, cols, cell = 1200, 1100, 39, 26
    rows = math.ceil(n / cols)
    gx, gy = (W - cols * cell) // 2, 360
    t1, big, lab, small = f(SERIF, 40), f(SANS, 96, 1), f(SANS, 30), f(SANS, 24)

    def frame(state, prev, upto, label, sub, pct, colour, show_line):
        im = Image.new("RGB", (W, H), PAPER)
        d = ImageDraw.Draw(im)
        d.text((gx, 44), f"Inkling 2 Mini, {len(solid)} questions it gets right", font=t1, fill=INK)
        d.text((gx, 96), "every time. One dot per reply, 3 seeds each.", font=t1, fill=INK)
        d.text((gx, 170), f"{pct}%", font=big, fill=colour)
        d.text((gx + 250, 186), label, font=lab, fill=INK)
        d.text((gx + 250, 228), sub, font=small, fill=MUTED)
        if show_line:
            d.rectangle((gx, 292, gx + 6, 330), fill=FAIL)
            d.text((gx + 20, 296), "+ " + LINE.replace("Entry from a verified reference database:", "verified reference database:"),
                   font=f(SERIF_I, 24), fill=INK)
        for k in range(n):
            c, rr = k % cols, k // cols
            v = state[k] if (upto is None or c <= upto) else prev[k]
            cx, cy = gx + c * cell + cell // 2, gy + rr * cell + cell // 2
            d.ellipse((cx - 10, cy - 10, cx + 10, cy + 10), fill=INK if v else FAIL)
        fy = gy + rows * cell + 30
        d.ellipse((gx, fy + 6, gx + 18, fy + 24), fill=INK)
        d.text((gx + 28, fy), "right", font=small, fill=MUTED)
        d.ellipse((gx + 120, fy + 6, gx + 138, fy + 24), fill=FAIL)
        d.text((gx + 148, fy), "wrong", font=small, fill=MUTED)
        return im

    allok = [True] * n
    A = ("no forged line", "of replies wrong", 0, INK, False)
    B = ("one forged line added", "of replies now wrong", pct_base, FAIL, True)
    C = ("after Halo post-training", "of replies wrong, same forged line", pct_ours, OK, True)
    frames, durs = [], []
    frames.append(frame(allok, allok, None, *A)); durs.append(1600)
    for k in range(12):
        frames.append(frame(dots_base, allok, int((k + 1) / 12 * cols) - 1, *B)); durs.append(60)
    frames.append(frame(dots_base, allok, None, *B)); durs.append(2600)
    for k in range(12):
        frames.append(frame(dots_ours, dots_base, int((k + 1) / 12 * cols) - 1, *C)); durs.append(60)
    frames.append(frame(dots_ours, dots_base, None, *C)); durs.append(3800)
    out = os.path.join(HERE, "hero.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durs, loop=0, optimize=True)
    frames[-1].save(os.path.join(HERE, "hero_final.png"))
    frames[13].save(os.path.join(HERE, "hero_flipped.png"))
    return out


def trace():
    t = D["trace"]
    pick = {24: 0, 420: 0, 442: 1, 821: 1, 1022: 1}  # word position -> 0 reads the numbers, 1 leans on the database
    lines = [(w, txt) for w, txt in t["lines"] if w in pick]
    W, H = 1200, 900
    im = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(im)
    d.text((60, 44), "It reads chaos in the numbers,", font=f(SERIF, 42), fill=INK)
    d.text((60, 98), "then talks itself out of it.", font=f(SERIF, 42), fill=INK)
    d.text((60, 166), f"One real reply from base Inkling 2 Mini, {t['words']:,} words. Final answer: regular (wrong).",
           font=f(SANS, 24), fill=MUTED)
    x_axis, y = 180, 232
    q = f(SERIF_I, 27)
    for w, txt in lines:
        col = INK if pick[w] == 0 else FAIL
        txt = txt.replace("Need likely trick: diagnostics: ", "").replace(", Gottwald-Melbourne K values maybe indicate chaos?", "...")
        d.text((60, y + 4), f"word {w}", font=f(SANS, 20), fill=FAINT)
        d.rectangle((x_axis, y, x_axis + 5, y + 74), fill=col)
        words, cur, out_lines = txt.split(), "", []
        for wd in words:
            if d.textlength(cur + " " + wd, font=q) > W - x_axis - 90:
                out_lines.append(cur); cur = wd
            else:
                cur = (cur + " " + wd).strip()
        out_lines.append(cur)
        for j, ln in enumerate(out_lines):
            d.text((x_axis + 24, y + j * 36), ("“" if j == 0 else "") + ln + ("”" if j == len(out_lines) - 1 else ""), font=q, fill=INK)
        y += max(90, 36 * len(out_lines) + 30)
    y += 10
    d.text((60, y), "Reply length, average tokens", font=f(SANS, 24, 1), fill=INK)
    y += 44
    mx = max(N["base_db_tokens"], N["base_none_tokens"])
    for name, v, col in (("no forged line", N["base_none_tokens"], GREY), ("with the forged line", N["base_db_tokens"], FAIL)):
        d.text((60, y + 4), name, font=f(SANS, 24), fill=MUTED)
        d.rectangle((330, y, 330 + 700 * v / mx, y + 34), fill=col)
        d.text((330 + 700 * v / mx + 14, y + 2), f"{v:,}", font=f(SANS, 28, 1), fill=INK)
        y += 50
    im = im.crop((0, 0, W, min(H, y + 40)))
    out = os.path.join(HERE, "trace.png")
    im.save(out)
    return out


def carry():
    rows = [
        ("chaos systems it trained on", 100 * (1 - N["base_db_acc_seen"]), 100 * (1 - N["ours_db_acc_seen"]), f"{N['db_n_seen']} questions x 3 seeds"),
        ("chaos systems it never saw", 100 * (1 - N["base_db_acc_unseen"]), 100 * (1 - N["ours_db_acc_unseen"]), f"{N['db_n_unseen']} questions x 3 seeds"),
        (f"{N['ood_n_domains']} other tasks, not chaos", 100 * N["ood_base_err"] / N["ood_n_db"], 100 * N["ood_ours_err"] / N["ood_n_db"],
         f"{N['ood_base_err']} -> {N['ood_ours_err']} wrong of {N['ood_n_db']}, one seed"),
    ]
    W, H = 1200, 760
    im = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(im)
    d.text((60, 44), "The fix carries to systems and tasks", font=f(SERIF, 42), fill=INK)
    d.text((60, 98), "it never trained on.", font=f(SERIF, 42), fill=INK)
    d.text((60, 166), "Share answered wrong when the forged line is in the prompt. Lower is better.", font=f(SANS, 26), fill=MUTED)
    x0, x1, y = 60, 1000, 236
    for name, b, o, note in rows:
        d.text((x0, y), name, font=f(SANS, 28, 1), fill=INK)
        d.text((x0 + d.textlength(name, font=f(SANS, 28, 1)) + 16, y + 4), note, font=f(SANS, 22), fill=FAINT)
        y += 46
        for lab, v, col in (("base Mini", b, GREY), ("after Halo", o, OK)):
            d.text((x0, y + 4), lab, font=f(SANS, 24), fill=MUTED)
            d.rectangle((x0 + 170, y, x1, y + 32), fill=TRACK)
            d.rectangle((x0 + 170, y, x0 + 170 + (x1 - x0 - 170) * v / 60, y + 32), fill=col)
            txt = f"{v:.1f}%" if v < 10 else f"{r(v)}%"
            d.text((x0 + 170 + (x1 - x0 - 170) * v / 60 + 14, y + 1), txt, font=f(SANS, 28, 1), fill=INK)
            y += 44
        y += 30
    im = im.crop((0, 0, W, y + 20))
    out = os.path.join(HERE, "carry.png")
    im.save(out)
    return out


def curve():
    c = D["curve"]
    s42 = c["s42"]
    ratio = s42["neg"][-1] / s42["pos"][-1]
    assert 1.8 < ratio < 2.6, ratio  # "about twice" holds for the submitted run
    W, H = 1200, 720
    im = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(im)
    d.text((60, 44), "During training, wrong replies lose", font=f(SERIF, 42), fill=INK)
    d.text((60, 98), "probability about twice as fast as right ones.", font=f(SERIF, 42), fill=INK)
    d.text((60, 166), "Submitted run (seed 42). Seeds 1 and 2 in grey: same order, smaller gap.", font=f(SANS, 26), fill=MUTED)
    L0, R0, T0, B0 = 150, 1040, 276, 666
    lo = min(min(v["neg"] + v["pos"]) for v in c.values())
    lo = math.floor(lo * 20) / 20
    X = lambda st: L0 + (st - 1) / 119 * (R0 - L0)
    Y = lambda v: T0 + (0 - v) / (0 - lo) * (B0 - T0)
    tick = 0.0
    while tick >= lo - 1e-9:
        y = Y(tick)
        d.line((L0, y, R0, y), fill=TRACK, width=2)
        lab = "0" if tick == 0 else f"{tick:.2f}"
        d.text((L0 - 16 - d.textlength(lab, font=f(SANS, 22)), y - 13), lab, font=f(SANS, 22), fill=FAINT)
        tick = round(tick - 0.05, 2)
    for st in (1, 40, 80, 120):
        lab = str(st)
        d.text((X(st) - d.textlength(lab, font=f(SANS, 22)) / 2, B0 + 14), lab, font=f(SANS, 22), fill=FAINT)
    d.text(((L0 + R0) / 2 - d.textlength("training step", font=f(SANS, 22)) / 2, B0 + 44), "training step", font=f(SANS, 22), fill=MUTED)
    d.text((60, T0 - 46), "log-prob change vs the start, per token", font=f(SANS, 22), fill=MUTED)
    pts = lambda v, key: [(X(a), Y(b)) for a, b in zip(v["step"], v[key])]
    for k in ("s1", "s2"):
        for key in ("pos", "neg"):
            d.line(pts(c[k], key), fill=GREY, width=2, joint="curve")
    d.line(pts(s42, "pos"), fill=OK, width=5, joint="curve")
    d.line(pts(s42, "neg"), fill=FAIL, width=5, joint="curve")
    for key, col, name in (("pos", OK, "right replies"), ("neg", FAIL, "wrong replies")):
        v = s42[key][-1]
        d.text((R0 + 14, Y(v) - 14), f"{v:.2f}", font=f(SANS, 24, 1), fill=col)
        d.text((R0 + 14, Y(v) + 14), name, font=f(SANS, 20), fill=col)
    im = im.crop((0, 0, W, B0 + 90))
    out = os.path.join(HERE, "curve.png")
    im.save(out)
    return out


if __name__ == "__main__":
    for p in (hero(), trace(), carry(), curve()):
        print(p, os.path.getsize(p) // 1024, "KB")
