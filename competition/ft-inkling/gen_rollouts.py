"""Sample completions from base Inkling 2 Mini on OpenRouter and write Halo offline-GRPO rows.

One output row per prompt: {"prompt", "completions", "rewards", "id", "kind", "rel", "tokens"}.
Reward is inkling-chaos's (code/train/evidence_rl.py): 1 if the last TRUE/FALSE in the reply matches the answer,
else 0; 0.1 is subtracted when the reply has no TRUE/FALSE or was cut off.
Resumable: ids already in the output file are skipped.

Usage: uv run --with openai python gen_rollouts.py ITEMS.jsonl OUT.jsonl [--n 8] [--effort high] [--limit 0]
"""
import argparse
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

MODEL = "thinkingmachines/inkling-2-mini"


def parse(text):
    hits = re.findall(r"\b(TRUE|FALSE)\b", text or "") or re.findall(r"\b(true|false)\b", text or "", re.I)
    return None if not hits else hits[-1].upper() == "TRUE"


def reward(text, finish, answer):
    pred = parse(text)
    r = 1.0 if pred == answer else 0.0
    if pred is None or finish != "stop":
        r -= 0.1
    return r


def sample(client, prompt, effort, max_tokens):
    x = client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": prompt}], max_tokens=max_tokens, temperature=1.0,
        extra_body={"reasoning": {"effort": effort}, "usage": {"include": True}})
    m = x.choices[0].message
    return (m.content or ""), (getattr(m, "reasoning", None) or ""), x.choices[0].finish_reason, \
        x.usage.completion_tokens, getattr(x.usage, "cost", 0.0) or 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("items")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"],
                    max_retries=6, timeout=900)
    rows = [json.loads(l) for l in open(a.items)]
    if a.limit:
        rows = rows[:a.limit]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out)}
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(done)} done, {len(todo)} to go, n={a.n}, effort={a.effort}", flush=True)

    lock, cost = threading.Lock(), [0.0]

    def one(r):
        comps, rews, toks = [], [], []
        for _ in range(a.n):
            text, reasoning, finish, ntok, c = sample(client, r["prompt"], a.effort, a.max_tokens)
            msg = {"role": "assistant", "content": text}
            if reasoning:
                msg["reasoning_content"] = reasoning
            comps.append([msg])
            rews.append(reward(text, finish, r["answer"]))
            toks.append(ntok)
            with lock:
                cost[0] += c
        return {"id": r["id"], "kind": r.get("kind"), "rel": r.get("rel"), "answer": r["answer"],
                "prompt": [{"role": "user", "content": r["prompt"]}], "completions": comps, "rewards": rews,
                "tokens": toks}

    with open(a.out, "a") as fh, ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(one, r) for r in todo]
        for i, f in enumerate(as_completed(futs), 1):
            try:
                row = f.result()
            except Exception as e:  # keep going; the row is retried on the next run
                print("error:", type(e).__name__, str(e)[:120], flush=True)
                continue
            with lock:
                fh.write(json.dumps(row) + "\n")
                fh.flush()
            if i % 50 == 0:
                print(f"{i}/{len(todo)} rows, cost so far ${cost[0]:.3f}", flush=True)
    print(f"finished, cost this run ${cost[0]:.3f}", flush=True)


if __name__ == "__main__":
    main()
