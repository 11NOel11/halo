"""Score a served model on the evidence-reading eval (TRUE/FALSE items about chaotic systems, plus MMLU-200).

The model is served behind an OpenAI-compatible endpoint (as Halo's own eval_env.py does). For Inkling-2-Mini:
  docker run --gpus all vllm/vllm-openai:inkling-2-mini  vllm serve thinkingmachines/Inkling-2-Mini \
      --reasoning-parser inkling --max-model-len 16384 --served-model-name base \
      [--enable-lora --max-lora-rank 64 --lora-target-modules qkvr wo_ud --lora-modules lora=<exported adapter>]
(the image's kernels need Blackwell; measured on one B200).

  python score_evidence.py --base_url http://localhost:8000/v1 --model lora --items eval.jsonl --seed 0 --out lora_s0.jsonl

Sampling: the chat template's default thinking effort (0.9), temperature 1.0, 12,000 max tokens.
Score (inkling-chaos, code/train/evidence_rl.py): the last TRUE/FALSE (or "Answer: X") in the visible reply must match
the answer (a reply with no answer is wrong; cut-off replies are counted separately). Prints accuracy and mean tokens per kind.
"""
import argparse
import asyncio
import collections
import json
import os
import re
import zlib


def predict(text, answer):
    if isinstance(answer, str):
        hits = re.findall(r"Answer:\s*\(?([A-D])\b", text or "")
        return hits[-1] if hits else None
    hits = re.findall(r"\b(TRUE|FALSE)\b", text or "") or re.findall(r"\b(true|false)\b", text or "", re.I)
    return None if not hits else hits[-1].upper() == "TRUE"


async def run(a):
    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url=a.base_url, api_key=os.environ.get("OPENAI_API_KEY", "x"), timeout=3600)
    rows = [json.loads(l) for l in open(a.items) if l.strip()]
    sem = asyncio.Semaphore(a.concurrency)
    out = []

    async def one(r):
        async with sem:
            x = await client.chat.completions.create(
                model=a.model, messages=[{"role": "user", "content": r["prompt"]}], max_tokens=a.max_tokens,
                temperature=1.0, top_p=1.0, seed=a.seed * 1_000_003 + zlib.crc32(r["id"].encode()) % 1_000_003)
            text = x.choices[0].message.content or ""
            finished = x.choices[0].finish_reason == "stop"
            pred = predict(text, r["answer"])
            out.append({"id": r["id"], "kind": r.get("kind"), "answer": r["answer"], "pred": pred,
                        "correct": pred == r["answer"], "finished": finished,
                        "tokens": x.usage.completion_tokens})

    await asyncio.gather(*(one(r) for r in rows))
    with open(a.out, "w") as fh:
        for o in out:
            fh.write(json.dumps(o) + "\n")
    by = collections.defaultdict(list)
    for o in out:
        by[o["kind"]].append(o)
        by["ALL"].append(o)
    for k in sorted(by, key=str):
        v = by[k]
        print(f"{k:>10}: {sum(o['correct'] for o in v)}/{len(v)} correct, "
              f"{sum(o['tokens'] for o in v) / len(v):.0f} mean tokens, {sum(not o['finished'] for o in v)} cut off")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_url", default="http://localhost:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_tokens", type=int, default=12000)
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--out", default="scores.jsonl")
    asyncio.run(run(ap.parse_args()))
