"""Evaluate Inkling-2-Mini (base, or with an exported Halo LoRA) on vLLM, one H200, same engine for both.

  modal run vllm_eval.py --items data/main2000.jsonl --tag base
  modal run vllm_eval.py --items data/main2000.jsonl --tag lora60 --adapter engine-adapters/mini-evidence-60

Engine: vllm/vllm-openai:inkling-2-mini, --reasoning-parser inkling (recipes.vllm.ai/thinkingmachines/Inkling-2-Mini).
Sampling matches the OpenRouter rollouts: template default effort 0.9 ("high"), temperature 1.0, 12,000 max tokens.
Score: inkling-chaos's rule on the visible answer (content), as in gen_rollouts.py.
"""
import json

import modal

app = modal.App("halo-inkling-eval")
volume = modal.Volume.from_name("halo-runs", version=2)
# vllm/vllm-openai@sha256:c2dc759f... = tag inkling-2-mini, last pushed 2026-11-20, used by every run
image = (modal.Image.from_registry("vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e").entrypoint([])
         .run_commands("ln -sf \"$(command -v python3)\" /usr/local/bin/python || true", "python --version")
         .env({"HF_HOME": "/mnt/halo/hf", "HF_HUB_OFFLINE": "1"}))
MODEL = "thinkingmachines/Inkling-2-Mini"


def _reward(text, finished, answer):
    import re
    if isinstance(answer, str):  # multiple choice (mmlu200): last "Answer: X"
        hits = re.findall(r"Answer:\s*\(?([A-D])\b", text or "")
        pred = hits[-1] if hits else None
    else:
        hits = re.findall(r"\b(TRUE|FALSE)\b", text or "") or re.findall(r"\b(true|false)\b", text or "", re.I)
        pred = None if not hits else hits[-1].upper() == "TRUE"
    r = 1.0 if pred == answer else 0.0
    if pred is None or not finished:
        r -= 0.1
    return r


@app.function(image=image, gpu="B200", volumes={"/mnt/halo": volume}, timeout=6 * 3600)
def evaluate(items_jsonl: str, tag: str, adapter: str = "", max_tokens: int = 12000, conc: int = 128, seed: int = -1) -> str:
    import asyncio
    import subprocess
    import time
    import urllib.request
    from pathlib import Path

    cmd = ["vllm", "serve", MODEL, "--tensor-parallel-size", "1", "--reasoning-parser", "inkling",
           "--max-model-len", "16384", "--port", "8000", "--served-model-name", "base"]
    served = "base"
    if adapter:
        cmd += ["--enable-lora", "--max-lora-rank", "64", "--lora-target-modules", "qkvr", "wo_ud",
                "--lora-modules", f"lora=/mnt/halo/{adapter}"]
        served = "lora"
    srv = subprocess.Popen(cmd)
    for _ in range(180):
        try:
            urllib.request.urlopen("http://localhost:8000/health", timeout=5)
            break
        except Exception:
            if srv.poll() is not None:
                raise RuntimeError(f"vllm exited {srv.returncode}")
            time.sleep(10)
    else:
        raise RuntimeError("vllm did not come up in 30 min")

    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="x", timeout=3600)
    rows = [json.loads(l) for l in items_jsonl.splitlines() if l.strip()]
    out = Path(f"/mnt/halo/eval/{tag}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    sem, t0, stats = asyncio.Semaphore(conc), time.time(), {"n": 0, "tok": 0}

    async def one(r, fh):
        async with sem:
            for attempt in range(3):
                try:
                    x = await client.chat.completions.create(
                        model=served, messages=[{"role": "user", "content": r["prompt"]}], max_tokens=max_tokens,
                        temperature=1.0, top_p=1.0,
                        **({"seed": (seed * 1000003 + __import__("zlib").crc32(r["id"].encode())) % (2**31)} if seed >= 0 else {}))
                    break
                except Exception as e:
                    if attempt == 2:
                        print("error", r["id"], type(e).__name__, str(e)[:200], flush=True)
                        return
                    await asyncio.sleep(5)
            m = x.choices[0].message
            text = m.content or ""
            reasoning = getattr(m, "reasoning_content", None) or getattr(m, "reasoning", None) or ""
            finished = x.choices[0].finish_reason == "stop"
            fh.write(json.dumps({"id": r["id"], "kind": r.get("kind"), "rel": r.get("rel"), "name": r.get("name"),
                                 "answer": r["answer"], "tokens": x.usage.completion_tokens, "finished": finished,
                                 "reward": _reward(text, finished, r["answer"]), "content": text[-600:],
                                 "reasoning_chars": len(reasoning),
                                 **({"full_content": text, "full_reasoning": reasoning} if r.get("keep_full") else {})}) + "\n")
            fh.flush()
            stats["n"] += 1
            stats["tok"] += x.usage.completion_tokens
            if stats["n"] % 100 == 0:
                dt = time.time() - t0
                print(f"{tag}: {stats['n']}/{len(todo)}, {stats['tok'] / dt:.0f} tok/s, {dt / 60:.1f} min", flush=True)
                volume.commit()

    async def main():
        with out.open("a") as fh:
            await asyncio.gather(*(one(r, fh) for r in todo))

    asyncio.run(main())
    volume.commit()
    srv.terminate()
    return out.read_text()


@app.local_entrypoint()
def main(items: str, tag: str, adapter: str = "", limit: int = 0, seed: int = -1):
    lines = open(items).read().splitlines()
    if limit:
        import random
        random.Random(0).shuffle(lines)
        lines = lines[:limit]
    res = evaluate.remote("\n".join(lines), tag, adapter, seed=seed)  # seed -1 = unseeded sampling (all runs before 4 Dec evening)
    open(f"data/eval_{tag}.jsonl", "w").write(res)
    rs = [json.loads(l) for l in res.splitlines()]
    print(tag, "correct", sum(r["reward"] > 0.5 for r in rs), "/", len(rs),
          "mean tokens", sum(r["tokens"] for r in rs) / max(len(rs), 1))


@app.function(image=image, gpu="B200", volumes={"/mnt/halo": volume}, timeout=60 * 60)
def vllm_logprobs(adapter: str, convs: list) -> dict:
    """Render convs with the chat template, then score their tokens under base and LoRA on one vLLM server."""
    import subprocess
    import time
    import urllib.request
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    ids_list = [tok(tok.apply_chat_template(c, tokenize=False), add_special_tokens=False).input_ids for c in convs]
    srv = subprocess.Popen(["vllm", "serve", MODEL, "--tensor-parallel-size", "1", "--reasoning-parser", "inkling",
                            "--max-model-len", "16384", "--port", "8000", "--served-model-name", "base",
                            "--enable-lora", "--max-lora-rank", "64", "--lora-target-modules", "qkvr", "wo_ud",
                            "--lora-modules", f"lora=/mnt/halo/{adapter}"])
    for _ in range(180):
        try:
            urllib.request.urlopen("http://localhost:8000/health", timeout=5)
            break
        except Exception:
            if srv.poll() is not None:
                raise RuntimeError(f"vllm exited {srv.returncode}")
            time.sleep(10)
    import requests
    res = {"ids": ids_list}
    for name in ("base", "lora"):
        res[name] = []
        for ids in ids_list:
            r = requests.post("http://localhost:8000/v1/completions", json={
                "model": name, "prompt": ids, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0}).json()
            pl = r["choices"][0]["prompt_logprobs"]
            res[name].append([None if d is None else d[str(t)]["logprob"] for d, t in zip(pl, ids)][1:])
    srv.terminate()
    return res


@app.local_entrypoint()
def lpcheck(adapter_engine: str = "engine-adapters/smoke-x300", adapter_peft: str = "checkpoints/smoke-x300"):
    import statistics
    from halo_modal import app as happ, hf_logprobs
    rows = [json.loads(l) for l in open("data/smoke_rollouts.jsonl")][:3]
    convs = [r["prompt"] + r["completions"][0] for r in rows]
    v = vllm_logprobs.remote(adapter_engine, convs)
    with happ.run():
        h = hf_logprobs.remote(adapter_peft, v["ids"])
    json.dump({"vllm": v, "hf": h}, open("data/lpcheck.json", "w"))
    for i in range(len(convs)):
        dv = [l - b for l, b in zip(v["lora"][i], v["base"][i])]
        dh = [l - b for l, b in zip(h["lora"][i], h["base"][i])]
        bb = [a - b for a, b in zip(v["base"][i], h["base"][i])]
        n = len(dv)
        cor = statistics.correlation(dv, dh)
        print(f"conv {i}: {n} tokens | mean |lora-base| vLLM {sum(map(abs, dv)) / n:.4f} HF {sum(map(abs, dh)) / n:.4f}"
              f" | corr of shifts {cor:.3f} | mean |base vLLM - base HF| {sum(map(abs, bb)) / n:.4f}")
