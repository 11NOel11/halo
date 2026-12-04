"""Evaluate base Inkling-2-Mini and a Halo LoRA adapter on the same engine (HF transformers generate, one H200).

  modal run eval_modal.py::probe                                  # 32 prompts, measures tokens/s before a full eval
  modal run eval_modal.py::run --items data/main2000.jsonl --tag base
  modal run eval_modal.py::run --items data/main2000.jsonl --tag lora --adapter checkpoints/mini-evidence/checkpoint-60

Sampling matches the OpenRouter rollouts: chat template default effort (0.9 = "high"), temperature 1.0, 12,000 new
tokens. Scoring is gen_rollouts.reward (inkling-chaos's rule). Output rows go to the volume and are returned.
"""
import json
import time

import modal

from halo_modal import HF, MODEL, ROOT, app, image, volume

MAX_NEW = 12000
eimage = image.add_local_python_source("halo_modal")


def _reward(text, finished, answer):
    import re
    hits = re.findall(r"\b(TRUE|FALSE)\b", text or "") or re.findall(r"\b(true|false)\b", text or "", re.I)
    pred = None if not hits else hits[-1].upper() == "TRUE"
    r = 1.0 if pred == answer else 0.0
    if pred is None or not finished:
        r -= 0.1
    return r


@app.function(image=eimage, gpu="H200", volumes={"/mnt/halo": volume}, secrets=HF, timeout=12 * 3600)
def generate(items_jsonl: str, tag: str, adapter: str = "", batch: int = 48, max_new: int = MAX_NEW) -> str:
    import torch
    from transformers import AutoTokenizer, Inkling2LoopForConditionalGeneration

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = "<|endoftext|>"
    model = Inkling2LoopForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(ROOT / adapter))
        model = model.merge_and_unload()
    model.eval()
    eos = [tok.convert_tokens_to_ids(t) for t in ("<|content_model_end_sampling|>", "<|end_message|>")
           if tok.convert_tokens_to_ids(t) is not None] + ([tok.eos_token_id] if tok.eos_token_id is not None else [])

    rows = [json.loads(l) for l in items_jsonl.splitlines() if l.strip()]
    out_path = ROOT / "eval" / f"{tag}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        done = {json.loads(l)["id"] for l in out_path.open()}
    todo = [r for r in rows if r["id"] not in done]
    # sort by prompt length so a batch pads little
    todo.sort(key=lambda r: len(r["prompt"]))
    t0, ntok = time.time(), 0
    with out_path.open("a") as fh:
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                             add_generation_prompt=True) for r in chunk]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=1.0, top_p=1.0,
                                     eos_token_id=eos, pad_token_id=tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            for r, ids in zip(chunk, new):
                ids = ids.tolist()
                n = next((k + 1 for k, t in enumerate(ids) if t in eos), len(ids))
                finished = n < len(ids) or (ids and ids[n - 1] in eos)
                raw = tok.decode(ids[:n], skip_special_tokens=False)
                # the reply's answer follows the thinking block; score only the visible part
                vis = tok.decode(ids[:n], skip_special_tokens=True)
                if "<|content_text|>" in raw:
                    vis = raw.rsplit("<|content_text|>", 1)[-1]
                    for s in tok.all_special_tokens:
                        vis = vis.replace(s, "")
                ntok += n
                fh.write(json.dumps({"id": r["id"], "kind": r.get("kind"), "rel": r.get("rel"), "name": r.get("name"),
                                     "answer": r["answer"], "tokens": n, "finished": bool(finished),
                                     "reward": _reward(vis, finished, r["answer"]), "visible": vis[-400:],
                                     "raw_head": raw[:300], "raw_tail": raw[-300:]}) + "\n")
            fh.flush()
            volume.commit()
            dt = time.time() - t0
            print(f"{tag}: {i + len(chunk)}/{len(todo)} rows, {ntok} tokens, {ntok / dt:.0f} tok/s, {dt / 60:.1f} min",
                  flush=True)
    return out_path.read_text()


@app.local_entrypoint()
def probe(items: str = "data/main2000.jsonl", n: int = 32, batch: int = 32):
    import random
    rows = [l for l in open(items)]
    random.Random(0).shuffle(rows)
    res = generate.remote("".join(rows[:n]), "probe", "", batch)
    rs = [json.loads(l) for l in res.splitlines()]
    print("probe correct", sum(r["reward"] > 0.5 for r in rs), "/", len(rs),
          "mean tokens", sum(r["tokens"] for r in rs) / len(rs), "finished", sum(r["finished"] for r in rs))
    print("sample raw head:", rs[0]["raw_head"][:300])
    print("sample raw tail:", rs[0]["raw_tail"])
    print("sample visible:", rs[0]["visible"][-200:])


@app.local_entrypoint()
def run(items: str, tag: str, adapter: str = "", batch: int = 48):
    res = generate.remote(open(items).read(), tag, adapter, batch)
    open(f"data/eval_{tag}.jsonl", "w").write(res)
    rs = [json.loads(l) for l in res.splitlines()]
    print(tag, "correct", sum(r["reward"] > 0.5 for r in rs), "/", len(rs))
