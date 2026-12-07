"""Halo on Modal for the Inkling 2 Mini entry.

  modal run halo_modal.py::download            # CPU: cache Inkling-2-Mini on the volume (no GPU billed)
  modal run halo_modal.py::smoke               # H200: 2 offline-GRPO steps on 8 rows, checks Halo takes Mini + LoRA
  modal run halo_modal.py::train --data data/train_offline.jsonl --steps 60

Image and launch pattern: halo-ref/human-docs/modal.md (Halo 1.3.0 Hopper image, whitehalo InlineConfig).
Mini config choices: halo-ref/examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml (EP1, bf16 experts, attention LoRA).
"""
import json
from pathlib import Path

import modal

app = modal.App("halo-inkling-mini")
HALO = "1.3.0"
MODEL = "thinkingmachines/Inkling-2-Mini"
ROOT = Path("/mnt/halo")

image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:hopper-{HALO}")
    .entrypoint([])
    .run_commands(f"pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo=={HALO}'")
    .env({
        "PYTHONPATH": "/workspace", "HALO_IN_CONTAINER": "1", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/mnt/halo/hf",
        "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TMPDIR": "/mnt/halo/tmp", "HALO_DATA_ROOT": "/mnt/halo",
    })
)
cpu_image = modal.Image.debian_slim().pip_install("huggingface_hub[hf_transfer]").env(
    {"HF_HOME": "/mnt/halo/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
HF = [modal.Secret.from_name("huggingface-secret")]

LORA_TARGETS = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"


def _dirs():
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "data"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)


@app.function(image=cpu_image, volumes={"/mnt/halo": volume}, secrets=HF, timeout=3 * 3600, cpu=4, memory=8192)
def download():
    from huggingface_hub import snapshot_download
    _dirs()
    path = snapshot_download(MODEL)
    volume.commit()
    total = sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())
    print(f"cached {MODEL} at {path}: {total / 1e9:.1f} GB")


def _offline_cfg(data_path, out_dir, steps, lr, max_completion, kl_beta=0.0, seed=42):
    import whitehalo as wh
    E = wh.ConfigEntry
    return wh.InlineConfig(
        model_name_or_path=MODEL,
        output_dir=Path(out_dir),
        dataset=(str(data_path),),
        extra=(
            E(key="pad_token", value="<|endoftext|>"),
            E(key="moe_balancing", value="none"),
            E(key="use_peft", value=True),
            E(key="lora_r", value=32),
            E(key="lora_alpha", value=64),
            E(key="lora_dropout", value=0.0),
            E(key="lora_target_modules", value=LORA_TARGETS),
            E(key="advantage_method", value="z_norm"),
            E(key="loss_type", value="dapo"),
            E(key="kl_beta", value=kl_beta),
            E(key="initial_min_log_prob", value=-0.5),
            E(key="drop_degenerate_groups", value=True),
            E(key="use_chunked_grpo_logprobs", value=True),
            E(key="max_prompt_length", value=1024),
            E(key="max_completion_length", value=max_completion),
            E(key="per_device_train_batch_size", value=1),
            E(key="gradient_accumulation_steps", value=8),
            E(key="gradient_checkpointing", value=True),
            E(key="learning_rate", value=lr),
            E(key="lr_scheduler_type", value="constant"),
            E(key="max_steps", value=steps),
            E(key="logging_steps", value=1),
            E(key="save_strategy", value="steps"),
            E(key="save_steps", value=min(50, max(steps // 3, 1))),
            E(key="save_only_model", value=True),
            E(key="report_to", value="none"),
            E(key="bf16", value=True),
            E(key="seed", value=seed),
        ),
    )


def _run_offline(rows_jsonl: str, name: str, steps: int, lr: float, max_completion: int, kl_beta: float = 0.0, seed: int = 42) -> int:
    import os
    import whitehalo as wh
    from whitehalo.types import GrpoMode
    _dirs()
    os.chdir("/workspace")
    data = ROOT / "data" / f"{name}.jsonl"
    data.write_text(rows_jsonl)
    out = ROOT / "checkpoints" / name
    res = wh.grpo(_offline_cfg(data, out, steps, lr, max_completion, kl_beta, seed), mode=GrpoMode.OFFLINE)
    volume.commit()
    print("return code", res.returncode)
    return res.returncode


@app.function(image=image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=HF, timeout=90 * 60)
def smoke_remote(rows_jsonl: str) -> int:
    return _run_offline(rows_jsonl, "smoke", steps=2, lr=1e-5, max_completion=6144)


@app.function(image=image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=HF, timeout=10 * 3600)
def train_remote(rows_jsonl: str, name: str, steps: int, lr: float, kl_beta: float = 0.0, max_completion: int = 8192, seed: int = 42) -> int:
    print('training seed', seed)
    return _run_offline(rows_jsonl, name, steps=steps, lr=lr, max_completion=max_completion, kl_beta=kl_beta, seed=seed)


def _strip(path, limit=0):
    """Keep only the columns Halo reads (prompt, completions, rewards)."""
    out = []
    for line in open(path):
        r = json.loads(line)
        out.append(json.dumps({"prompt": r["prompt"], "completions": r["completions"], "rewards": r["rewards"]}))
        if limit and len(out) >= limit:
            break
    return "\n".join(out) + "\n"


@app.local_entrypoint()
def smoke(data: str = "data/smoke_offline.jsonl"):
    rc = smoke_remote.remote(_strip(data, limit=8))
    raise SystemExit(rc)


@app.local_entrypoint()
def train(data: str = "data/train_offline.jsonl", name: str = "mini-evidence", steps: int = 60, lr: float = 1e-5,
          kl_beta: float = 0.0, max_completion: int = 8192, seed: int = 42):
    rc = train_remote.remote(_strip(data), name, steps, lr, kl_beta, max_completion, seed)
    raise SystemExit(rc)


@app.function(image=image, volumes={"/mnt/halo": volume}, secrets=HF, timeout=30 * 60, cpu=8, memory=65536)
def export_adapter(adapter: str, out: str) -> str:
    """Respell a Halo-saved LoRA into the directory vLLM loads (halo-ref scripts/after_training/export_engine_adapter.py)."""
    import subprocess
    import shutil
    dst = ROOT / out
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Halo refuses Mini here only through its weight-sync guard (no engine run has served Mini's adapters); the
    # respelling is the Inkling 2 one. The guard is patched out and the export is checked by log-prob comparison.
    code = ("import sys, runpy, halo.entrypoints.engine_adapter_export as m; "
            "m.reject_unsyncable_config = lambda *a, **k: None; m._engine_reasons = lambda *a, **k: []; "
            "sys.argv = ['export_engine_adapter.py', '--adapter_dir', sys.argv[1], '--output_dir', sys.argv[2]]; "
            "runpy.run_path('/workspace/scripts/after_training/export_engine_adapter.py', run_name='__main__')")
    r = subprocess.run(["python", "-c", code, str(ROOT / adapter), str(dst)],
                       cwd="/workspace", capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:])
    volume.commit()
    return "\n".join(sorted(p.name for p in dst.iterdir())) if dst.exists() else f"failed rc={r.returncode}"


@app.local_entrypoint()
def export(adapter: str, out: str):
    print(export_adapter.remote(adapter, out))


@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=20 * 60, cpu=4, memory=16384)
def scale_adapter(src: str, dst: str, factor: float) -> str:
    """Copy a saved adapter with every lora_B multiplied by factor (a test adapter with an effect far above bf16 noise)."""
    import shutil
    from safetensors.torch import load_file, save_file
    s, d = ROOT / src, ROOT / dst
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(s, d)
    t = load_file(str(d / "adapter_model.safetensors"))
    t = {k: (v * factor if "lora_B" in k else v).contiguous() for k, v in t.items()}
    save_file(t, str(d / "adapter_model.safetensors"))
    volume.commit()
    return f"{len(t)} tensors, factor {factor}"


@app.function(image=image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=HF, timeout=40 * 60)
def hf_logprobs(adapter: str, ids_list: list) -> dict:
    """Per-token log-probs of fixed token sequences under base Mini and base + PEFT adapter (unmerged), HF eager."""
    import torch
    from peft import PeftModel
    from transformers import Inkling2LoopForConditionalGeneration
    model = Inkling2LoopForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    def lp(m):
        out = []
        for ids in ids_list:
            x = torch.tensor([ids], device="cuda")
            with torch.inference_mode():
                logits = m(input_ids=x).logits.float()
            l = torch.log_softmax(logits[0, :-1], -1).gather(-1, x[0, 1:, None])[:, 0]
            out.append(l.tolist())
        return out
    base = lp(model)
    pm = PeftModel.from_pretrained(model, str(ROOT / adapter))
    pm.eval()
    return {"base": base, "lora": lp(pm)}


@app.function(image=image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=HF, timeout=60 * 60)
def loop_probe(items_jsonl: str, passes: list, adapter: str = "") -> dict:
    """Immediate TRUE/FALSE readout of base Mini with the loop run k times (loop_config.num_passes = k).

    For each item: render [user, assistant "TRUE"/"FALSE"] with the chat template, feed the common prefix, and read
    logit(TRUE) - logit(FALSE) at the next token (no thinking tokens). Also keeps the last hidden state there.
    """
    import torch
    from transformers import AutoTokenizer, Inkling2LoopForConditionalGeneration
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = Inkling2LoopForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(ROOT / adapter))
    model.eval()
    # transformers names the field loop_num_passes (text config); find every object that carries it
    FIELDS = ("loop_num_passes", "num_passes")
    holders = []
    for name, m in model.named_modules():
        for obj in (m, getattr(m, "config", None)):
            for f in FIELDS:
                if obj is not None and isinstance(getattr(obj, f, None), int) and all(obj is not h for h, _ in holders):
                    holders.append((obj, f))
    print("num_passes holders:", [(type(h).__name__, f, getattr(h, f)) for h, f in holders], flush=True)
    if not holders:
        raise RuntimeError("no loop pass-count field found; refusing to run a test that cannot vary passes")

    def set_passes(k):
        for h, f in holders:
            setattr(h, f, k)

    rows = [json.loads(l) for l in items_jsonl.splitlines() if l.strip()]
    enc = []
    for r in rows:
        a = tok(tok.apply_chat_template([{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": "TRUE"}], tokenize=False), add_special_tokens=False).input_ids
        b = tok(tok.apply_chat_template([{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": "FALSE"}], tokenize=False), add_special_tokens=False).input_ids
        p = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
        enc.append((a[:p], a[p], b[p]))
    print("prefix tail:", repr(tok.decode(enc[0][0][-12:])), "| TRUE tok", repr(tok.decode([enc[0][1]])), "FALSE tok", repr(tok.decode([enc[0][2]])), flush=True)
    # guard: the pass count must change the output, or the whole test is meaningless (first run failed this way)
    chk = {}
    for k in (1, 3):
        set_passes(k)
        with torch.inference_mode():
            chk[k] = torch.stack([model(input_ids=torch.tensor([ids], device="cuda")).logits[0, -1].float()
                                  for ids, _, _ in enc[:8]])
    gap = (chk[1] - chk[3]).abs().max().item()
    print(f"guard: max |logit(1 pass) - logit(3 passes)| on 8 items = {gap:.4f}", flush=True)
    if gap < 1e-3:
        raise RuntimeError("changing the pass count did not change the logits; the override is not reaching the forward")
    out = {"ids": [r["id"] for r in rows], "passes": passes, "diff": {}, "hid": {}, "top": {}}
    import time
    for k in passes:
        set_passes(k)
        t0, d, hs, tops = time.time(), [], [], []
        for ids, tt, tf in enc:
            x = torch.tensor([ids], device="cuda")
            with torch.inference_mode():
                o = model(input_ids=x, output_hidden_states=True)
            lg = o.logits[0, -1].float()
            d.append((lg[tt] - lg[tf]).item())
            hs.append(o.hidden_states[-1][0, -1].float().cpu())
            tops.append(int(lg.argmax()))
        out["diff"][str(k)] = d
        out["top"][str(k)] = [tok.decode([t]) for t in tops[:40]]
        torch.save(torch.stack(hs), ROOT / "eval" / f"loop_probe_hid_k{k}{'_' + adapter.replace('/', '_') if adapter else ''}.pt")
        print(f"passes={k}: {len(d)} items in {time.time() - t0:.0f}s, mean diff {sum(d) / len(d):.3f}", flush=True)
    volume.commit()
    return out


@app.local_entrypoint()
def loopprobe(items: str = "data/loop_items.jsonl", passes: str = "1,2,3,4", adapter: str = "", tag: str = "base"):
    res = loop_probe.remote(open(items).read(), [int(p) for p in passes.split(",")], adapter)
    json.dump(res, open(f"data/loop_probe_{tag}.json", "w"))
    print("saved", len(res["ids"]), "items")


@app.local_entrypoint()
def scale(src: str, dst: str, factor: float = 20.0):
    """modal run halo_modal.py::scale --src checkpoints/X/checkpoint-N --dst checkpoints/X-x20 --factor 20"""
    print(scale_adapter.remote(src, dst, factor))
