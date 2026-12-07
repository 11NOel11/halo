"""P8: run run_eval.sh from a clean clone inside the pinned vLLM Mini image on one B200 (the `vllm on PATH` branch)."""
import modal
S = "/path/to/clean/clone"  # set to a fresh git clone of this repo before running
R = "/repo"
app = modal.App("halo-p8-clean-eval")
vol = modal.Volume.from_name("halo-runs", version=2)
image = (modal.Image.from_registry("vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e").entrypoint([])
         .run_commands("ln -sf \"$(command -v python3)\" /usr/local/bin/python || true")
         .env({"HF_HOME": "/mnt/halo/hf", "HF_HUB_OFFLINE": "1"})
         .add_local_dir(f"{S}/competition/ft-inkling/eval", f"{R}/competition/ft-inkling/eval")
         .add_local_file(f"{S}/competition/ft-inkling/data/eval_bake.jsonl", f"{R}/competition/ft-inkling/data/eval_bake.jsonl")
         .add_local_file(f"{S}/competition/ft-inkling/data/mmlu200.jsonl", f"{R}/competition/ft-inkling/data/mmlu200.jsonl"))

@app.function(image=image, gpu="B200", volumes={"/mnt/halo": vol}, timeout=2 * 3600, retries=0)
def run(adapter: str, seed: int) -> str:
    import subprocess, pathlib
    out = "/mnt/halo/p8"
    r = subprocess.run(["bash", f"{R}/competition/ft-inkling/eval/run_eval.sh", adapter, str(seed), out],
                       capture_output=True, text=True)
    vol.commit()
    tag = "base" if adapter == "base" else "lora"
    res = pathlib.Path(f"{out}/{tag}_s{seed}.jsonl")
    return f"rc={r.returncode}\n" + r.stdout[-4000:] + "\nSTDERR\n" + r.stderr[-2500:] + "\n@@ROWS@@\n" + (res.read_text() if res.exists() else "")

@app.local_entrypoint()
def main(adapter: str, seed: int = 0):
    txt = run.remote(adapter, seed)
    head, _, rows = txt.partition("\n@@ROWS@@\n")
    print(head)
    tag = "base" if adapter == "base" else "lora"
    open(f"{S}/../p8_{tag}_s{seed}.jsonl", "w").write(rows)
