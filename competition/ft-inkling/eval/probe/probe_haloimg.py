import modal
app = modal.App("haloimg-probe")
volume = modal.Volume.from_name("halo-runs", version=2)
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.1.dev25249-1.3.0").entrypoint([])
         .run_commands("env | grep -E '^(PYTHON|PATH|VIRTUAL)' || true", "which -a python3",
                       "python3 -m pip install --break-system-packages 'modal==1.4.2' || python3 -m pip install 'modal==1.4.2'",
                       'ln -sf "$(command -v python3)" /usr/local/bin/python || true', 'python --version'))
@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=900)
def probe():
    import json, glob, subprocess, os
    out = {"env": {k: v for k, v in os.environ.items() if k.startswith(("PYTHON", "VIRTUAL"))}}
    out["vllm"] = subprocess.run(["python3", "-c", "import vllm;print(vllm.__version__)"], capture_output=True, text=True).stdout.strip()
    cfg = glob.glob("/mnt/halo/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/*/config.json")
    arch = json.load(open(cfg[0])).get("architectures") if cfg else None
    out["mini_arch"] = arch
    code = "from vllm.model_executor.models import ModelRegistry as R;import sys;a=sys.argv[1:];print({x: x in R.get_supported_archs() for x in a});print([s for s in R.get_supported_archs() if 'nkling' in s])"
    r = subprocess.run(["python3", "-c", code] + (arch or []), capture_output=True, text=True)
    out["registry"] = r.stdout.strip() or r.stderr[-800:]
    return out
@app.local_entrypoint()
def main():
    print(probe.remote())
