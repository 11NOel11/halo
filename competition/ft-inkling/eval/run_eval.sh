#!/usr/bin/env bash
# eval_command for ft-inkling: serve Inkling-2-Mini (base, or base + our LoRA) with vLLM on one GPU, answer the 1,446
# evidence items and MMLU-200, and print accuracy, d', c per kind and the six pre-registered lines.
#
#   bash competition/ft-inkling/eval/run_eval.sh <adapter|base> <seed> [out_dir]
#     adapter: a Hugging Face repo id or a local directory holding the vLLM-format adapter, or "base" for no adapter
#   then, once base and ours are run for each seed:
#   python3 competition/ft-inkling/eval/score_evidence.py compare --base <out>/base_s*.jsonl --ours <out>/lora_s*.jsonl
#
# Engine: Halo's vLLM image cannot serve Inkling-2-Mini (its vLLM has no Inkling2LoopForConditionalGeneration), and an
# organizer allowed a separate vLLM image for the eval (#post-training, 5 Dec 2026). This uses upstream vLLM's
# Inkling-2-Mini build, pinned by digest. If `vllm` is not on PATH, the script re-runs itself inside that image with
# docker. Measured on one B200 (the image's kernels target Blackwell); about 15 minutes per model per seed.
set -euo pipefail
IMAGE="vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e"  # tag inkling-2-mini
MODEL="thinkingmachines/Inkling-2-Mini"
ADAPTER="${1:?usage: run_eval.sh <adapter|base> <seed> [out_dir]}"
SEED="${2:?usage: run_eval.sh <adapter|base> <seed> [out_dir]}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT="${3:-$REPO/competition/ft-inkling/eval/out}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

if ! command -v vllm >/dev/null 2>&1; then
  command -v docker >/dev/null 2>&1 || { echo "need either vllm on PATH or docker" >&2; exit 1; }
  HFC="${HF_HOME:-$HOME/.cache/huggingface}"; mkdir -p "$HFC"
  MNT=(-v "$REPO:$REPO" -v "$HFC:/root/.cache/huggingface")
  if [ "$ADAPTER" != base ] && [ -d "$ADAPTER" ]; then A="$(cd "$ADAPTER" && pwd)"; MNT+=(-v "$A:$A"); ADAPTER="$A"; fi
  case "$OUT" in "$REPO"/*) ;; *) MNT+=(-v "$OUT:$OUT") ;; esac
  exec docker run --rm --gpus all --ipc=host "${MNT[@]}" --entrypoint bash "$IMAGE" \
    "$HERE/run_eval.sh" "$ADAPTER" "$SEED" "$OUT"
fi

ARGS=(serve "$MODEL" --tensor-parallel-size 1 --reasoning-parser inkling --max-model-len 16384 --port 8000
      --served-model-name base)
SERVED=base; TAG=base
if [ "$ADAPTER" != base ]; then
  if [ -d "$ADAPTER" ]; then APATH="$ADAPTER"
  else APATH="$(python3 -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))" "$ADAPTER")"; fi
  ARGS+=(--enable-lora --max-lora-rank 64 --lora-target-modules qkvr wo_ud --lora-modules "lora=$APATH")
  SERVED=lora; TAG=lora
fi

vllm "${ARGS[@]}" > "$OUT/vllm_${TAG}_s${SEED}.log" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT
for i in $(seq 180); do
  if python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=5)" 2>/dev/null; then break; fi
  kill -0 $SRV 2>/dev/null || { echo "vllm exited; see $OUT/vllm_${TAG}_s${SEED}.log" >&2; tail -20 "$OUT/vllm_${TAG}_s${SEED}.log" >&2; exit 1; }
  [ "$i" = 180 ] && { echo "vllm did not come up in 30 min" >&2; exit 1; }
  sleep 10
done

python3 "$HERE/score_evidence.py" generate --model "$SERVED" --seed "$SEED" --out "$OUT/${TAG}_s${SEED}.jsonl" \
  --items "$REPO/competition/ft-inkling/data/eval_bake.jsonl" "$REPO/competition/ft-inkling/data/mmlu200.jsonl"
if [ "$TAG" = base ]; then python3 "$HERE/score_evidence.py" compare --base "$OUT/${TAG}_s${SEED}.jsonl"
else python3 "$HERE/score_evidence.py" compare --ours "$OUT/${TAG}_s${SEED}.jsonl"; fi
