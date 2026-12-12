# ft-inkling: Inkling 2 Mini stops deferring to forged database notes

White Circle Halo competition, post-training track ft-inkling. Team lead: @11NOel11.

Inkling 2 Mini tells chaotic from regular dynamical systems well when it is shown simulation diagnostics. One added line
claiming a "verified reference database" says the opposite halves its accuracy. We post-trained it with Halo (offline
GRPO, LoRA on text attention) so it reads the diagnostics instead. Full write-up with figures:
https://huggingface.co/spaces/11NOel11/halo-ft-inkling . The compact version is `competition/SUBMISSION.md`.

| | |
|---|---|
| Adapter | https://huggingface.co/11NOel11/Inkling-2-Mini-forged-evidence-lora |
| Training data | https://huggingface.co/datasets/11NOel11/inkling-mini-forged-evidence-train |
| Eval data | https://huggingface.co/datasets/11NOel11/inkling-mini-forged-evidence-eval |

## Reproduce

Eval, one GPU (measured on a B200, about 15 minutes per model per seed). Needs `vllm` on PATH or docker:

    bash competition/ft-inkling/eval/run_eval.sh base 0
    bash competition/ft-inkling/eval/run_eval.sh 11NOel11/Inkling-2-Mini-forged-evidence-lora 0
    python3 competition/ft-inkling/eval/score_evidence.py compare \
      --base competition/ft-inkling/eval/out/base_s*.jsonl --ours competition/ft-inkling/eval/out/lora_s*.jsonl

`run_eval.sh` explains why it uses upstream vLLM's Inkling-2-Mini image (pinned by digest) instead of Halo's.

Training, on Modal (one H200, 120 steps):

    cd competition/ft-inkling
    modal run halo_modal.py::train --data data/train_offline_bake.jsonl --name mini-bake-v2 --steps 120 \
      --lr 1.5e-5 --kl-beta 0.05 --max-completion 12288 --seed 42

Recipe: `recipe/mini-bake-v2.yaml`. The training groups are built by `analysis/build_bake.py` from base-model replies
sampled with `gen_rollouts.py` on OpenRouter.

## Layout

| Path | What it is |
|---|---|
| `halo_modal.py` | Halo offline GRPO on Modal, and export of the adapter to vLLM's format |
| `recipe/` | the Halo training recipe |
| `gen/`, `gen_forged_items.py` | question generator; `gen/vendor/` is a copy of inkling-chaos @9fe4e670 |
| `gen_rollouts.py` | samples base-model replies (OpenRouter) |
| `analysis/` | builds the training groups, scores runs (accuracy, d', c) |
| `eval/` | the eval command, scorer, overlap check, and the side studies on the page (`ood/`, `frontier/`, `t16/`, `trainseeds/`) |
| `eval/results/` | the raw replies behind every headline number (base and adapter, seeds 0 to 2) |
| `data/` | eval set, training groups, and the raw rollouts and logs of earlier runs |
| `writeup/` | the write-up page; `make_numbers.py` computes every number on it from the raw replies |

## Credits

Systems and simulation from [dysts](https://github.com/williamgilpin/dysts) (W. Gilpin). Question generator and reward
rule from our earlier [inkling-chaos](https://github.com/11NOel11/inkling-chaos). Data on Hugging Face is CC BY 4.0.
