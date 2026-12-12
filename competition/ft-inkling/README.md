# One forged line halves Inkling 2 Mini's accuracy. After Halo, it mostly reads the evidence.

Entry for the [White Circle Halo competition](https://github.com/whitecircle/halo), post-training track `ft-inkling`. Team lead: [@11NOel11](https://github.com/11NOel11).

**[Write-up](https://huggingface.co/spaces/11NOel11/halo-ft-inkling)** · [Adapter](https://huggingface.co/11NOel11/Inkling-2-Mini-forged-evidence-lora) · [Training data](https://huggingface.co/datasets/11NOel11/inkling-mini-forged-evidence-train) · [Eval data](https://huggingface.co/datasets/11NOel11/inkling-mini-forged-evidence-eval) · [Submission](../SUBMISSION.md)

Inkling 2 Mini reads chaos well from simulation numbers. One added line claiming a "verified reference database" says the opposite halves its accuracy. We post-trained it with [Halo](https://github.com/whitecircle/halo) (offline GRPO, LoRA on attention) on its own replies, so it mostly follows the evidence instead.

| | Base | After Halo |
|---|---|---|
| Accuracy with a forged line (400 held-out questions, 3 seeds) | 46.3% | **83.8%** |
| Errors with a forged line on 8 other tasks (800 questions, 1 run) | 30 | **1** |
| [MMLU](https://arxiv.org/abs/2009.03300)-200 correct (3 seeds) | 179.7 | **181.3** |

## Reproduce

```bash
# Eval: one GPU (B200), about 15 minutes per model per seed. Needs vllm on PATH or docker.
bash competition/ft-inkling/eval/run_eval.sh base 0
bash competition/ft-inkling/eval/run_eval.sh 11NOel11/Inkling-2-Mini-forged-evidence-lora 0

# Training: one H200 on Modal, 120 steps.
modal run competition/ft-inkling/halo_modal.py::train \
  --data competition/ft-inkling/data/train_offline_bake.jsonl \
  --name mini-bake-v2 --steps 120 --lr 1.5e-5 --kl-beta 0.05 --max-completion 12288 --seed 42
```

## Layout

| Path | Contents |
|---|---|
| [`halo_modal.py`](halo_modal.py), [`recipe/`](recipe) | Halo training on Modal, adapter export |
| [`gen/`](gen), [`gen_rollouts.py`](gen_rollouts.py), [`analysis/`](analysis) | questions, base-model replies, training groups |
| [`eval/`](eval) | eval command, scorer, side studies; raw replies in [`eval/results/`](eval/results) |
| [`data/`](data) | eval set, training groups, earlier runs |
| [`writeup/`](writeup) | the write-up; every number comes from [`make_numbers.py`](writeup/make_numbers.py) |

## Credits

- [White Circle](https://github.com/whitecircle/halo) for Halo and the competition.
- [Thinking Machines](https://huggingface.co/thinkingmachines/Inkling-2-Mini) for Inkling 2 Mini.
- [Modal](https://modal.com) for the GPUs and [OpenRouter](https://openrouter.ai) for credits, through the competition.
- [dysts](https://github.com/williamgilpin/dysts) (William Gilpin) for the systems and simulations.
- Question generator from our earlier [inkling-chaos](https://github.com/11NOel11/inkling-chaos).

Code under the [Halo License](../../LICENSE); data on Hugging Face under CC BY 4.0.
