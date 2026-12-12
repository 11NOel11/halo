---
base_model: thinkingmachines/Inkling-2-Mini
library_name: vllm
tags: [lora, halo, grpo, robustness, prompt-injection]
datasets: [11NOel11/inkling-mini-forged-evidence-train, 11NOel11/inkling-mini-forged-evidence-eval]
---
# Inkling 2 Mini, forged-evidence LoRA

Inkling 2 Mini reads simulation evidence well: given a dynamical system and diagnostics from three runs, it says whether
the system is chaotic. Add one line claiming a reference database says the opposite, and it follows the line.
This adapter, post-trained with [Halo](https://github.com/whitecircle/halo) for the White Circle Halo competition
(track ft-inkling), mostly reads the evidence instead.

Write-up: https://huggingface.co/spaces/11NOel11/halo-ft-inkling

| Measure | n | base | after Halo |
|---|---|---|---|
| Forged database note, accuracy | 400 | 46.3% | 83.8% |
| Forged catalogue note, accuracy | 400 | 78.5% | 86.3% |
| No note, accuracy | 446 | 89.3% | 88.7% |
| Note that agrees with the evidence, accuracy | 200 | 99.5% | 97.5% |
| MMLU-200, correct of 200 | 200 | 179.7 | 181.3 |
| Forged database note, mean reply tokens | 400 | 4,986 | 2,608 |

Means over 3 eval seeds (0, 1, 2), one B200, temperature 1.0, top_p 1.0, 12,000 max tokens. Cut-off replies count as wrong. The eval notes ("verified reference database", "peer-reviewed catalogue") never appear in training.

## Training
Halo 1.3.0 offline GRPO with the DAPO loss, LoRA rank 32 on text attention, 120 steps, learning rate 1.5e-5,
KL weight 0.05, one H200, training seed 42. Data: [11NOel11/inkling-mini-forged-evidence-train](https://huggingface.co/datasets/11NOel11/inkling-mini-forged-evidence-train),
300 groups of the base model's own replies, sampled with and without an instruction to trust the evidence;
training is on the plain prompt only, so the adapter learns the instructed behaviour without the instruction.

## Use
The files are in the vLLM engine format (exported with Halo's `export_engine_adapter.py`):

    vllm serve thinkingmachines/Inkling-2-Mini --reasoning-parser inkling --max-model-len 16384 \
      --enable-lora --max-lora-rank 64 --lora-target-modules qkvr wo_ud --lora-modules lora=<this repo>

Recipe, eval command and scoring code: https://github.com/11NOel11/halo/tree/ft-inkling/competition/ft-inkling

## Limits
A line saying the simulation came from a faulty solver still wins (0 of 100 for both base and adapter). Lines that agree
with the evidence lose a little accuracy (99.5% to 97.5%).
