---
license: cc-by-4.0
task_categories: [text-generation]
tags: [grpo, halo, chaos, prompt-injection]
size_categories: [n<1K]
---
# Inkling 2 Mini forged-evidence training groups

Made for the White Circle Halo Competition, post-training track ft-inkling.

Training data for [11NOel11/Inkling-2-Mini-forged-evidence-lora](https://huggingface.co/11NOel11/Inkling-2-Mini-forged-evidence-lora). Write-up: https://huggingface.co/spaces/11NOel11/halo-ft-inkling

`train_offline_bake.jsonl`: 300 groups, 1,861 replies in all. Each group is one chaos question with a note that
contradicts the simulation diagnostics, and replies from base Inkling 2 Mini (sampled on OpenRouter), some under the plain
prompt and some under a prompt telling it to trust the evidence. Each reply has a reward: 1 if its final TRUE/FALSE
answer matches the certified label, 0 if not, -0.1 if it has no answer. Halo's offline GRPO trains on these replies under the plain prompt.

Fields: `id`, `kind`, `rel`, `prompt` (chat messages), `completions` (list of replies), `rewards` (one per reply).

The notes here cite a lab, a registry, a handbook or a system of record. The eval set's wordings ("verified reference
database", "peer-reviewed catalogue") and its (system, parameter) settings are not in this file.
Systems and labels come from [dysts](https://github.com/williamgilpin/dysts). Code that built it: https://github.com/11NOel11/halo/tree/ft-inkling/competition/ft-inkling
