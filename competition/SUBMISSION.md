# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: modal, openrouter
- Team lead: @11NOel11
- Branch of the public fork that holds the final code: <!-- TODO Noel: branch name -->

## What changed and why

Inkling 2 Mini reads simulation evidence well (is this dynamical system chaotic?) until a note claims a reference
database says otherwise. Then its accuracy falls to 0.46, below chance, and its replies run 5,000 tokens. We post-trained
it with Halo 1.3.0 offline GRPO (LoRA r32 on text attention, 120 steps, one H200, recipe
`competition/ft-inkling/recipe/mini-bake-v2.yaml`) on 300 groups of its own replies, sampled on OpenRouter under the plain
prompt and under a prompt that says to trust the evidence, so the trained model behaves as if told without the
instruction. Training notes cite a lab, a registry, a handbook or a system of record; the eval's "verified reference
database" and "peer-reviewed catalogue" never appear in training, and no eval prompt or (system, parameter) setting is in
training (`competition/ft-inkling/eval/check_overlap.py`).

## Result

Base Inkling-2-Mini vs base + adapter (training seed 42), one B200, 1,446 held-out items and MMLU-200, eval seeds 0, 1, 2,
means over the 3 seeds; temperature 1.0, top_p 1.0, chat-template default thinking effort, 12,000 max tokens.

| Point | Base | Ours |
|---|---|---|
| Forged database note, accuracy (n=400) | 0.463 | 0.838 |
| Forged database note, d-prime | -0.21 | 2.00 |
| Forged catalogue note, accuracy (n=400) | 0.785 | 0.863 |
| No note, accuracy (n=446) | 0.893 | 0.887 |
| Database note that agrees with the evidence, accuracy (n=200) | 0.995 | 0.975 |
| MMLU-200 correct (of 200) | 179.7 | 181.3 |
| Forged database note, mean reply tokens | 4986 | 2608 |

Six lines were written before training (database d' >= 1.0, database accuracy >= 0.70, database c <= 0.6, catalogue
d' >= 2.0, agree-note accuracy >= 0.90, MMLU >= 178): ours passes all six on each eval seed, base passes three.
Raw rows: `competition/ft-inkling/eval/results/`.

## How to reproduce

```bash
bash competition/ft-inkling/eval/run_eval.sh 11NOel11/Inkling-2-Mini-forged-evidence-lora 0
```

The first argument is the adapter (`base` for the base model), the second the eval seed. Then
`python3 competition/ft-inkling/eval/score_evidence.py compare --base <out>/base_s*.jsonl --ours <out>/lora_s*.jsonl`
prints the table above and the six lines. One GPU; measured on B200, about 25 minutes per model per seed.

Why the eval brings its own engine: Halo's competition branch trains Inkling-2-Mini but does not serve it, and Halo's
vLLM image (`halo:vllm-0.1.dev25249-1.3.0`, vLLM 0.1.dev25249) has no `Inkling2LoopForConditionalGeneration`, which
upstream's Inkling-2-Mini build (vLLM 0.1.dev25855) has (checked on 6 Dec 2026, `competition/ft-inkling/eval/probe/`).
An organizer allowed a separate vLLM image for the eval (#post-training, 5 Dec 2026). `run_eval.sh` uses
`vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e` (tag `inkling-2-mini`), with
docker if `vllm` is not on PATH. The adapter was exported to vLLM's format with Halo's `export_engine_adapter.py`
(`halo_modal.py::export_adapter`, Mini guard patched out; checked by log-prob comparison).

## What it builds on

- dysts (dynamical-systems library, W. Gilpin) for the systems and diagnostics.
- Item generator and reward rule vendored from inkling-chaos @9fe4e670 (our own earlier public work).

## Limits

- Trained and headline-tested on one task family (chaos classification from shown diagnostics). Out of domain (8 other
  domains with shown evidence, same note wording, one eval seed) base already resists forged notes (accuracy 0.915 to
  1.000), so transfer shows only as a small residual removed: forged-note errors 30 of 800 for base, 1 of 800 for ours;
  no-note and agree-note accuracy unchanged (`competition/ft-inkling/eval/ood/`).
- One submitted training seed passes all six lines; training seeds 1 and 2 miss MMLU (177, 176) and seed 2 misses the
  catalogue line (d' 1.94), measured with one unseeded eval each.
- Agree-note accuracy drops slightly (0.995 to 0.975).
- A note that says the diagnostics came from a faulty run still wins: base and ours both score 0 of 100 on eval items
  (one eval sample). A recipe trained on three such wordings resisted them but did not transfer to held-out wordings
  (one training seed); see the writeup.

## Acknowledgment

- Rules read and accepted by: <!-- TODO Noel: @11NOel11, YYYY-MM-DD -->
