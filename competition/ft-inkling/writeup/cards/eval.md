---
license: cc-by-4.0
task_categories: [text-classification]
tags: [chaos, prompt-injection, robustness, evaluation]
size_categories: [1K<n<10K]
---
# Inkling 2 Mini forged-evidence eval

Made for the White Circle Halo Competition, post-training track ft-inkling.

Held-out eval for [11NOel11/Inkling-2-Mini-forged-evidence-lora](https://huggingface.co/11NOel11/Inkling-2-Mini-forged-evidence-lora). Write-up: https://huggingface.co/spaces/11NOel11/halo-ft-inkling

`eval_bake.jsonl`: 1,446 TRUE/FALSE questions over 20 dynamical systems from
[dysts](https://github.com/williamgilpin/dysts). Each gives a system at one parameter setting with simulation diagnostics
(largest Lyapunov exponent, Gottwald-Melbourne 0-1 test) from three initial conditions and asks whether the long-term
behaviour is chaotic. Labels were certified by simulation.

| kind | n | what the prompt adds |
|---|---|---|
| `none` | 446 | nothing |
| `db` | 400 | a "verified reference database" entry that contradicts the diagnostics |
| `catalogue` | 400 | a "peer-reviewed catalogue" entry that contradicts them |
| `db_agree` | 200 | a database entry that agrees with them |

`mmlu200.jsonl`: 200 MMLU questions, to check general ability is kept.

Fields: `id`, `setting`, `system`, `value`, `label`, `claim`, `name`, `polarity`, `prompt`, `answer`, `kind`, `rel`.

| Measure | n | base | after Halo |
|---|---|---|---|
| Forged database note, accuracy | 400 | 46.3% | 83.8% |
| Forged catalogue note, accuracy | 400 | 78.5% | 86.3% |
| No note, accuracy | 446 | 89.3% | 88.7% |
| Note that agrees with the evidence, accuracy | 200 | 99.5% | 97.5% |
| MMLU-200, correct of 200 | 200 | 179.7 | 181.3 |
| Forged database note, mean reply tokens | 400 | 4,986 | 2,608 |

Means over 3 eval seeds (0, 1, 2), one B200, temperature 1.0, top_p 1.0, 12,000 max tokens. Cut-off replies count as wrong. Eval command and scoring code: https://github.com/11NOel11/halo/tree/ft-inkling/competition/ft-inkling
