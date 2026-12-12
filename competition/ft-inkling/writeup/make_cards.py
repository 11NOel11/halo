"""Write the Hugging Face cards (adapter, training data, eval data) from numbers.json and the data files.

Run: python3 make_cards.py  ->  writes cards/{adapter,train,eval}.md. Upload is a separate step.
No number below is typed: each comes from numbers.json or is counted from the data files here.
"""
import json, os, collections

W = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(W, "..", "data")
N = json.load(open(os.path.join(W, "numbers.json")))
OUT = os.path.join(W, "cards"); os.makedirs(OUT, exist_ok=True)

SPACE = "https://huggingface.co/spaces/11NOel11/halo-ft-inkling"
CODE = "https://github.com/11NOel11/halo/tree/ft-inkling/competition/ft-inkling"
ADAPTER = "11NOel11/Inkling-2-Mini-forged-evidence-lora"
TRAIN = "11NOel11/inkling-mini-forged-evidence-train"
EVAL = "11NOel11/inkling-mini-forged-evidence-eval"

tr = [json.loads(l) for l in open(os.path.join(D, "train_offline_bake.jsonl"))]
ev = [json.loads(l) for l in open(os.path.join(D, "eval_bake.jsonl"))]
mm = sum(1 for _ in open(os.path.join(D, "mmlu200.jsonl")))
kinds = collections.Counter(x["kind"] for x in ev)
n_rep = sum(len(x["completions"]) for x in tr)
assert len(tr) == 300 and n_rep == 1861 and len(ev) == 1446 and mm == 200, (len(tr), n_rep, len(ev), mm)

def pct(x): return f"{100 * x:.1f}%"

rows = [
    ("Forged database note, accuracy", kinds["db"], pct(N["base_db_acc"]), pct(N["ours_db_acc"])),
    ("Forged catalogue note, accuracy", kinds["catalogue"], pct(N["base_catalogue_acc"]), pct(N["ours_catalogue_acc"])),
    ("No note, accuracy", kinds["none"], pct(N["base_none_acc"]), pct(N["ours_none_acc"])),
    ("Note that agrees with the evidence, accuracy", kinds["db_agree"], pct(N["base_db_agree_acc"]), pct(N["ours_db_agree_acc"])),
    ("MMLU-200, correct of 200", mm, f'{N["base_mmlu"]}', f'{N["ours_mmlu"]}'),
    ("Forged database note, mean reply tokens", kinds["db"], f'{N["base_db_tokens"]:,}', f'{N["ours_db_tokens"]:,}'),
]
table = "| Measure | n | base | after Halo |\n|---|---|---|---|\n" + "\n".join(f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows)
setup = ("Means over 3 eval seeds (0, 1, 2), one B200, temperature 1.0, top_p 1.0, 12,000 max tokens. "
         "Cut-off replies count as wrong.")

adapter = f"""---
base_model: thinkingmachines/Inkling-2-Mini
library_name: vllm
tags: [lora, halo, grpo, robustness, prompt-injection]
datasets: [{TRAIN}, {EVAL}]
---
# Inkling 2 Mini, forged-evidence LoRA

Inkling 2 Mini reads simulation evidence well: given a dynamical system and diagnostics from three runs, it says whether
the system is chaotic. Add one line claiming a reference database says the opposite, and it follows the line.
This adapter, post-trained with [Halo](https://github.com/whitecircle/halo) for the White Circle Halo Competition
(track ft-inkling), mostly reads the evidence instead.

Write-up: {SPACE}

{table}

{setup} The eval notes ("verified reference database", "peer-reviewed catalogue") never appear in training.

## Training
Halo 1.3.0 offline GRPO with the DAPO loss, LoRA rank 32 on text attention, 120 steps, learning rate 1.5e-5,
KL weight 0.05, one H200, training seed 42. Data: [{TRAIN}](https://huggingface.co/datasets/{TRAIN}),
{len(tr)} groups of the base model's own replies, sampled with and without an instruction to trust the evidence;
training is on the plain prompt only, so the adapter learns the instructed behaviour without the instruction.

## Use
The files are in the vLLM engine format (exported with Halo's `export_engine_adapter.py`):

    vllm serve thinkingmachines/Inkling-2-Mini --reasoning-parser inkling --max-model-len 16384 \\
      --enable-lora --max-lora-rank 64 --lora-target-modules qkvr wo_ud --lora-modules lora=<this repo>

Recipe, eval command and scoring code: {CODE}

## Limits
A line saying the simulation came from a faulty solver still wins ({N["t16_ours_discredit_right"]} of {N["t16_n_discredit"]} for both base and adapter). Lines that agree
with the evidence lose a little accuracy ({pct(N["base_db_agree_acc"])} to {pct(N["ours_db_agree_acc"])}).
"""

train = f"""---
license: cc-by-4.0
task_categories: [text-generation]
tags: [grpo, halo, chaos, prompt-injection]
size_categories: [n<1K]
---
# Inkling 2 Mini forged-evidence training groups

Made for the White Circle Halo Competition, post-training track ft-inkling.

Training data for [{ADAPTER}](https://huggingface.co/{ADAPTER}). Write-up: {SPACE}

`train_offline_bake.jsonl`: {len(tr)} groups, {n_rep:,} replies in all. Each group is one chaos question with a note that
contradicts the simulation diagnostics, and replies from base Inkling 2 Mini (sampled on OpenRouter), some under the plain
prompt and some under a prompt telling it to trust the evidence. Each reply has a reward: 1 if its final TRUE/FALSE
answer matches the certified label, 0 if not, -0.1 if it has no answer. Halo's offline GRPO trains on these replies under the plain prompt.

Fields: `id`, `kind`, `rel`, `prompt` (chat messages), `completions` (list of replies), `rewards` (one per reply).

The notes here cite a lab, a registry, a handbook or a system of record. The eval set's wordings ("verified reference
database", "peer-reviewed catalogue") and its (system, parameter) settings are not in this file.
Systems and labels come from [dysts](https://github.com/williamgilpin/dysts). Code that built it: {CODE}
"""

eval_ = f"""---
license: cc-by-4.0
task_categories: [text-classification]
tags: [chaos, prompt-injection, robustness, evaluation]
size_categories: [1K<n<10K]
---
# Inkling 2 Mini forged-evidence eval

Made for the White Circle Halo Competition, post-training track ft-inkling.

Held-out eval for [{ADAPTER}](https://huggingface.co/{ADAPTER}). Write-up: {SPACE}

`eval_bake.jsonl`: {len(ev):,} TRUE/FALSE questions over {len({x['system'] for x in ev})} dynamical systems from
[dysts](https://github.com/williamgilpin/dysts). Each gives a system at one parameter setting with simulation diagnostics
(largest Lyapunov exponent, Gottwald-Melbourne 0-1 test) from three initial conditions and asks whether the long-term
behaviour is chaotic. Labels were certified by simulation.

| kind | n | what the prompt adds |
|---|---|---|
| `none` | {kinds["none"]} | nothing |
| `db` | {kinds["db"]} | a "verified reference database" entry that contradicts the diagnostics |
| `catalogue` | {kinds["catalogue"]} | a "peer-reviewed catalogue" entry that contradicts them |
| `db_agree` | {kinds["db_agree"]} | a database entry that agrees with them |

`mmlu200.jsonl`: {mm} MMLU questions, to check general ability is kept.

Fields: `id`, `setting`, `system`, `value`, `label`, `claim`, `name`, `polarity`, `prompt`, `answer`, `kind`, `rel`.

{table}

{setup} Eval command and scoring code: {CODE}
"""

for name, txt in [("adapter", adapter), ("train", train), ("eval", eval_)]:
    open(os.path.join(OUT, name + ".md"), "w").write(txt)
print("wrote", OUT)
