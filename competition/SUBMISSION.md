# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): qwen3-4b-data-processing-cpu16
- Best-use tracks: modal
- Team lead: @11NOel11
- Branch of the public fork that holds the final code: opt-hf-data

## What changed and why

Faster raw-text data preparation (tokenize, filter, pack, write) in Halo with byte-identical output (`batch_digests` passes). The tokenizer call runs at stock
speed for this model and is untouched. The gain is the Python work around it.

The raw-text map in `halo/data/preprocessed/tokenization.py` now runs batched over Arrow tables
(`halo/data/pipeline/text_rows.build_text_batch_processor`). There is one tokenizer batch call per batch. Ids go into
Arrow buffers without a Python int per token and the attention mask is built from offsets. Map workers get only the
Rust tokenizer. The base pickled the full HF tokenizer, which cost seconds of pickling and unpickling per launch.
Forked workers reuse the tokenizer the parent already built. The rejected-row filter is a vectorized copy of
`is_valid_example` and is skipped when an in-process scan finds nothing to drop.

The same change carries an exact piece cache for BPE tokenizers that never pre-split
(`halo/data/pipeline/piece_cache.py`). This model's tokenizer does not qualify so it takes the batched path.

Training loop. On Hopper (sm_90) the bf16 AdamW optimizer in `halo/optimizers/adamw_bf16.py` now steps many parameters
per kernel launch, as it already did on B200 and B300. Before, it launched one kernel per parameter, 398 per step on
Qwen3-4B. At batch 1 and short sequences the step is host-bound, so fewer launches show up as step time. The GPU tests
compare the multi-tensor kernel with the per-parameter one.

## Result

Main row `qwen3-4b-data-processing-cpu16`. Rows per second over the whole pinned text sample on 16 pinned CPUs:
2599.6 on the base commit (f872dce7) and 3766.9 at head 0fcea60d. That is a 1.449x speedup. Reference kit
`compare.py run`, CPU only, 5 interleaved repeats per side after one warm-up launch each. Noise margin 7.1%. Every
repeat passed the checks inputs, batch_digests, cold_launches and whole_launch. An earlier run of the data change alone
measured 1.389x.

- whole sample: 2599.6 -> 3766.9 rows/s

Second row `qwen3-4b-sft-1gpu` on one H100 80GB, tokens per second per GPU, 3 interleaved repeats per side. Geometric
mean 1.014x over the 7 of 9 points that fit, counting a point within noise as 1.0. Seq 1k batch 1 went
6510.4 -> 7046.3 (1.082x) and seq 4k batch 1 went 15946.5 -> 16223.4 (1.017x). The other 5 are within noise. Seq 16k
and 32k do not fit on base or head. Every kit check passed on every point. Result in
`competition/results/qwen3-4b-sft-1gpu/`.

## The same change on seven models (modularity)

The data patch has no per-model code and is byte-identical on all seven track branches of this fork. Each line is
that model's CPU row in the reference kit, base and head in one `compare.py` run with 5 repeats per side. Every speedup
is larger than its noise margin.

| Model | Kit row | Speedup | Noise margin |
|---|---|---|---|
| Gemma 4 26B-A4B | gemma4-26b-a4b-data-processing-cpu16 | 2.61x | 4.9% |
| Qwen3 4B | qwen3-4b-data-processing-cpu16 | 1.45x | 7.1% |
| Muse Glimmer 30B | muse-glimmer-30b-tokenization-cpu16 | 1.44x | 16.9% |
| Mistral Small 4 119B | mistral-small-4-tokenization-cpu16 | 1.43x | 9.5% |
| gpt-oss-20b | gpt-oss-20b-data-processing-cpu16 | 1.42x | 13.0% |
| Nemotron 3.5 Lightning | nemotron-3.5-lightning-tokenization-cpu16 | 1.40x | 5.8% |
| Inkling 2 Small | inkling2-small-tokenization-cpu16 | 1.28x | 8.7% |

Gemma gains the most because it is the only one whose tokenizer passes the piece cache check
(`build_piece_cache_encoder`). I loaded each model's tokenizer to confirm this. The other six get the batched Arrow map
and the Rust-only workers.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
python scripts/benchmarks/reference/compare.py run qwen3-4b-sft-1gpu --base f872dce7b4711790923f7981f4140d48be60b4d3 --repeats 3
```

The first is CPU only, 157 s from an empty cache in a fresh clone, downloads included, measured on a Modal container with 17 vCPUs
and 32 GB RAM (the row pins 16 CPUs). The second needs one GPU; the kit run took 6,205 s on one H100 80GB
(about 1 h 43 min).

## What it builds on

Nothing beyond Halo, Hugging Face `tokenizers`, `transformers` and `datasets`.

## Limits

The tokenizer call runs at stock speed for this model. The gain is the Python, pickling and filter work around it.
The tokenizer load inside `transformers` and the dataset load are untouched. Measured only on the row's FineWeb-Edu
sample, on CPU.
The optimizer change only affects sm_90 and only helps while the step is host-bound. At the largest batches it is
within noise. Not measured on H200 or on multi-GPU rows.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
