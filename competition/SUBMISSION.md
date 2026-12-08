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

Faster raw-text data preparation (tokenize, filter, pack, write) in Halo, with byte-identical output (batch_digests passes). The raw-text map in halo/data/preprocessed/tokenization.py now runs batched over Arrow tables (halo/data/pipeline/text_rows.build_text_batch_processor): one tokenizer batch call per batch, ids written into Arrow buffers without a Python int per token, the attention mask built from offsets. Map workers receive only the Rust tokenizer instead of the pickled HF tokenizer (seconds of pickling and unpickling per launch), and forked workers reuse the parent's built tokenizer. The rejected-row filter is a vectorized twin of is_valid_example and is skipped when an in-process scan finds nothing to drop. An exact piece cache for BPE tokenizers that never pre-split (halo/data/pipeline/piece_cache.py) is in the same change; this model's tokenizer does not qualify, so it takes the batched path.

Training loop: on Hopper (sm_90) the bf16 AdamW optimizer in `halo/optimizers/adamw_bf16.py` now steps many parameters per
kernel launch, as it already did on B200 and B300, instead of one launch per parameter (398 per step on Qwen3-4B). At
batch 1 and short sequences the step is host-bound, so fewer launches show up as step time. The GPU tests compare the
multi-tensor kernel with the per-parameter one.


## Result

Main row `qwen3-4b-data-processing-cpu16`, rows per second over the whole pinned text sample, on 16 pinned CPUs: 2599.6
rows/s on the base commit (f872dce7), 3766.9 rows/s at head 0fcea60d, a 1.449x speedup. Reference kit `compare.py run`, CPU
only, 5 interleaved repeats per side after one warm-up launch each, noise margin 7.1%. Checks passed on every repeat: inputs,
batch_digests, cold_launches, whole_launch. An earlier run of the data change alone measured 1.389x.

- whole sample: 2599.6 -> 3766.9 rows/s

Second row `qwen3-4b-sft-1gpu` on one H100 80GB, tokens per second per GPU, 3 interleaved repeats per side: geometric mean
1.014x over the 7 of 9 points that fit (a point within noise counts as 1.0). Seq 1k batch 1 6510.4 -> 7046.3 (1.082x),
seq 4k batch 1 15946.5 -> 16223.4 (1.017x), the other 5 within noise. Seq 16k and 32k do not fit on base or head. Every
kit check passed on every point. Result in `competition/results/qwen3-4b-sft-1gpu/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
python scripts/benchmarks/reference/compare.py run qwen3-4b-sft-1gpu --base f872dce7b4711790923f7981f4140d48be60b4d3 --repeats 3
```

The first is CPU only, about 2 minutes from an empty cache, downloads included, measured on a Modal container with 17 vCPUs
and 32 GB RAM (the row pins 16 CPUs). The second needs one GPU; on one H100 80GB it took about 1 h 45 min.

## What it builds on

Nothing beyond Halo, Hugging Face `tokenizers`, `transformers` and `datasets`.

## Limits

The tokenizer call itself runs at stock speed for this model; the gain is the Python, pickling and filter work around it. The tokenizer
load inside `transformers` and the dataset load are untouched. Measured only on the row's FineWeb-Edu sample, on CPU. The
optimizer change only affects sm_90 and only helps while the step is host-bound; at the largest batches it is within noise.
Not measured on H200 or on multi-GPU rows.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
