# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): nemotron-3.5-lightning-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @11NOel11
- Branch of the public fork that holds the final code: opt-nemotron-tok

## What changed and why

Faster raw-text tokenize stage in Halo, with byte-identical output (batch_digests passes). The raw-text map in halo/data/preprocessed/tokenization.py now runs batched over Arrow tables (halo/data/pipeline/text_rows.build_text_batch_processor): one tokenizer batch call per batch, ids written into Arrow buffers without a Python int per token, the attention mask built from offsets. Map workers receive only the Rust tokenizer instead of the pickled HF tokenizer (seconds of pickling and unpickling per launch), and forked workers reuse the parent's built tokenizer. The rejected-row filter is a vectorized twin of is_valid_example and is skipped when an in-process scan finds nothing to drop. An exact piece cache for BPE tokenizers that never pre-split (halo/data/pipeline/piece_cache.py) is in the same change; this model's tokenizer does not qualify, so it takes the batched path.

## Result

text-tokens per second over the whole pinned text sample, on 16 pinned CPUs: 3391459.6 text-tokens/s on the base commit (f872dce7), 4750320.4 text-tokens/s with the change, a
1.401x speedup. Reference kit `compare.py run`, CPU only, 5 interleaved repeats per side after one warm-up launch each, noise
margin 5.8%. Checks passed on every repeat: inputs, batch_digests, cold_launches, whole_launch.

- whole sample: 3391459.6 -> 4750320.4 text-tokens/s

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-tokenization-cpu16
```

CPU only, no GPU, about 2 minutes from an empty cache, downloads included. Measured on a Modal container with 17 vCPUs and 32 GB RAM;
the row pins 16 CPUs.

## What it builds on

Nothing beyond Halo, Hugging Face `tokenizers`, `transformers` and `datasets`.

## Limits

The tokenizer call itself runs at stock speed for this model; the gain is the Python, pickling and filter work around it. The tokenizer
load inside `transformers` and the dataset load are untouched. Measured only on the row's FineWeb-Edu sample, on CPU.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
