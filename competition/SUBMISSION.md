# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): gemma4-26b-a4b-data-processing-cpu16
- Best-use tracks: modal
- Team lead: @11NOel11
- Branch of the public fork that holds the final code: opt-gemma-data

## What changed and why

Gemma 4's converted tokenizer turns every space into `▁` and then splits on spaces, so it never splits: each
document reaches BPE as one word, is merged from single characters, and nothing is reused across documents.
A BPE merge can only cross the boundary between two characters if some vocabulary token holds both, so
`halo/data/pipeline/piece_cache.py` cuts documents only where no token does (before a word's leading space and at
newline-run edges), encodes each distinct piece once per map worker with the Rust tokenizer, and joins cached int32
bytes. It checks the tokenizer and its vocabulary first and leaves any tokenizer it cannot prove exact on the stock
path. The raw-text map in `halo/data/preprocessed/tokenization.py` now runs batched over Arrow tables, map workers
receive only the Rust tokenizer instead of the pickled HF one, and the rejected-row filter is vectorized and skipped
when an in-process scan finds no row to drop. Packed batches are byte-identical to the base (`batch_digests` passes).

## Result

Rows per second over the whole pinned text sample, on 16 pinned CPUs: 2562.5 rows/s on the base commit
(f872dce7), 6679.6 rows/s with the change, a 2.607x speedup. Reference kit `compare.py run`, CPU only, 5
interleaved repeats per side after one warm-up launch each, noise margin 4.9%. Checks passed on every repeat:
inputs, batch_digests, cold_launches, whole_launch.

- whole sample: 2562.5 -> 6679.6 rows/s

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

CPU only, no GPU, about 2 minutes from an empty cache, downloads included. Measured on a Modal container with 17 vCPUs and 32 GB RAM; the row pins 16 CPUs. The full
comparison is `python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-data-processing-cpu16 --base
f872dce7b4711790923f7981f4140d48be60b4d3 --repeats 5`.

## What it builds on

Nothing beyond Halo, Hugging Face `tokenizers`, `transformers` and `datasets`.

## Limits

The piece cache applies only to a fast BPE tokenizer whose pre-tokenizer splits nothing after a space-to-`▁`
normalizer and whose vocabulary passes the boundary check; other tokenizers get the batched map with the plain HF
batch call. Each map worker keeps its own cache, sized by the distinct words it sees. The tokenizer load inside
`transformers` and the dataset load are untouched. Not measured on other datasets or on GPU nodes.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
