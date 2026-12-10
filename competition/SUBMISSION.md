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

## The same change on seven models (modularity)

The data change is one patch with no per-model code, byte-identical on all seven track branches of this fork. Each line is
that model's CPU row in the reference kit, base and head in one `compare.py` run, 5 repeats per side. Every speedup
is outside its noise margin.

| Model | Kit row | Speedup | Noise margin |
|---|---|---|---|
| Gemma 4 26B-A4B | gemma4-26b-a4b-data-processing-cpu16 | 2.61x | 4.9% |
| Qwen3 4B | qwen3-4b-data-processing-cpu16 | 1.45x | 7.1% |
| Muse Glimmer 30B | muse-glimmer-30b-tokenization-cpu16 | 1.44x | 16.9% |
| Mistral Small 4 119B | mistral-small-4-tokenization-cpu16 | 1.43x | 9.5% |
| gpt-oss-20b | gpt-oss-20b-data-processing-cpu16 | 1.42x | 13.0% |
| Nemotron 3.5 Lightning | nemotron-3.5-lightning-tokenization-cpu16 | 1.40x | 5.8% |
| Inkling 2 Small | inkling2-small-tokenization-cpu16 | 1.28x | 8.7% |

Gemma gains the most because its tokenizer passes the piece cache's exactness check. The other six fall back to the
batched Arrow map and Rust-only workers.

The piece cache's tokenizer check (`build_piece_cache_encoder`) accepts Gemma 4's tokenizer and returns None for the other six, checked by loading each model's cached tokenizer.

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
