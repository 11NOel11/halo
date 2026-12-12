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

Gemma 4's tokenizer never splits a document into words. Converted to `tokenizers` it turns every space into `▁`
and only then splits on spaces, so the split never fires. Each document reaches BPE as one long word and is merged up
from single characters with nothing reused.

A BPE merge can cross the boundary between two characters only if some vocabulary token contains both.
`halo/data/pipeline/piece_cache.py` cuts documents only where no token does: before a word's leading space and at the
edges of newline runs. Each map worker encodes a distinct piece once with the Rust tokenizer and joins the cached int32
bytes. The cache checks the tokenizer and its vocabulary first. Any tokenizer it cannot prove exact stays on the stock
path.

Around that the raw-text map in `halo/data/preprocessed/tokenization.py` now runs batched over Arrow tables. Map
workers get only the Rust tokenizer instead of the pickled HF one. The rejected-row filter is vectorized and skipped
when an in-process scan finds no row to drop. Packed batches are byte-identical to the base (`batch_digests` passes).

## Result

Rows per second over the whole pinned text sample on 16 pinned CPUs: 2562.5 on the base commit (f872dce7) and
6679.6 with the change. That is a 2.607x speedup. Reference kit `compare.py run`, CPU only, 5 interleaved repeats per
side after one warm-up launch each. Noise margin 4.9%. Every repeat passed the checks inputs, batch_digests,
cold_launches and whole_launch.

- whole sample: 2562.5 -> 6679.6 rows/s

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
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

CPU only, no GPU, 126 s from an empty cache in a fresh clone, downloads included. Measured on a Modal container with 17 vCPUs and 32 GB RAM. The row pins 16 CPUs. The full
comparison is `python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-data-processing-cpu16 --base
f872dce7b4711790923f7981f4140d48be60b4d3 --repeats 5`.

## What it builds on

Nothing beyond Halo, Hugging Face `tokenizers`, `transformers` and `datasets`.

## Limits

The piece cache applies only to a fast BPE tokenizer whose pre-tokenizer splits nothing after a space-to-`▁`
normalizer and whose vocabulary passes the boundary check. Other tokenizers get the batched map with the plain HF batch
call. Each map worker keeps its own cache, sized by the distinct words it sees. The tokenizer load inside
`transformers` and the dataset load are untouched. Not measured on other datasets or on GPU nodes.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
