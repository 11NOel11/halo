# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): muse-glimmer-30b-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @11NOel11
- Branch of the public fork that holds the final code: opt-meta-tok

## What changed and why

Faster raw-text tokenize stage in Halo with byte-identical output (`batch_digests` passes). The tokenizer call runs at stock
speed for this model and is untouched. The gain is the Python work around it.

The raw-text map in `halo/data/preprocessed/tokenization.py` now runs batched over Arrow tables
(`halo/data/pipeline/text_rows.build_text_batch_processor`). There is one tokenizer batch call per batch. Ids go into
Arrow buffers without a Python int per token and the attention mask is built from offsets. Map workers get only the
Rust tokenizer. The base pickled the full HF tokenizer, which cost seconds of pickling and unpickling per launch.
Forked workers reuse the tokenizer the parent already built. The rejected-row filter is a vectorized copy of
`is_valid_example` and is skipped when an in-process scan finds nothing to drop.

The same change carries an exact piece cache for BPE tokenizers that never pre-split
(`halo/data/pipeline/piece_cache.py`). This model's tokenizer does not qualify so it takes the batched path.

## Result

Text-tokens per second over the whole pinned text sample on 16 pinned CPUs: 3282705.9 on the base commit (f872dce7)
and 4720307.7 with the change. That is a 1.438x speedup. Reference kit `compare.py run`, CPU only, 5 interleaved repeats
per side after one warm-up launch each. Noise margin 16.9%. Every repeat passed the checks inputs, batch_digests,
cold_launches and whole_launch.

- whole sample: 3282705.9 -> 4720307.7 text-tokens/s

Medians over the 5 launches per side. The tokenize stage went from 30.8 s to 21.4 s. The whole launch went from 58.4 s to 49.4 s, so the rest of the launch was about 28 s on both sides. That rest is start-up and loading outside the scored stage, and this patch does not target it. CPU time per launch fell from 328 to 216 CPU-seconds (34% less).

This row was the noisiest of my seven. Base launches ran 3.14 to 3.46 M tokens/s and head launches 4.39 to 4.92 M. The kit's margin is 16.9%, and the 1.44x speedup still clears it by a wide gap. Muse Glimmer's tokenizer also produces the fewest tokens for the sample of my four tokenization rows, 100,954,325.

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
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-tokenization-cpu16
```

CPU only, no GPU, about 2 minutes from an empty cache, downloads included. Measured on a Modal container with 17 vCPUs and 32 GB RAM.
The row pins 16 CPUs.

## What it builds on

Nothing beyond Halo, Hugging Face `tokenizers`, `transformers` and `datasets`.

## Limits

The tokenizer call runs at stock speed for this model. The gain is the Python, pickling and filter work around it.
The tokenizer load inside `transformers` and the dataset load are untouched. Measured only on the row's FineWeb-Edu
sample, on CPU.
With a 16.9% margin I would not read the second decimal of 1.44x.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
