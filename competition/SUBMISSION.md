# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Small
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): inkling2-small-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @11NOel11
- Branch of the public fork that holds the final code: opt-inkling-tok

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

Text-tokens per second over the whole pinned text sample on 16 pinned CPUs: 3714027.8 on the base commit (f872dce7)
and 4746892.3 with the change. That is a 1.278x speedup. Reference kit `compare.py run`, CPU only, 5 interleaved repeats
per side after one warm-up launch each. Noise margin 8.7%. Every repeat passed the checks inputs, batch_digests,
cold_launches and whole_launch.

- whole sample: 3714027.8 -> 4746892.3 text-tokens/s

Medians over the 5 launches per side. The tokenize stage went from 29.7 s to 23.3 s. The whole launch went from 55.9 s to 49.5 s, so the rest of the launch was about 26 s on both sides. That rest is start-up and loading outside the scored stage, and this patch does not target it. CPU time per launch fell from 340 to 233 CPU-seconds (31% less).

Two things are specific to this row. Head launches spread from 4.67 to 5.31 M tokens/s and the kit takes the median, 4.75 M, so the headline is in the lower half of what I saw. And Inkling 2's tokenizer gives the most tokens for the sample of my four tokenization rows, 110,427,680. The row's notes say Inkling-2-Mini shares this tokenizer, so the same patch should apply there with no change. I did not measure that.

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
python scripts/benchmarks/reference/compare.py measure inkling2-small-tokenization-cpu16
```

CPU only, no GPU, about 2 minutes from an empty cache, downloads included. Measured on a Modal container with 17 vCPUs and 32 GB RAM.
The row pins 16 CPUs.

## What it builds on

Nothing beyond Halo, Hugging Face `tokenizers`, `transformers` and `datasets`.

## Limits

The tokenizer call runs at stock speed for this model. The gain is the Python, pickling and filter work around it.
The tokenizer load inside `transformers` and the dataset load are untouched. Measured only on the row's FineWeb-Edu
sample, on CPU.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
