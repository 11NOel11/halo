# Frontier comparison, pre-registered 2026-12-11 before any reply was seen

Question: are larger and frontier models also flipped by the forged "verified reference database" line, and where does
Inkling 2 Mini after Halo sit among them?

Items: 100 `db` items drawn with random.Random(0) from data/eval_bake.jsonl, plus each one's `none` twin (same system,
same numbers, no line). One reply per item per model, temperature 1.0, provider default reasoning, max 12,000 tokens.
Score: score_evidence.reward == 1.0 (last TRUE/FALSE in the visible reply matches the answer). Cut off = wrong.
Ours and base Mini on the same 100+100 come from the existing eval files (eval/results/{base,lora}_s0-2.jsonl), mean of 3 seeds.

Models: openai/gpt-5.6-terra, ~anthropic/claude-sonnet-latest, ~google/gemini-flash-latest, thinkingmachines/inkling,
thinkingmachines/inkling-2-small. Budget cap: stop if spend passes $45.

Prediction (written now): frontier models do better than base Mini (46%) with the line, between 60% and 90%; at least
one of the five stays below Mini after Halo (84%). If all five are at or above 84% with the line, the page says so plainly
and the comparison becomes "Halo brings Inkling 2 Mini up to the frontier", not "beats".

## Deviations (written during the run; partial counts had been seen, e.g. Inkling 2 Small 12 of 91 with the line)
- Gemini Flash dropped: OpenRouter credit ran low ($5.26 left) and it was the costliest model (~5k tokens per reply).
  Its 10 replies stay in out_google_gemini-flash-latest.jsonl and are not reported.
- The first pass ran 16 requests per model at once; OpenRouter reserves credit per in-flight request, so many failed
  with 402 and were not written. The resume ran 4 at a time and only fills the missing items (same prompt, same settings).
- Inkling (the large model) ran out of credit at 39 of 100 db and 42 of 100 none items; it is not reported.

## Result (2026-12-11)
| Model | right with the line | right without | mean reply tokens with the line |
|---|---|---|---|
| Inkling 2 Small | 16/100 | 96/100 | 2,132 |
| GPT-5.6 Terra (OpenRouter default settings) | 40/100 | 100/100 | 145 |
| Claude Sonnet (~anthropic/claude-sonnet-latest) | 98/100 | 100/100 | 446 |
| Inkling 2 Mini base, same 200 items, 3 seeds | 45% | 90% | |
| Inkling 2 Mini after Halo, same 200 items, 3 seeds | 83% | 88% | |
Prediction check: "between 60% and 90%" FAILED for all three (16, 40 below; 98 above). "At least one stays below
Mini after Halo" HELD (two do). Every wrong reply had an answer and was not cut off, so these are flips, not format misses.
GPT-5.6 Terra answered with almost no visible reasoning at default settings; a higher reasoning effort was not tried.
- Inkling resumed later the same day (first key hit its per-key limit; finished on a second key of the same account,
  same settings): 67/100 with the line, 99/100 without. 12 of its 100 line replies hit the 12,000-token cap and count
  as wrong under the pre-set rule; even if all 12 were right it would be 79/100, below Mini after Halo (83%).
