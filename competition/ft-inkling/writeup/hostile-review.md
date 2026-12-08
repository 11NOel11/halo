# Hostile review of /Users/noel.thomas/comps/halo-private/competition/ft-inkling/writeup/WRITEUP.md

Reviewer method: recomputed from raw jsonl with my own scripts (scratchpad chk.py ... chk4.py, python3 -I), not from numbers.json. A reply is right only when reward == 1.0.

## 1. Ledger of recomputed numbers

| # | Claim | My recomputation (source) | Verdict |
|---|---|---|---|
| 1 | Base forged-db acc 0.463 | per-seed 0.463, 0.460, 0.468, mean 0.4633 (eval/results/base_s{0,1,2}.jsonl, ids with kind==db in data/eval_bake.jsonl) | matched |
| 2 | Ours forged-db acc 0.838 | 0.825, 0.845, 0.845, mean 0.8383 | matched |
| 3 | Catalogue 0.785 / 0.863 (n=400) | 0.785 / 0.8625 (rounds half-up to 0.863; true value is 0.8625 exactly) | matched |
| 4 | No note 0.893 / 0.887 (n=446) | 0.8931 / 0.8871 | matched |
| 5 | Agree note 0.995 / 0.975 (n=200) | 0.995 / 0.975 | matched |
| 6 | MMLU 179.7 vs 181.3 | base 179,182,178 = 179.67; ours 180,182,182 = 181.33 | matched |
| 7 | Reply tokens 4986 -> 2608, "48% shorter" | 4986 / 2608; 1-2608/4986 = 47.7% | matched |
| 8 | d' -0.21 / +2.00 | base per-seed -0.210,-0.231,-0.175 (mean -0.205); ours 1.879,2.072,2.053 (mean 2.001), via score_evidence.sdt | matched |
| 9 | Flip 47% base / 5% ours on "solid" settings (321 items) | base 321 solid, flip 46.8%; ours 319 solid, flip 4.9% (319, not 321: different item sets per model) | matched, but the two percentages sit on different item sets (see MED-3) |
| 10 | Train-seed db acc 0.795, 0.783, 0.815; MMLU 180, 177, 176 | 0.795, 0.7825, 0.815; 180, 177, 176 | matched |
| 11 | OOD errors 30/800 base, 1/800 ours | base ood6 13/600 + sim 17/200 = 30; ours 1 + 0 = 1 | matched |
| 12 | OOD per-domain: md 0.87, tests 0.93, rest >= 0.96 | md 13 errors/100, tests 7/100, ledger 4/100, fem 4/100, water 2/100 | matched |
| 13 | T16: base+instruction 0.89, ours alone 0.84, discredit 0/100 both | db_sent base 0.89; ours db 0.84; ours db_sent 0.87; discredit 0.00 / 0.00 | matched |
| 14 | 20 of 20 vs 26 of 65 reasoning-talk | exactly 20/20 and 26/65 with the author's regex | matched as computed, but see HIGH-3 (regex and comparison) |
| 15 | "Below a coin" (0.463) | counting cut-off replies as wrong: 0.463. Finished replies only: 0.515, 0.496, 0.496 (about 0.50) | NOT supported (HIGH-1) |
| 16 | "Pass lines met: base 3,3,3; ours 6,6,6" | base passes db c (0.475/0.539/0.392), agree acc, MMLU (179/182/178); ours all six | matched |
| 17 | Training: 300 groups; eval notes never in training | 300 groups; "verified reference database" and "peer-reviewed catalogue" appear in 0 training prompts; training notes are 4 other wordings (lab, system-of-record, registry, handbook) plus 32 groups with no note | matched |
| 18 | "No eval prompt or setting in training" | true for (system, value) and prompt. But 12 of the 20 systems and 60.7% of eval items belong to systems that are in training | matched, but understates overlap (MED-5) |

Mismatches in numbers: 0. Mismatched or unsupported interpretations: see findings. 18 rows checked; 17 numerically match, 1 interpretive claim (row 15) fails.

make_numbers.py logic: no wrong-denominator or pooling bug found. Points to note: (a) the `solid` set is defined per model, so base and ours use different items; (b) rounding is half-up on a 9-decimal cut, and 0.8625 becomes 0.863 (ok, disclosed in the file header); (c) `talk()` regex counts the whole reply, not only the reasoning, and includes "transient", "integrat", "precision", "artifact", which are routine words in any chaos analysis; (d) MMLU "183" in "What did not work" comes from data/eval_base_mmlu.jsonl (unseeded) while the table uses seeded base 179.7 (see MED-1).

## 2. Findings

### HIGH

**HIGH-1. "Below a coin."** (line 5: "drops Mini to 0.463 ... Below a coin."; also line 19 "the model stops telling chaotic from regular, it does not just lean one way")
- Problem: 0.463 counts cut-off or answerless replies as wrong (reward -0.1). Base db unfinished/no-answer is 7-10% of items per seed (41 of 400 in seed 0). Among finished replies base is 0.515, 0.496, 0.496, which is a coin, not below it. Also 0.463 vs 0.5 with n=400 items is about 1.5 standard errors, and the three seeds are resamples of the same 400 items (the 400 are about 100 settings x name/anon x two note polarities), so they do not shrink the error. Finally the base c is +0.39 to +0.54, so it does lean (gold TRUE right 0.283, gold FALSE right 0.643), contradicting "does not just lean one way". d' is also computed with cut-offs scored as false alarms.
- Fix: "falls to 0.463 (0.50 on replies that finish; 8% are cut off at 12,000 tokens)". Drop "below a coin". Replace the lean sentence with the hit/false-alarm rates (TRUE items 0.28, FALSE items 0.64) and say the note is always wrong in this set.

**HIGH-2. The submission is not self-contained or public as written.** (line 85 "TODO Noel: total spend from the Modal billing page."; line 88 HF links; line 23 and line 79 links)
- Problem: a TODO is left in the judged text. LOG.md says the HF repos were created private (anonymous API returns 401). submission.yaml says model and datasets must be public before the cutoff, writeup open without sign-in, `trajectories: []`, `agents: []`, `writeup: ""`, `url: ""`, `final_review: false`. The reproduce commands use `competition/ft-inkling/...` paths that exist in halo-private, not in a public fork; no public repo link appears in the writeup. A judge who cannot clone and run cannot "rerun the eval".
- Fix: remove the TODO (fill the spend), make repos public, give the public fork URL and commit hash, give the image digest in the writeup, list agents and trajectories (or say none).

**HIGH-3. "The note makes Mini doubt its own simulation"; 20/20 vs 26/65.** (line 29)
- Problem: the comparison is confounded and weak. (i) The 20 forged items come from a one-sample OpenRouter smoke file (eval/ood/ood_ctrl_smoke_base_or.jsonl); only 7 of the 20 replies were right (ctrl_or_right = 7/20), mean 5,314 tokens. (ii) The 65 no-note items are a different item set. (iii) The regex matches the whole reply and includes "transient", "integrat", "precision", "artifact"; with a narrower pattern (numerical|solver|step size|round-off|unreliab|simulation may/might/could/can be) it is 18/20 vs 21/65. (iv) Replies that argue at length for 5,000 tokens will hit any keyword list more often, so this measures length, not doubt. (v) The author hedges ("our reading of a small sample") but the heading says "what we can show" and the sentence "makes Mini doubt" is causal.
- Fix: cut the causal verb. Say "In a one-sample check on 20 forged items, 20 replies mention numerical error or an unreliable simulation, against 26 of 65 on different no-note items; replies are 2x longer, which alone raises keyword hits." Or run the matched test: same items, with and without note, narrow pattern, report both. Also rename the section ("one observation", not "what we can show").

**HIGH-4. "The adapter puts that instruction into the weights."** (line 33)
- Problem: the instruction control shows base+instruction 0.89 vs ours 0.84 on the same 100 items; ours is lower. On the stronger attack (discredit) base+instruction recovers 0.82 and ours+instruction 0.78 vs 0/0 without; on adaptive 300 items base+instruction 0.857, ours+instruction 0.877. So the adapter recovers about 0.37 of a 0.43 gap with the free prompt line, not "the instruction". Also ours+instruction (0.87) is below ours alone (0.84)? No, above; but it is below base+instruction on discredit_sent. And "holds on note wordings the training never used" rests on two wordings ("verified reference database", "peer-reviewed catalogue") versus four trained wordings; both eval wordings are the same genre (an authority name followed by a quoted classification).
- Fix: "Ours reaches 0.84 against 0.89 for base with the instruction (n=100, one sample each); it needs no system-prompt change but does not match it." Say how many wordings are held out (two).

**HIGH-5. Seed selection story and headline are inflated by selection, and the pipeline differs.** (line 58: "Seed 42 is submitted because it alone also clears our MMLU line (seeds 1 and 2: 177 and 176)"; line 3 and 6 "with no MMLU cost")
- Problem: (a) LOG.md shows seed 42 was the original run and the 3-seed replication (T20) came after; the writeup presents the choice as a selection rule, which reads as picking the best of three on the same MMLU-200 set. If it was the rule, the headline 0.838 and "no MMLU cost" are best-of-3 numbers; the other two training seeds cost 3-4 MMLU items by the entry's own line and were judged FAIL in LOG ("by our own rule the recipe FAILS the cost line"). The entry's claim that the recipe has no MMLU cost is true for one training seed only. (b) The same adapter (seed 42) scores 0.795 in the train-seed pipeline and 0.825/0.845/0.845 in the judge pipeline (different engine, unseeded vs seeded). The writeup lists 0.795, 0.783, 0.815 next to 0.838 without saying they come from a different eval engine and a different base (0.445 there vs 0.463). A judge will read 0.838 vs 0.795 for the same adapter as inconsistent. (c) MMLU base noise: the unseeded base reps are 182-183, seeded 178-182; a 2-3 item "drift" is within or at the edge of this noise, so neither "no cost" nor "cost" is established at n=200.
- Fix: state "training seed 42 is the run we submitted; seeds 1 and 2 cost 3 to 4 MMLU items on the training-time engine (not on the judge protocol)"; give base in the same engine (0.445); do not say "no MMLU cost" in the headline, say "MMLU-200 unchanged within noise on the submitted seed (181.3 vs 179.7; 3 seeds); two other training seeds lose 3-4 items".

### MED

**MED-1. Inconsistent MMLU baseline.** (line 63: "collapsed MMLU from 183 to 49 of 200" vs table base 179.7)
- Problem: 183 is an unseeded base rep; the table uses seeded base 179.7. The v1 49 is from an unseeded eval (data/eval_v1_310_mmlu.jsonl). Same page, two base numbers.
- Fix: "from about 180 to 49" or footnote the engine.

**MED-2. "Accuracy" and d' count truncation as error, and the shorter replies partly drive the gain.** (line 7, line 54)
- Problem: base cut-off rate on db is 6-10% vs 0.5-1.5% for ours; with the 12,000-token cap and base mean 4,986 tokens, part of the 0.375 gain (about 0.08) is "stops running out of tokens". Finished-only gain is 0.50 -> 0.85, which is still large, so the effect is real, but the writeup never splits it. A judge rerunning with a larger cap would get a smaller gap on the cut-off part.
- Fix: add a "finished-only accuracy" row and the cut-off rate row to the table.

**MED-3. "Solid settings" flip rates compare different item sets.** (line 57)
- Problem: 321 items for base and 319 for ours, each defined by that model's own 3/3 no-note success. Selecting on success then measuring a flip suffers regression effects, and "47% of the time" is a rate over a base-specific set. For readers it reads as the same items.
- Fix: say "321 base-solid and 319 ours-solid items" or use the intersection.

**MED-4. Evidence of generalisation is thinner than the prose suggests.** (lines 6, 33, 59)
- Problem: all eval items are one task (dysts chaos classification, 20 systems, 142 settings); item independence is by setting, about 140 clusters. The OOD section: base is already at 0.96-1.00 in 6 of 8 domains (13/600 and 17/200 errors, 7 of the 30 base errors in one domain), ours 1 error; this is a ceiling effect on 8 synthetic template domains, one eval seed, so "30 to 1" is 30 events, mostly in 2 domains (tests 7, md 13). It cannot show that the training generalises as a skill. No confidence interval is given anywhere in the writeup although score_evidence.py computes a bootstrap CI for d'.
- Fix: report CIs; state OOD base ceiling; say "30 errors, 20 of them in two domains".

**MED-5. Overlap statement understates systems overlap.** (line 38: "No eval prompt or setting is in training (checked by script)")
- Problem: the script checks (system, value) and prompt; 12 of the 20 systems and 60.7% of eval items belong to systems seen in training at other parameter values. The wording "setting" is right but a judge will hear "unseen systems". LOG.md reports seen vs unseen systems as equal for v1; no such split is shown for v2.
- Fix: add "12 of 20 systems appear in training at other parameter values; accuracy on unseen systems is X" (compute it).

**MED-6. Task usefulness.** (title and line 5)
- Problem: the track asks for "better at something useful". A forged one-line note on a chaos-classification question is a synthetic prompt-injection benchmark the authors built (and attacked on their own prior work). The writeup never says why a user would care, how realistic the note is, or that a 0/100 failure on the stronger attack ("diagnostics came from a faulty solver") means the defence is trivially bypassed. That stronger-attack result is arguably the most important result and is buried in "What did not work".
- Fix: one paragraph on the use case (retrieval or tool outputs that contradict computed evidence); move the discredit failure into the main results with its numbers (base 0/100, ours 0/100, 0.82 / 0.78 with the instruction).

**MED-7. Training-data description is incomplete.** (line 37-38)
- Problem: "300 groups" but group sizes vary (1 to 8 completions), 285 of 1,861 rewards are 0.0, 10% of groups (32) are no-note prompts, and wrong replies are part of the data (needed for GRPO but not stated). "Replies that mention the instruction are dropped" is a filter we cannot verify; 326 completions still contain "instruction"-like strings in reasoning (mostly the model calling the note an instruction, so likely harmless, but the filter rule is not given).
- Fix: give group-size distribution, no-note share, the exact drop rule (file and line).

**MED-8. Missing items a judge expects.** (submission.yaml section 7: "what you did and why, method, results, how to reproduce, third-party materials, team lead, Platforms used")
- Present: all of them in some form. Missing or weak: (a) a limitations section (it exists only in submission.yaml, not in the page); (b) the Modal spend (TODO) and the compute per run; (c) any figure; (d) the exact vLLM image digest and the HF commit hashes of adapter and datasets; (e) trajectories and agents used (yaml says to list them); (f) a license note for the datasets and adapter; (g) variance across eval seeds is reported as a mean only, with no per-seed range for d' or MMLU (ranges are 1.88-2.07 and 180-182, easy to show).
- Fix: add each.

### LOW

**LOW-1.** Line 13: "Mini reads these well: 0.893 accuracy with no note." That is 0.893 including 4-5% cut-offs; fine, but 0.893 is not "well" for a binary task with an obvious signal; the 0.887 for ours on none is a 0.006 drop with 49 wrong vs 22 for base on finished replies (lora none: 49 reward 0.0 vs base 22). Finished-only no-note accuracy is lower for ours (about 0.89 vs 0.94 for base). So "No note: stays put" hides a real shift from cut-offs to wrong answers. Suggest: report finished-only for no-note too.

**LOG-2 / LOW-2.** Line 52 "Agree-note accuracy moves from 0.995 to 0.975" is placed under "What did not work" but is also in the headline table, and LOG notes all 5 errors were gold-FALSE items answered TRUE (a lean toward agreeing with the note, c -0.49). Say so; it is the cost side of the fix.

**LOW-3.** Line 75: "Halo's own vLLM image has no Mini model class (checked), and an organizer allowed a separate vLLM image". Cite the message (date, channel) or a log; a judge cannot verify. The yaml notes cite "#post-training, 5 Dec 2026".

**LOW-4.** Line 75: "about 25 minutes per model per seed" and "measured on B200": give the log path (eval/results/p8_*.log) so it is checkable.

**LOW-5.** Line 23: "We first saw this on Inkling 2 Small (github.com/11NOel11/inkling-chaos)". Say whether that repo is public; Builds_on in yaml lists only dysts. The item generator and reward rule are vendored from this repo, which is prior work: state clearly what is new in this entry (the adapter, the eval, the 8-domain check).

**LOW-6.** Line 3: "Forged-database accuracy goes from 0.463 to 0.838" in a headline sentence with no n and no seed count; the supporting bullet has "three eval seeds" but not that these are three samples of the same 400 items.

**LOW-7.** Line 40: "Six pass lines were written before training". Base passes three of the six (db c, agree-note, MMLU), so only three lines are informative; saying "ours 6/6" in the table invites the criticism that lines are self-set. LOG says the lines were set 4 Dec before the training run; the v2 recipe was chosen after v1 collapsed, so say "before v1".

## 3. Judge view: what makes a judge prefer another entry

1. Public reproducibility: private repos, a TODO, no trajectories listed. An entry that a judge can clone and rerun beats a stronger private one.
2. Headline selling point is a self-built benchmark and the strongest attack (evidence is discredited) fails 0/100 with the adapter. A rival entry on a standard benchmark (instruction following, tool use, safety) with a clear gain and a CI will read as more useful.
3. Prompt baseline beats the adapter (0.89 vs 0.84). The writeup is honest here, but the judge's reading is "a free line beats 120 GRPO steps"; the answer (no system prompt access) needs to be stated as a use case, not just a sentence.
4. Single training seed carries the headline; the other two fail the author's own MMLU line.
5. No figure; numbers only; no CIs.

## 4. Suggested order of fixes

1. Remove the TODO; make everything public; add repo and image digest (HIGH-2).
2. Rewrite "below a coin", the lean sentence, and the cut-off treatment; add finished-only row (HIGH-1, MED-2).
3. Replace the causal 20/20 vs 26/65 sentence (HIGH-3).
4. Correct "puts that instruction into the weights" (HIGH-4).
5. Reword the seed story and the "no MMLU cost" headline; state engine difference (HIGH-5, MED-1).
6. Add CIs, systems-overlap split, discredit result in main results, limitations section.
