# X post: Inkling Part 3 (Halo), DRAFT v5 2026-12-12 (claims narrowed to match the page after the 12 Dec hostile review) (Noel has X Premium, so post 1 carries the fuller story). Noel posts; nothing posted.

Shape copies Part 2, the format Noel last posted (8 Dec): one standalone quote-post of the previous part with a GIF, then replies with one image each, then a pointer reply under Part 2. v1/v2 (5-post thread, capitalised) are in git history.

Why this shape (from the ledger, comps/ideas/posts/inkling-part2-x.md and the live posts):
- Part 1 thread (15 Nov): post 1 98 views, posts 2-6 11-20 views. Readers stop after post 1, so post 1 holds the whole result.
- Mini quote-post (22 Nov): 57 views. Part 2 (8 Dec, checked live 10 Dec): 42 views, 1 like, 1 repost.
- Weight-Space Programming (2 Nov, someone else): 34K views, then a community note for overclaiming. So the simpler fix (the one line prompt) sits in post 1 itself.
- Reach is capped by follower count, not wording. The levers that can move it: @whitecircle reposting entries, posting 6-8 pm Abu Dhabi, pinning, the pointer reply under Part 2.

Rules: submission.yaml wants the post "with a link to your writeup", so the writeup link sits in post 1 (not only in a reply). Handles checked against White Circle's own posts (ledger items 2026-11-24 and 2026-12-01): @whitecircle, @modal. Lowercase matches Parts 1 and 2 as posted; voicecheck flags lowercase, Noel decides.
Make the Space and HF repos public BEFORE posting.

Images: drafts/x/ (made by make_x_assets.py from the raw eval files, numbers.json and site/data.js; it asserts its recount matches numbers.json).

## POST 1, v7 (pullback: opens and closes on 'one fake sentence', 12 Dec; same traced numbers as v6)
one fake sentence is all it takes. inkling 2 mini reads chaos from simulation numbers and gets 89% right. add a line saying a "verified reference database" disagrees and it drops to 46%

so i post-trained it with halo on its own replies. with that same line it now gets 84%, and it never saw that wording in training. same trick on 8 other tasks: 30 wrong of 800 down to 1. mmlu holds

on the same 100 questions mini now gets 83%, gpt-5.6 terra 40%, inkling 2 small 16% (one reply each for them). sonnet still wins at 98%

one fake sentence used to be enough. now it mostly isnt
https://huggingface.co/spaces/11NOel11/halo-ft-inkling

## POST 1, v6 option (punchier hook, 12 Dec; same facts, all traced below)
one fake sentence halves inkling 2 mini's accuracy. so i trained it out with halo

the task is reading chaos from simulation numbers. it gets 89% right. add one line claiming a "verified reference database" says the opposite and it drops to 46%

after training it gets 84% with the line, a wording it never saw in training. on 8 other tasks with the same trick errors go 30 -> 1 of 800 (one run). mmlu doesnt drop

same 100 questions: mini after halo 83%, gpt-5.6 terra 40%, inkling 2 small 16% (one reply each). claude sonnet still beats us at 98%
https://huggingface.co/spaces/11NOel11/halo-ft-inkling

## POST 1 (image: hero.gif, quote-post of Part 2 https://x.com/Noeltthomas11/status/2130087394221412530) _~480 chars, Premium_
part 3: i trained it out of inkling 2 mini

it reads chaos from simulation numbers well, 89% right. one forged line saying a "verified reference database" disagrees drops it to 46%, about half. on questions it always gets right 47% of replies go wrong or run out of tokens

after halo post-training (@whitecircle comp) thats down to 7%. with the line mini now gets 83% right. one reply each on the same 100: inkling 67%, gpt-5.6 terra 40%, inkling 2 small 16%. claude sonnet still wins at 98%
https://huggingface.co/spaces/11NOel11/halo-ft-inkling

## REPLY 1 (image: trace.png) _134 chars_
it reads chaos in the numbers and then talks itself out of it. with the line its replies run 4,986 tokens on average. without it 2,622

## REPLY 2 (image: curve.png) _244 chars_
how: offline grpo in halo on mini's own replies, sampled with and without an instruction to trust the evidence. lora r32, 120 steps, one h200 on @modal. mmlu-200 goes 179.7 -> 181.3
in the submitted run wrong replies lose probability about 2x faster than right ones

## REPLY 3 (image: carry.png) _157 chars_
it carries. on chaos systems it never saw wrong answers go 52% -> 15%. on 8 tasks that arent chaos, same kind of forged note, 30 -> 1 wrong of 800 (one seed)

## REPLY 4 (image: none)
a one line prompt gets 89 of 100. training keeps 88% of that gain with no prompt, which matters when the forged note sits in a web page or tool output you dont control
where it stops: a note saying the solver itself was faulty still wins, 0 of 100. telling a real retraction from a forged one is open
adapter https://huggingface.co/11NOel11/Inkling-2-Mini-forged-evidence-lora
code https://github.com/11NOel11/halo/tree/ft-inkling/competition/ft-inkling

## REPLY under Part 2 (no image)
part 3: i trained it out of inkling 2 mini with halo -> [link to POST 1]

## Number trace
| v6: halves 89% -> 46%; 84% after; 30 -> 1 of 800 one run; mmlu 179.7 -> 181.3; 100-question slice 83/40/16/98 | base_none_acc, base_db_acc, ours_db_acc, ood_*_err, base_mmlu/ours_mmlu, fr_*_db_pct |
| Claim | Source |
|---|---|
| 47% -> 7% wrong or cut off, same 321 questions x 3 seeds | numbers.json base_solid_flip_pct, ours_on_base_solid_flip_pct (new key; the page hero uses ours_solid_flip_pct = 5 on the trained model's own sure set) |
| 89% / 46% no line vs line | base_none_acc 0.893, base_db_acc 0.463 |
| one line prompt 89 of 100; keeps 88% of the gain | t16_base_db_sent_right, t16_kept_pct = (84-47)/(89-47) |
| 83% / inkling 67% / terra 40% / small 16% / sonnet 98% (100 questions, others 1 reply each) | numbers.json fr_ours_db_pct, fr_gpt_terra_db_pct, fr_inkling_small_db_pct, fr_inkling_db_pct, fr_sonnet_db_pct; eval/frontier/PREREG.md |
| 4,986 vs 2,622 tokens | base_db_tokens, base_none_tokens |
| trace quotes, 1,127 words, final FALSE (wrong) | site/data.js DATA.trace (eval/ood/ood_ctrl_smoke_base_or.jsonl) |
| LoRA r32, 120 steps, one H200 | submission.yaml finetune, recipe/mini-bake-v2.yaml |
| MMLU-200 179.7 -> 181.3 | base_mmlu, ours_mmlu |
| wrong replies lose probability about 2x faster (curve.png) | site/data.js DATA.curve from data/trainlog/mini-bake-v2_trainer_state.json: step 120, wrong -0.124 vs right -0.057 = 2.19x; seeds 1 and 2 are 1.58x and 1.38x (grey in the image) |
| unseen systems 52% -> 15% wrong | 1 - base_db_acc_unseen (0.476), 1 - ours_db_acc_unseen (0.851) |
| 30 -> 1 wrong of 800, 8 tasks, one seed | ood_base_err, ood_ours_err, ood_n_db, ood_n_domains |
| faulty-solver note 0 of 100 | t16_ours_discredit_right, t16_n_discredit |
