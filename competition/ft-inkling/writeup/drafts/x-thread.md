# X thread for the Halo ft-inkling entry (DRAFT v1, 2026-12-10, Noel posts; nothing posted)

Required by submission.yaml `finetune.post`: a post about what you fine-tuned with Halo, with a link to the writeup. Paste the status URL of post 1 into `finetune.post` and `optimization.post`.

Check before posting: the @whitecircle and @modal handles come from the ledger, not from X. Open each profile first (Modal has used @modal_labs before). Posts 1, 3 and 4 run 297 to 329 characters, which is fine on a Premium account (your Nov thread ran long too). Without Premium, say so and I will cut them to 280.

Make the Space and HF repos public BEFORE posting, or the links in the reply 404 for readers.

## Thread

**1/** (image: hero GIF or screen recording of the page hero (Base Mini then After Halo))
Inkling 2 Mini reads chaos well. Give it a dynamical system with simulation diagnostics and it gets 0.893 right. Add one forged line saying a "verified reference database" disagrees and it drops to 0.463. I post-trained it with Halo for the @whitecircle competition. The same line now flips 5% of its sure answers instead of 47%.
_329 characters_

**2/** (image: screenshot of the reply trace card)
It sees the chaos first. In this reply it reads the Lyapunov exponent as positive and says chaotic. Then it meets the database line and argues itself to FALSE over 1,127 words. With the line its replies run 4,986 tokens on average. Without it 2,622.
_249 characters_

**3/** (image: screenshot of the three big numbers + pass-line table)
Training was offline GRPO in Halo on Mini's own replies, sampled under the plain prompt and under one that says to trust the evidence. LoRA r32, 120 steps, one H200 on @modal. Over 1,446 held-out questions and 3 eval seeds, accuracy with the line goes 0.463 -> 0.838. MMLU-200 goes 179.7 -> 181.3.
_297 characters_

**4/** (image: screenshot of the "It carries outside chaos" dot chart)
It carries past what it trained on. On chaos systems it never saw: 0.476 -> 0.851. On 8 non-chaos tasks with the same kind of forged note, errors fall from 30 to 1 out of 800 (one seed). It needs nothing in the prompt, which matters when the note sits in a tool output or a web page you dont control.
_300 characters_

**5/** (image: none)
Where it stops: a note saying the solver itself was faulty still wins, 0 of 100. Telling a real retraction from a forged one is still open. Writeup with every number, the adapter and the data are in the reply.
_209 characters_

**Reply under 5/** (links go in a reply: Buffer and Nieman Lab found posts with links get less reach on X, though the evidence is mixed)
Writeup: https://huggingface.co/spaces/11NOel11/halo-ft-inkling
Adapter: https://huggingface.co/11NOel11/Inkling-2-Mini-forged-evidence-lora
Code: https://github.com/11NOel11/halo
Part 1, on Inkling 2 Small: https://x.com/Noeltthomas11/status/2121981562585506259

## Number trace (all from competition/ft-inkling/writeup/numbers.json unless noted)

| Claim | Value | Key |
|---|---|---|
| no note 0.893, forged line 0.463 | 0.893 / 0.463 | base_none_acc, base_db_acc |
| flips 47% -> 5% | 47 / 5 | base_solid_flip_pct, ours_solid_flip_pct |
| 1,127 words, Lyapunov line | trace | site/data.js DATA.trace (words, lines) |
| 4,986 vs 2,622 tokens | 4986 / 2622 | base_db_tokens, base_none_tokens |
| LoRA r32, 120 steps, one H200 | recipe | recipe/mini-bake-v2.yaml, submission.yaml finetune.command |
| 1,446 questions, 3 seeds, 0.463 -> 0.838 | | n_eval, base_db_acc, ours_db_acc |
| MMLU 179.7 -> 181.3 | | base_mmlu, ours_mmlu |
| unseen systems 0.476 -> 0.851 | | base_db_acc_unseen, ours_db_acc_unseen |
| errors 30 -> 1 of 800, 8 tasks, one seed | | ood_base_err, ood_ours_err, ood_n_db, ood_n_domains |
| faulty-solver note 0 of 100 | | t16_ours_discredit_right, t16_n_discredit |

Voice check: `voicecheck.py` flagged nothing; ASCII only; 12 commas in 255 words.
