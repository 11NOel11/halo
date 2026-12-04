# ft-inkling: forged-authority resistance for Inkling 2 Mini (work in progress, private)

Working copy of the experiment code and data. Not the submission yet.
- `halo_modal.py`: offline GRPO with Halo on Modal (H200), adapter export for the vLLM engine.
- `vllm_eval.py`: evaluation on Modal (B200) with the Inkling 2 Mini vLLM image; `--adapter`, `--seed`.
- `analysis/score_bake.py`: accuracy, d' and criterion c per item kind, and the pre-registered verdict.
- `data/eval_bake.jsonl`: frozen eval set (1,446 items). `data/train_offline_bake.jsonl`: training groups.
Left out of git: `.env` (keys), `data/vol/`, and three rollout files over 20 MB (`train_rollouts_n8.jsonl`, `train_offline.jsonl`, `base_or_main2000_high.jsonl`), kept locally.
