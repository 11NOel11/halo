# SUBMISSION.md draft (ft-inkling). Sections are filled as packaging proceeds; copy into competition/SUBMISSION.md with submission.yaml in one commit.

## How to reproduce: why the eval brings its own engine

The eval generates long reasoning replies (about 1,800 to 5,000 tokens on average per item kind) for 1,446 items, so it needs a serving
engine. Halo's competition branch trains Inkling-2-Mini but does not serve it: its rollout docs say Mini "lists no backend and is
refused on every one" (agent-docs/infrastructure/rollout-servers.md). An organizer said on 4 Dec 2026 (#post-training) that Mini serving
(PR #363) will not be merged while vLLM's Mini support is a nightly build.

For Inkling 2, Halo itself serves the model from upstream vLLM's Inkling build: `halo:vllm-0.1.dev25249` is built over upstream's
`vllm/vllm-openai:inkling-2-small`, "a moving tag, pinned by digest" (agent-docs/infrastructure/docker.md, image matrix).
Our eval does the same for Mini with the sister tag: `vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e`
(tag `inkling-2-mini`, last pushed 2026-11-20; every number in this submission was measured on it), started with
`--reasoning-parser inkling`. The adapter is exported to the engine's format by `halo_modal.py::export` (a patch that lets the
Mini checkpoint's LoRA load in vLLM).

[Pending the organizers' answer to the question posted in #post-training on 5 Dec. If they require the Halo image, the fallback is a
transformers-generate eval inside it; not built yet.]
