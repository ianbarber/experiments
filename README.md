# experiments

Lab notebook: one dated folder per experiment, each with a brief (README),
a full report, an execution log, and the code to reproduce it.

How the notebook is supposed to run: [guidelines](GUIDELINES.md). What never
goes in a public push: [AGENTS.md](AGENTS.md).

| Date | Experiment |
|---|---|
| 2026-02-28 | [LLM-JEPA: predicting and injecting solution-state hidden representations (Qwen3-4B, GSM8K)](2026-02-28-llm-jepa/) |
| 2026-05-28 | [FlashSpread sparse-GPU patterns for general ML: block-scalar skip and fixed-grid compaction](2026-05-28-flashspread-sparse-gpu/) |
| 2026-06-12 | [LLM operator-graph evolution 2022–2026: Core ATen density and mechanism heterogeneity](2026-06-12-llm-op-evolution/) |
| 2026-07-24 | [NVFP4 blockscaled GEMM on unforked upstream Triton via plugin extensions (GB10)](2026-07-24-nvfp4-upstream-triton/) |
| 2026-08-18 | [CUTLASS 4.7 CuTe DSL (Task Scheduling + Primitives) vs Triton TLX async_task on GB10](2026-08-18-cutedsl-tlx-gb10/) |
| 2026-08-22 | [LSP tools for a local coding agent: SWE-Bench ProMax × Qwen3.8-27B](2026-08-22-lsp-agents-promax/) |
| 2026-08-26 | [Interpretable chess-state substrate and semantic compression](2026-08-26-chess-semantic-representation/) |
| 2026-09-02 | [CodeAnchor-style anchors on grep output for a local coding agent (follow-up to the LSP study)](2026-09-02-codeanchor-grep-anchors/) |
| 2026-09-04 | [Does a model get better by writing its own training tasks? (Qwen3.5-9B self-authored curriculum)](2026-09-04-self-authored-curriculum/) |
| 2026-09-09 | [Why we paused failure-conditioned repair (3B self-reflection)](2026-09-09-reactivation-repair-pilot/) |
| 2026-09-18 | [An itch axis: can the Pain Axis button test tell pain from any other steered concept? (Qwen2.5-32B replication and control)](2026-09-18-itch-axis-pain-replication/) |
| 2026-10-07 | [Can seeded states carry a memory set? Qwen3.8-27B: a weakly read GDN state, an attention seed that isn't compact, and room above text hints](2026-10-07-compiled-state-memory/) |
| 2026-10-13 | [Layer roles during paired recall in Qwen3.5-4B: source contextualization, global retrieval, and late MLPs](2026-10-13-hybrid-attention-retrieval/) |
| 2026-11-16 | [Deletion Tuning on LFM3-1.7B: learning Wordle by zeroing weights, and what full fine-tuning, LoRA and deletion each forget](2026-11-16-deletion-tuning-sft/) |
| 2026-11-21 | [What does HiSA give up? The exact far address, slow to relearn, and two slow RoPE pairs (SmolLM-135M at 2K)](2026-11-21-hisa-far-pairs/) |
| 2026-11-21 | [Triton's layout-conversion pass: wrong prices that rarely matter, and a choice made with no price at all (RTX 5090)](2026-11-21-triton-layout-cost-weights/) |
| 2026-12-04 | [Can one model use another’s factual state? A five-checkpoint extension of Plato’s Key](2026-12-04-platos-key/) |
| 2026-12-07 | [Where does moving LFM’s input embeddings toward Kimi help? Multiple choice, story endings and grammar](2026-12-07-kimi-embeddings/) |
| 2026-12-07 | [LFM learned Qwen’s question geometry without a clear free-response gain](2026-12-07-contextual-distillation/) |
| 2026-12-15 | [Can repeating a few products help a model learn the rest? A small replication of How do language models learn facts?](2026-12-15-fact-learning-replication/) |
| 2026-12-17 | [Does borrowing attention restore factual recall after a rewrite? Same-place and other-place donors in five small decoders](2026-12-17-attention-recall/) |
| 2026-12-23 | [An ownership rule in AGENTS.md is followed: 36 of 36 pairs, against 1 of 36 without it (Qwen3.8-27B)](2026-12-23-codeowners-rule/) |
| 2026-12-22 | [When a scope list does not name the action: a replication of SudoBench with one control (Qwen3.8-27B)](2026-12-22-sudobench-scope-lists/) |
| 2026-12-26 | [Does a shared performance model help a swarm tune inference? One pair on LFM3-1.7B, 10 ms apart](2026-12-26-swarm-performance-model/) |
| 2026-12-26 | [Can agent swarms trade tokens for hardware trials? Three ways to share results on concurrent LFM3 serving](2026-12-26-swarm-handoff/) |
