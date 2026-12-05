# Reproducing the study

Run from this directory on a CUDA workstation. The recorded machine was an RTX 3090 with 24 GiB of VRAM, 29 GiB of system RAM, Python 3.12 and PyTorch 2.15.0+cu132. Allow about 100 GB of scratch space for the five checkpoints, extracted keys and model outputs. The runner uses one GPU and six BLAS threads. Qwen3.8 uses bitsandbytes NF4 double quantization with BF16 computation. The other weights are loaded in BF16. LLaDA runs the model implementation shipped in the pinned checkpoint.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
bash reproduce.sh
```

The default scratch directory is `.work/` inside the dated entry. Set `PLATO_WORK` to change it. The runner fetches pinned model revisions from Hugging Face, verifies the CounterFact and country input hashes when reading them, then runs the stages offline. Each native scan saves progress every 512 prompts. Use fresh scratch for a new model revision, dataset, scoring policy or numerical environment.

| Program | Responsibility |
| --- | --- |
| `download.py` | Pinned model manifests, resumable weight downloads |
| `study.py` | Subject split and span checks, 20-example pilot, greedy decoding, key extraction |
| `transfer.py` | Subject-disjoint pairing, centered PCA and Procrustes, layer validation, two test pairings |
| `diffusion.py`, `diffusion_prefix.py` | Confidence-ordered denoising, first-pass extraction, suffix ablation |
| `chain.py` | Common-landmark Mamba → LFM → Qwen and direct Mamba → Qwen comparison |
| `probes.py` | Same-subject recall rescue, naturally crossed relations and a country challenge |
| `sensitivity.py` | Full-width completions, answer-preserving shuffle and native numerical replay |
| `summarize.py` | Coverage and relation tables, paired bootstrap estimates, headline figure |

For a shorter run of the primary hybrid comparison, download `lfm qwen`, prepare CounterFact, run the pilot and screen for those models, then run `python transfer.py lfm qwen` and its reverse. All reported layer numbers are one-based completed blocks. A captured key is the residual delivered to the following block. The scratch key arrays use NumPy FP16 indexed by fact, layer slot and residual coordinate. Mamba's model-side residual uses its native FP32 accumulation. The fit uses centered training examples, and the recipient model executes the remainder of the prompt after each intervention.

The raw pilot prompts and completions are saved as `pilot_raw_*.json` in scratch. The published pilot records contain case IDs, target labels and literal scores.

The per-pair evidence in `../results/` identifies facts by CounterFact case ID. Files ending in `_42.json` or `_43.json` contain one row per disjoint test pair, with a binary success for each condition. Design files give training ranks, spectrum summaries, and every validation layer cell. Seeds re-pair a shared pool of subjects. Estimates report each seed separately. `coverage.json` gives unpatched screening counts.

The secondary scripts also include `sites.py` for moving the within-model intervention to the token carrying an explicit answer, `answer_groups.py` for removing singletons before shuffling within answer labels, and `stock_replay.py` for the stock Transformers recurrence check on Qwen recipients. `secondary.csv` records paired estimates for these checks and other secondary comparisons.
