# Reproduce the static embedding pilot

Use the following commands from the parent workspace on a CUDA GPU. The pilot ran on an RTX 3090 with Python 3.12, PyTorch 2.15.0+cu132, Transformers 5.24.0, Accelerate 1.16.0, NumPy 2.5.5, Safetensors 0.8.0, Tokenizers 0.23.3 and PyArrow 26.0.1. Figures use Matplotlib 3.11.2.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch==2.15.0 transformers==5.24.0 accelerate==1.16.0 numpy==2.5.5 safetensors==0.8.0 tokenizers==0.23.3 pyarrow==26.0.1 matplotlib==3.11.2
python 2026-12-04-platos-key/code/download.py .work/weights lfm
python 2026-12-07-kimi-embeddings/code/fetch.py .work/kimi-embeddings
python 2026-12-07-kimi-embeddings/code/pilot.py .work/weights/lfm .work/kimi-embeddings 2026-12-07-kimi-embeddings/results
python 2026-12-07-kimi-embeddings/code/pilot.py .work/weights/lfm .work/kimi-embeddings 2026-12-07-kimi-embeddings/results/followup --followup
python 2026-12-07-kimi-embeddings/code/prose.py .work/weights/lfm .work/kimi-embeddings 2026-12-07-kimi-embeddings/results/followup
```

The download script pins Kimi, ARC, CommonsenseQA and WikiText by revision and prints SHA-256 hashes of the inputs. The original LFM weights stay on disk. The evaluator passes a separate input table to LFM's unmodified convolution and attention blocks and uses the native output head for scoring. Only the original LFM checkpoint and a compiled input table would be needed to serve this variant. The experiment rebuilds the table in memory.

The per-question file records the subset, ARC ID, and zero-based correct choice. Each condition stores the chosen index and the natural-log probability of the correct choice after normalizing over the offered letters. The summary gives an unadjusted 95% paired question-bootstrap interval for each comparison. The interval is conditional on this alignment, split of vocabulary rows and fixed prompt.

## Attribute the ten-token effect

The attribution run needs the same LFM and Kimi inputs and the pinned Qwen3.5-2B-Base checkpoint. Run from the same parent directory. OpenBookQA main test downloads on first use from its pinned revision.

```bash
python 2026-12-04-platos-key/code/download.py .work/weights qwen
entry=2026-12-07-kimi-embeddings
python "$entry/code/attribution.py" .work/weights/lfm .work/weights/qwen .work/kimi-embeddings
python "$entry/code/option_order.py" .work/weights/lfm .work/weights/qwen .work/kimi-embeddings
python "$entry/code/random_seeds.py" .work/weights/lfm .work/kimi-embeddings
OPENBLAS_NUM_THREADS=1 python "$entry/code/attribution_summary.py"
```

The main choice table records the correct answer index and each condition’s predicted index. The per-question paired analysis averages random edits across five fixed seeds and resamples questions. The position check rotates all four options and resamples whole OpenBookQA questions. The component check splits each Kimi tangent into the part parallel to the direction toward LFM’s own vocabulary mean and the perpendicular remainder. Each component is applied at its own projected angular size.

## Discover token edits and test other tasks

Start with the LFM checkpoint, Kimi input table, vocabularies and ARC files from the first command block. The discovery run downloads the pinned ARC training split, English LAMBADA release and four BLiMP agreement paradigms. It saves all three calibration selections before evaluating their held-out examples. Run these commands in order from the parent workspace.

```bash
entry=2026-12-07-kimi-embeddings
python "$entry/code/discovery.py" .work/weights/lfm .work/kimi-embeddings
python "$entry/code/discovery_context.py" .work/weights/lfm .work/kimi-embeddings
OPENBLAS_NUM_THREADS=1 python "$entry/code/discovery_summary.py"
```

The manifest labels calibration and held-out examples by source ID. Each task’s CSV records correctness, natural-log probability of the correct answer and either the predicted choice index or vocabulary ID. LAMBADA uses the full vocabulary. ARC and BLiMP normalize over the offered alternatives. The context tables also record the unrelated story ID and the change in cosine to each reference state. Paired percentile intervals use 10,000 bootstrap draws with seed 42, resampling examples within paradigm on BLiMP.

To replay the two-versus-eight ablation after downloading the Kimi input table and benchmarks, run the following from the parent workspace. The script reruns native and all ten, verifies their per-question choices against the attribution run, and reports the two groups and their interaction.

```bash
python 2026-12-07-kimi-embeddings/code/format_groups.py .work/weights/lfm .work/kimi-embeddings
```
