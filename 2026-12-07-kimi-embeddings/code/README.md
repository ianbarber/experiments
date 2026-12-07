# Reproduce the static embedding pilot

Use the following commands from the parent workspace on a CUDA GPU. The pilot ran on an RTX 3090 with Python 3.12, PyTorch 2.15.0+cu132, Transformers 5.24.0, Accelerate 1.16.0, NumPy 2.5.5, Safetensors 0.8.0, Tokenizers 0.23.3 and PyArrow 26.0.1.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch==2.15.0 transformers==5.24.0 accelerate==1.16.0 numpy==2.5.5 safetensors==0.8.0 tokenizers==0.23.3 pyarrow==26.0.1
python 2026-12-04-platos-key/code/download.py .work/weights lfm
python 2026-12-07-kimi-embeddings/code/fetch.py .work/kimi-embeddings
python 2026-12-07-kimi-embeddings/code/pilot.py .work/weights/lfm .work/kimi-embeddings 2026-12-07-kimi-embeddings/results
python 2026-12-07-kimi-embeddings/code/pilot.py .work/weights/lfm .work/kimi-embeddings 2026-12-07-kimi-embeddings/results/followup --followup
python 2026-12-07-kimi-embeddings/code/prose.py .work/weights/lfm .work/kimi-embeddings 2026-12-07-kimi-embeddings/results/followup
```

The download script pins Kimi, ARC, CommonsenseQA and WikiText by revision and prints SHA-256 hashes of the inputs. The original LFM weights stay on disk. The evaluator passes a separate input table to LFM's unmodified convolution and attention blocks and uses the native output head for scoring. Only the original LFM checkpoint and a compiled input table would be needed to serve this variant. The experiment rebuilds the table in memory.

The per-question file records the subset, ARC ID, and zero-based correct choice. Each condition stores the chosen index and the natural-log probability of the correct choice after normalizing over the offered letters. The summary gives an unadjusted 95% paired question-bootstrap interval for each comparison. The interval is conditional on this alignment, split of vocabulary rows and fixed prompt.
