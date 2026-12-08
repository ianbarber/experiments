# Reproduce the Qwen to LFM experiment

From the workspace or experiments repository root, use the earlier [pinned model download script](../../2026-12-04-platos-key/code/download.py) and [Python environment](../../2026-12-04-platos-key/code/requirements.txt). Add PyArrow 26.0.1. The run used Python 3.12 and an RTX 3090. The Qwen checkpoint is converted to NF4 on load, so its downloaded weights require about 52 GiB of disk. Kimi weights are unnecessary here.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r 2026-12-04-platos-key/code/requirements.txt pyarrow==26.0.1
entry=2026-12-07-contextual-distillation
export CONTEXT_WORK="$PWD/$entry/.work"
export PLATO_WEIGHTS="$CONTEXT_WORK/weights"
python 2026-12-04-platos-key/code/download.py "$PLATO_WEIGHTS" lfm large
python "$entry/code/data.py"
python "$entry/code/teacher.py" --pilot
python "$entry/code/teacher.py"
python "$entry/code/student.py" native answers aligned shuffled
python "$entry/code/numeric.py"
python "$entry/code/analyze.py"
python "$entry/code/surface.py"
python "$entry/code/style.py"
```

The teacher cache contains one FP16 vector and the generated text per question. Adapter checkpoints, hidden states and raw generations stay in scratch. The public per-item scores are pairs of normalized exact match and token F1 in each prompt format. Each training trace records answer cross entropy, similarity correlation against the assigned targets, and gradient norm before clipping. Use fresh scratch and remove or relocate old arm result files before changing any setting. The training script skips completed result files.

To reproduce the direct injection after populating the teacher cache and native baseline, use the same environment and paths as above. The map uses the sibling Plato's Key entry’s PCA and scaled Procrustes implementation. The original training and evaluation article splits and greedy scorer are reused.

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python "$entry/code/injection.py"
```
