# Reproduce the attention swap

Run the commands in this directory. The five checkpoints are small enough to train locally. To inspect the analysis with no training, start with the saved CSVs. The default output folders are ignored by Git and leave the published evidence untouched.

## Environment

I used Python 3.12.12 on Linux, PyTorch 2.15.0 with CUDA 13.2, and local-3090 (24 GiB). The requirements pin the package versions used here. Install a PyTorch build compatible with your device. The scripts use CUDA when available and also support CPU. The input builder uses curl with HTTP range support.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
python -m unittest -v
```

## Recalculate the published figure and estimates

This step needs no GPU, checkpoints or network access after installation.

```bash
mkdir -p _output/from_csv
cp ../results/places.csv _output/from_csv/
python analyze.py --results _output/from_csv --images _output/from_csv
cmp ../results/summary.csv _output/from_csv/summary.csv
```

## Train and evaluate from scratch

```bash
python corpus.py
python train.py
python evaluate.py --check-only
python evaluate.py
python analyze.py
```

- `corpus.py` fetches about 385 MB of verified byte ranges from a [pinned SmolLM-Corpus shard](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/tree/3ba9d605774198c5868892d7a8deda78031a781f/fineweb-edu-dedup) and the [national places file](https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2024_Gazetteer/2024_Gaz_place_national.zip). It keeps the inputs in `_cache/`. It checks hashes of the tokenizer and arrays before training. Source terms are described on the [SmolLM-Corpus dataset card](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus).
- `train.py` builds five varied-wording models and writes `_weights/{seed}.pt`. Each seed starts from scratch. For a single model use `python train.py --seeds 11 --out _output/pilot`. The script refuses to replace a checkpoint. To resume a partial set, supply only the missing seeds.
- `evaluate.py` requires the complete set of five weights. Use `--weights DIR` to select a different input directory. The checks compare native and explicit attention, replaying the recipient's own rows, and a separate test that copies entire attention outputs. The last test should reproduce the familiar logits because both last tokens are identical. Only the probability rows move in the scientific interventions. `--check-only` runs the checks and eligibility gates before the sweep. The full command repeats them, then measures the patches.
- `analyze.py` reads the new `_output/places.csv` and writes `summary.csv` and `rescue.png` in the same directory. For matched hardware, compare the new place scores with `../results/places.csv`. Kernel choice, precision and version differences can change training trajectories. Serialized checkpoint hashes identify the original files and may differ after saving equal tensors under new filenames.

## Input and training details

The first 128,000 rows are whitespace-normalized and deduplicated by case-folded document text. A hash of the hostname reserves evaluation splits. I retained the place panel from an earlier passage experiment so the same trained models could be tested here. A place had to occur with one qualifying state, match the gazetteer and have independent sources across four hosts after filtering. The selection rejects overlapping eight-word spans between candidate prefixes. The source passages determine eligibility only. The training sentences are synthetic. The 16,384 background excerpts exclude candidate hosts and place names. A byte-level tokenizer learned from 4,096 background excerpts gets 50 additional single-token state labels, for 3,072 tokens in all.

Each update predicts 128 next tokens in each of 60 windows, using cross-entropy. The four training forms in `train.py` have equal token counts for a given name. An insertion follows a period in a fresh crop without another explicit state token. The original random stream includes draws for an earlier sampling comparison. The script preserves those draws to reproduce the same windows. The models have no dropout. The first three phases below share an optimizer.

| Steps | Fact windows per batch | Additional exposures per place |
|---|---:|---:|
| 1–1,024 | 0 | 0 |
| 1,025–2,048 | 6 | 48 |
| 2,049–2,560 | 3 | 12 |
| 2,561–3,584 | 48 | 384 |

AdamW uses betas 0.9 and 0.95, weight decay 0.1 and gradient norm clipping at 1. The learning rate follows a cosine schedule from 0.001 to 0.0000001 through step 2,560. At step 2,561 I reset the optimizer and use cosine decay from 0.0005 to 0.00001. Training uses BF16 autocast on supported CUDA devices. The patching passes use FP32. Each final model has seen 27,525,120 prediction targets.

## Evidence files

| CSV | Unit and fields |
|---|---|
| `checks.csv` | One row per seed. Checkpoint SHA-256, eligible counts and maximum logit differences for native attention, self patch and full-output check. |
| `places.csv` | One row per seed and zero-based index into the rebuilt `_cache/panel.json`. Donor counts and eligibility flags precede each condition's scores. |
| `summary.csv` | One row per cohort, metric and comparison. A blank `minus` means the condition alone. Otherwise subtract that condition within each seed. `n` counts model–place cases. `lo` and `hi` are the two-sided 95% Student interval over five seeds. |

The `state` and `full` fields score top choice among the 50 states and full vocabulary respectively. Multiply by 100 for percentages. `logp` is the true state's natural log probability under the whole vocabulary. Other-place entries are means of separate interventions within each recipient. `miss` requires a trained success and rewrite failure. `matched_miss` also requires an eligible correct other donor. `other_correct` is blank when no other donor succeeded. Repeated prompts and donor pairs do not count as independent seeds.
