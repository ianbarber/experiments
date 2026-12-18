# Reproducing the product catalog experiment

Run the commands from this directory. To explore the original runs without installing anything, download [the replay](../results/replay.html) and open it in a browser. The HTML file contains all the data it needs. Select a seed, choose a group and drag the slider. The two example prompts for each seed were fixed before training.

## Environment

I used Python 3.12.12 on Linux, PyTorch 2.15.0 with CUDA 13.2, NumPy 2.5.5 and Matplotlib 3.11.2 on local-3090. The model trains with BF16 autocast on supported CUDA devices. CPU execution uses FP32 and is slower. Use a PyTorch build compatible with your device. Hardware, kernels and package versions can change the training trajectory.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
python -m unittest -v
```

## Recalculate the figures and estimates without training

This needs only NumPy and Matplotlib. The inputs are [curves.csv](../results/curves.csv), [isolated.csv](../results/isolated.csv) and [settings.json](../results/settings.json). The script writes to a separate directory by default.

```bash
python report.py
cmp ../results/summary.csv _output/from_csv/results/summary.csv
cmp ../results/estimates.csv _output/from_csv/results/estimates.csv
```

The two plots are in `_output/from_csv/images/`. The standalone replay also contains two example predictions per evaluation. Regenerating those requires the training run.

## Train and evaluate

The catalog is generated in memory from the seed and the vocabulary in [catalog.py](catalog.py). No dataset downloads or pretrained weights are required. Choose either command.

```bash
./replicate.sh 11    # one paired comparison
./replicate.sh       # all five pairs, seeds 11, 22, 33, 44, 55
```

Each invocation writes a timestamped directory under `_output/`. For a specific destination use `OUT=_output/my_run ./replicate.sh 11`. Training refuses to replace an existing run directory. One model took about 46 seconds on local-3090. Allow roughly nine minutes for all ten runs plus evaluation. The script prints the path to the new offline replay.

| Script | What it does |
|---|---|
| [train.py](train.py) | Writes `runs/{schedule}-{seed}/` under the chosen destination, including settings, aggregate metrics, two probe histories and `final.pt` at step 5,120 |
| [export.py](export.py) | Checks matched steps and prompts, combines the aggregate evaluations and fills the [HTML template](replay.html) |
| [verify.py](verify.py) | Loads each final checkpoint and scores isolated sentence prefixes for every held-out template, product and field |
| [report.py](report.py) · [figures.py](figures.py) | Summarizes the saved measurements, pairs by seed and draws the plots |

## Model and sampling

[model.py](model.py) implements a causal decoder with four blocks, width 256, four query heads and two key/value heads. It uses pre-RMSNorm, rotary positions, SwiGLU and tied embeddings. The optimizer is AdamW with betas (0.9, 0.95), weight decay 0.1 and gradient norm clipping at 1. The learning rate follows a cosine schedule from 0.001 to 0.0000001 with no ramp. The name `warmup` in the tables refers to restricting which products can be sampled.

Each seed determines a new catalog and initialization. Separate generators use the seed plus one for fixed probes and plus two for training draws. Both schedules draw from 16,384 product IDs with replacement. For the first 512 updates only, `warmup` reduces each draw modulo 2,048. Every batch has 128 records of six shuffled ten-token sentences, plus a leading start token. The training objective averages cross-entropy over all 7,680 prediction targets per update.

## Reading the evidence

- `curves.csv` has one row per evaluation, including step zero. `train_loss` averages the training loss since the preceding check. `known` refers to a fixed sample of 1,024 catalog products and `novel` to 1,024 products that never appear in training. `subset` and `rest` split the catalog sample into 128 and 896 products in both arms.
- `loss` is mean negative log probability of the correct answer in nats. `acc` is top-one accuracy over the full vocabulary. `first` restricts accuracy to the first sentence. `confidence` is mean top probability. `wrong50` is the fraction of all probes that are wrong with top probability above 50%.
- `isolated.csv` separates the two catalog groups and unseen products. For each model the catalog contributes 61,440 early and 430,080 other prompts. The 30,720 unseen prompts are excluded from the catalog score. `summary.csv` pools catalog hits and counts before dividing.
- `summary.csv` also gives final metrics and the first of three consecutive checks reaching each threshold. A missing crossing stays blank. `estimates.csv` reports means, subset-first minus uniform differences and their ranges. The 95% t intervals use five paired seeds and four degrees of freedom. For other sample sizes the interval fields stay empty. Rates use fractions, so a change of 0.1 is ten percentage points.
