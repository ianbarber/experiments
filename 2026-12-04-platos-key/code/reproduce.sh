#!/usr/bin/env bash
set -euo pipefail
code_dir=$(cd "$(dirname "$0")" && pwd)
export PLATO_WORK=${PLATO_WORK:-"$(dirname "$code_dir")/.work"}
export OPENBLAS_NUM_THREADS=6 OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p "$PLATO_WORK"
python "$code_dir/download.py" "$PLATO_WORK/weights" lfm qwen mamba large llada
curl -fsSL --retry 3 https://rome.baulab.info/data/dsets/counterfact.json -o "$PLATO_WORK/counterfact.json"
curl -fsSL --retry 3 https://raw.githubusercontent.com/mledoze/countries/5d15c0ff8c87ef2f1f8e944093522d4b2de2dd5b/countries.json -o "$PLATO_WORK/countries.json"
export HF_HUB_OFFLINE=1
python "$code_dir/study.py" prepare "$PLATO_WORK/counterfact.json"
for m in lfm qwen mamba; do
    python "$code_dir/study.py" pilot "$m"
    python "$code_dir/study.py" screen "$m"
done
for edge in 'lfm qwen' 'qwen lfm' 'mamba qwen' 'qwen mamba'; do
    read -r donor recipient <<< "$edge"
    python "$code_dir/transfer.py" "$donor" "$recipient"
done
python "$code_dir/diffusion.py"
python "$code_dir/transfer.py" llada qwen
python "$code_dir/transfer.py" lfm qwen --common llada
python "$code_dir/chain.py"
for edge in 'lfm qwen' 'qwen lfm'; do
    read -r donor recipient <<< "$edge"
    python "$code_dir/probes.py" rescue "$donor" "$recipient"
    python "$code_dir/probes.py" geo "$donor" "$recipient"
    python "$code_dir/sensitivity.py" "$donor" "$recipient"
done
for m in qwen lfm mamba; do
    python "$code_dir/sensitivity.py" audit "$m"
done
python "$code_dir/diffusion_prefix.py"
python "$code_dir/study.py" pilot large
python "$code_dir/study.py" screen large
python "$code_dir/transfer.py" large lfm
python "$code_dir/transfer.py" qwen lfm --common large
python "$code_dir/sites.py"
python "$code_dir/stock_replay.py"
python "$code_dir/answer_groups.py"
python "$code_dir/summarize.py"
for step in large lfm eligibility qwen; do
    python "$code_dir/rescue_screen.py" "$step"
done
python "$code_dir/rescue_checks.py"
python "$code_dir/rescue_patch.py"
python "$code_dir/rescue_rank_replay.py"
OPENBLAS_NUM_THREADS=1 python "$code_dir/rescue_analysis.py"
for step in large lfm rescue; do
    python "$code_dir/plain_prose.py" "$step"
done
