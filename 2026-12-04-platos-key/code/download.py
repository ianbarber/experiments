"""Download the pinned inference files into local scratch. Resume large transfers."""

import argparse
import concurrent.futures
import json
import subprocess
import urllib.request
from pathlib import Path

MODELS = {
    "lfm": ("LiquidAI/LFM3-1.7B-Base", "52affabf8b04f9e77dda82287582feff984472a0"),
    "qwen": ("Qwen/Qwen3.5-2B-Base", "b1485b2fa6dfa1287294f269f5fb618e03d52d7c"),
    "mamba": ("state-spaces/mamba-1.4b-hf", "6e46eae61c27280517feef46f536d16b91076f08"),
    "large": ("Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0"),
    "llada": ("GSAI-ML/LLaDA-8B-Base", "0f2787f2d87eac5eed8a087d5ecd24277e6255b2"),
}
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("models", nargs="+", choices=MODELS)
    args = parser.parse_args()
    jobs = []
    for model in args.models:
        repo, rev = MODELS[model]
        directory = args.directory / model
        directory.mkdir(exist_ok=True, parents=True)
        info = json.load(
            urllib.request.urlopen(
                f"https://huggingface.co/api/models/{repo}/revision/{rev}"
            )
        )
        for item in info["siblings"]:
            name = item["rfilename"]
            if "/" in name or not name.endswith(
                (".json", ".safetensors", ".py", ".txt", ".model")
            ):
                continue
            jobs.append(
                (
                    f"https://huggingface.co/{repo}/resolve/{rev}/{name}",
                    directory / name,
                )
            )

    def fetch(job):
        url, path = job
        if path.exists():
            return
        tmp = path.with_suffix(path.suffix + ".part")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "4", "-C", "-", "-o", str(tmp), url],
            check=True,
        )
        tmp.rename(path)
        print(path.name, path.stat().st_size, flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch, jobs))
