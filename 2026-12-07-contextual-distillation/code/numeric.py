"""Evaluate frozen adapters on a different free-response task, numerical DROP."""

import json
import random
import re
from urllib.request import urlopen

import pyarrow.parquet as pq
import torch
from data import RESULTS, WEIGHTS, WORK, save
from student import Adapter, adapt
from transformers import AutoModelForCausalLM, AutoTokenizer

WORDS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
]
URL = "https://huggingface.co/datasets/ucinlp/drop/resolve/95cda593fae71b60b5b19f82de3fcf3298c1239c/data/validation-00000-of-00001.parquet"


def as_number(s):
    text = s.strip().lower().rstrip(".").strip()
    if text in WORDS:
        return int(WORDS.index(text))
    if re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.0+)?", text):
        return int(text.replace(",", "").split(".")[0])
    return None


def select():
    path = WORK / "drop.parquet"
    if not path.exists():
        with urlopen(URL, timeout=90) as r:
            path.write_bytes(r.read())
    rows = pq.read_table(path).to_pylist()
    random.Random(42).shuffle(rows)
    selected = []
    squad = {x["context"].strip() for x in json.loads((WORK / "rows.json").read_text())}
    seen = set()
    for r in rows:
        a = r["answers_spans"]
        if (
            r["section_id"] in seen
            or r["passage"].strip() in squad
            or not 35 <= len(r["passage"].split()) <= 180
            or set(a["types"]) != {"number"}
            or len(set(a["spans"])) != 1
            or as_number(a["spans"][0]) is None
        ):
            continue
        seen.add(r["section_id"])
        selected.append(r)
        if len(selected) == 192:
            break
    assert len(selected) == 192
    return sorted(selected, key=lambda r: len(r["passage"]))


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    rows = select()
    tok = AutoTokenizer.from_pretrained(
        WEIGHTS / "lfm", padding_side="left", local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        WEIGHTS / "lfm", device_map="cuda", dtype=torch.bfloat16, local_files_only=True
    ).eval()
    results = {r["query_id"]: {} for r in rows}
    style = {r["query_id"]: {} for r in rows}
    raw = {}
    for name in ["native"] + [
        f"{mode}_{seed}"
        for seed in (42, 43)
        for mode in ("answers", "aligned", "shuffled")
    ]:
        adapter = None
        if name != "native":
            adapter = Adapter(model.config.hidden_size).cuda()
            adapter.load_state_dict(
                torch.load(WORK / f"adapter_{name}.pt", weights_only=True)
            )
        with adapt(model, adapter):
            for off in range(0, len(rows), 16):
                batch = rows[off : off + 16]
                prompts = [
                    f"Read this passage and answer with a number.\n{r['passage']}\n\n{r['question']}\nNumber:"
                    for r in batch
                ]
                x = tok(
                    prompts, add_special_tokens=False, padding=True, return_tensors="pt"
                ).to("cuda")
                y = model.generate(
                    **x,
                    max_new_tokens=16,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                )
                texts = tok.batch_decode(
                    y[:, x.input_ids.shape[1] :], skip_special_tokens=True
                )
                for r, text in zip(batch, texts):
                    line = next((s.strip() for s in text.splitlines() if s.strip()), "")
                    gold = as_number(r["answers_spans"]["spans"][0])
                    parsed = as_number(line)
                    results[r["query_id"]][name] = int(parsed == gold)
                    token = re.search(
                        r"(?<![\w.])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?![\w]|\.\d)|\b(?:"
                        + "|".join(WORDS)
                        + r")\b",
                        line.lower(),
                    )
                    first = as_number(token.group()) if token else None
                    style[r["query_id"]][name] = [
                        int(parsed is not None),
                        int(first == gold),
                    ]
                    raw[(r["query_id"], name)] = text
        print(name, sum(v[name] for v in results.values()), flush=True)
    save(RESULTS / "numeric.json", results)
    save(RESULTS / "numeric_style.json", style)
    torch.save(raw, WORK / "drop_raw.pt")


if __name__ == "__main__":
    main()
