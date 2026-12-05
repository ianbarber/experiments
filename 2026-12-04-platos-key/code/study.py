"""Data selection, greedy recall and single-token interventions."""

import argparse
import hashlib
import json
import os
import random
import re
import unicodedata
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Qwen3_5ForConditionalGeneration,
)

ENTRY = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("PLATO_WORK", ENTRY / ".work"))
RESULTS = ENTRY / "results"
torch.set_num_threads(6)


def save(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def normalized(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def partition(subject):
    digest = hashlib.sha256(("42/" + normalized(subject)).encode()).digest()
    value = int.from_bytes(digest[:8], "big") % 100
    return "train" if value < 60 else ("val" if value < 80 else "test")


def prepare(path):
    raw = path.read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f"
    )
    rows, seen = [], set()
    for case in json.loads(raw):
        f = case["requested_rewrite"]
        subj, rel, ans = f["subject"], f["relation_id"], f["target_true"]["str"]
        key = (normalized(subj), rel, normalized(ans))
        if key in seen:
            continue
        seen.add(key)
        pre, post = f["prompt"].split("{}")
        rows.append(
            {
                "case": case["case_id"],
                "subject": subj,
                "prompt": pre + subj + post,
                "template": f["prompt"],
                "start": len(pre),
                "end": len(pre) + len(subj),
                "answer": ans,
                "rel": rel,
                "split": partition(subj),
            }
        )
    rng = random.Random(42)
    rng.shuffle(rows)
    byrel = defaultdict(list)
    for row in rows:
        byrel[row["rel"]].append(row)
    pilot = [byrel[rel][0] for rel in rng.sample(sorted(byrel), 20)]
    subjects = {normalized(r["subject"]) for r in pilot}
    for r in rows:
        if normalized(r["subject"]) in subjects:
            r["split"] = "pilot"
    save(WORK / "rows.json", rows)
    save(WORK / "pilot_ids.json", [rows.index(r) for r in pilot])


def readrows():
    return json.loads((WORK / "rows.json").read_text())


class LM:
    def __init__(self, name, rows):
        self.name = name
        path = WORK / "weights" / name
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
        settings = {
            "dtype": torch.bfloat16,
            "device_map": "cuda",
            "local_files_only": True,
        }
        if name in ("qwen", "large"):
            from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
            from transformers.models.qwen3_5 import modeling_qwen3_5 as q

            def short_scan(query, key, value, **kw):
                fields = (
                    "g",
                    "beta",
                    "initial_state",
                    "output_final_state",
                    "use_qk_l2norm_in_kernel",
                    "cu_seqlens",
                )
                return fused_recurrent_gated_delta_rule(
                    query, key, value, **{k: kw[k] for k in fields if k in kw}
                )

            q.torch_chunk_gated_delta_rule = short_scan
            if name == "large":
                from transformers import BitsAndBytesConfig

                settings["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
            self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
                path, **settings
            ).eval()
            self.body = self.model.model.language_model
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                path, trust_remote_code=False, **settings
            ).eval()
            self.body = self.model.backbone if name == "mamba" else self.model.model
        self.layers = self.body.layers
        self.depths = [int(len(self.layers) * i / 8 + 0.5) for i in range(1, 5)]
        self.width = self.model.lm_head.in_features
        self.batch = int(
            os.environ.get("PLATO_BATCH", "24" if name in ("mamba", "large") else "64")
        )
        self.rows = rows
        self.inputs, self.pos = tokenize(self.tok, rows)
        print(
            name,
            self.depths,
            "width",
            self.width,
            "valid spans",
            sum(p >= 0 for p in self.pos),
            flush=True,
        )

    def forward(self, ids):
        lengths = torch.tensor([len(x) for x in ids], device="cuda")
        tokens = torch.tensor(
            [x + [0] * (max(map(len, ids)) - len(x)) for x in ids], device="cuda"
        )
        state = self.body(input_ids=tokens, use_cache=False).last_hidden_state
        last = state[torch.arange(len(ids), device="cuda"), lengths - 1]
        return (
            self.model.lm_head(last.to(self.model.lm_head.weight.dtype))
            .argmax(-1)
            .tolist()
        )

    @torch.inference_mode()
    def generate(
        self, indices, targets=None, capture=None, depth=None, vectors=None, raw=False
    ):
        # Right padding, gather at each real end. Recompute the prefix each step,
        # reapplying the identical subject patch before subsequent blocks run.
        results = [None] * len(indices)
        order = sorted(range(len(indices)), key=lambda i: len(self.inputs[indices[i]]))
        for offset in range(0, len(order), self.batch):
            active = order[offset : offset + self.batch]
            gen = {i: [] for i in active}
            for step in range(16):
                ids = [self.inputs[indices[i]] + gen[i] for i in active]
                positions = torch.tensor(
                    [self.pos[indices[i]] for i in active], device="cuda"
                )
                batch = torch.arange(len(active), device="cuda")
                with ExitStack() as stack:
                    if capture is not None and step == 0:
                        for slot, layer in enumerate(self.depths):

                            def extract(
                                mod,
                                args,
                                out,
                                slot=slot,
                                active=active,
                                batch=batch,
                                positions=positions,
                            ):
                                capture[[indices[i] for i in active], slot] = (
                                    out[batch, positions].float().cpu().numpy()
                                )

                            stack.callback(
                                self.layers[layer - 1]
                                .register_forward_hook(extract)
                                .remove
                            )
                    if vectors is not None:
                        vec = torch.as_tensor(vectors[active], device="cuda")

                        def patch(
                            mod, args, out, batch=batch, positions=positions, vec=vec
                        ):
                            out[batch, positions] = vec.to(out.dtype)

                        stack.callback(
                            self.layers[depth - 1].register_forward_hook(patch).remove
                        )
                    next_tokens = self.forward(ids)
                keep = []
                for i, tok in zip(active, next_tokens):
                    gen[i].append(tok)
                    output = self.tok.decode(
                        gen[i],
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )
                    end = tok == self.tok.eos_token_id or step == 15
                    if raw:
                        if end:
                            results[i] = output
                        else:
                            keep.append(i)
                        continue
                    target = targets[i]
                    verdict = match(output, target, end)
                    if verdict is None:
                        keep.append(i)
                    else:
                        results[i] = {"hit": verdict, "text": output}
                active = keep
                if not active:
                    break
        return results


def tokenize(tok, rows):
    inputs, positions = [], []
    for k in range(0, len(rows), 512):
        chunk = rows[k : k + 512]
        enc = tok(
            [r["prompt"] for r in chunk],
            return_offsets_mapping=True,
            add_special_tokens=False,
        )
        for r, ids, offsets in zip(chunk, enc.input_ids, enc.offset_mapping):
            subject = [
                i for i, (a, b) in enumerate(offsets) if a < r["end"] and b > r["start"]
            ]
            pos = subject[-1] if subject else -1
            if pos >= len(ids) - 1 or (pos >= 0 and offsets[pos][1] > r["end"]):
                pos = -1
            inputs.append(ids)
            positions.append(pos)
    return inputs, positions


def match(text, target, end):
    # Preserve trailing whitespace as evidence of a completed word.
    s = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).lstrip()
    target = normalized(target)
    candidates = [target] + [f"{article} {target}" for article in ("the", "a", "an")]
    for answer in candidates:
        if (
            s.startswith(answer)
            and len(s) > len(answer)
            and not (s[len(answer)].isalnum() or s[len(answer)] == "_")
        ):
            return True
        if end and s == answer:
            return True
    if not end and any(answer.startswith(s) for answer in candidates):
        return None
    return False


def save_pilot(name, records):
    # Keep free-form completions in scratch and publish the evidence by case ID.
    save(WORK / f"pilot_raw_{name}.json", records)
    save(
        RESULTS / f"pilot_{name}.json",
        [
            {
                "case": r["case"],
                "answer": r["answer"],
                "literal_hit": match(r["output"], r["answer"], True),
            }
            for r in records
        ],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "pilot", "screen"])
    parser.add_argument("name")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(Path(args.name))
        return
    rows = readrows()
    lm = LM(args.name, rows)
    if args.mode == "pilot":
        ids = json.loads((WORK / "pilot_ids.json").read_text())
        texts = lm.generate(ids, raw=True)
        save_pilot(
            args.name,
            [
                {
                    **{
                        key: rows[i][key]
                        for key in ("case", "prompt", "subject", "answer", "rel")
                    },
                    "subject_end_token": lm.tok.decode(lm.inputs[i][lm.pos[i]]),
                    "output": text,
                }
                for i, text in zip(ids, texts)
            ],
        )
        return
    scan(lm, args.name, rows)


def scan(lm, name, rows):
    ids = [i for i, r in enumerate(rows) if r["split"] != "pilot" and lm.pos[i] >= 0]
    if name in ("large", "llada"):
        small = [
            json.loads((WORK / f"native_{m}.json").read_text()) for m in ("lfm", "qwen")
        ]
        ids = [i for i in ids if all(str(i) in s and s[str(i)]["hit"] for s in small)]
    path = WORK / f"native_{name}.json"
    native = json.loads(path.read_text()) if path.exists() else {}
    keys_path = WORK / f"keys_{name}.npy"
    if native and not keys_path.exists():
        raise ValueError(f"Missing key array for saved {name} screening decisions")
    keys = np.lib.format.open_memmap(
        keys_path,
        mode="r+" if keys_path.exists() else "w+",
        dtype=np.float16,
        shape=(len(rows), len(lm.depths), lm.width),
    )
    ids = [i for i in ids if str(i) not in native]
    for chunk in range(0, len(ids), 512):
        part = ids[chunk : chunk + 512]
        outputs = lm.generate(part, [rows[i]["answer"] for i in part], capture=keys)
        native.update({str(i): r for i, r in zip(part, outputs)})
        keys.flush()
        save(path, native)
        print(
            name,
            len(native),
            "correct",
            sum(r["hit"] for r in native.values()),
            flush=True,
        )


if __name__ == "__main__":
    main()
