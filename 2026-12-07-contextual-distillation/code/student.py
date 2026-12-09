"""Train otherwise identical adapters with answer-only, aligned or shuffled supervision."""

import argparse
import json
import random
from collections import defaultdict
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F
from data import RESULTS, WEIGHTS, WORK, prompt, save, scores
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


class Adapter(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.down = nn.Linear(width, 64, bias=False)
        self.up = nn.Linear(64, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden):
        x = hidden.float()
        scale = x.square().mean(-1, keepdim=True).clamp_min(1e-9).sqrt()
        delta = self.up(F.gelu(self.down(x / scale))) * scale
        return hidden + delta.to(hidden.dtype)


@contextmanager
def adapt(model, adapter):
    hook = (
        model.model.layers[11].register_forward_hook(lambda mod, args, x: adapter(x))
        if adapter is not None
        else None
    )
    try:
        yield
    finally:
        if hook is not None:
            hook.remove()


def relationships(states):
    z = F.normalize(states.float() - states.float().mean(dim=0), dim=-1)
    i, j = torch.triu_indices(len(z), len(z), offset=1, device=z.device)
    v = (z @ z.T)[i, j]
    return F.normalize(v - v.mean(), dim=0)


def correlation(a, b):
    return relationships(a) @ relationships(b)


def teacher_cache(row):
    return torch.load(WORK / "teacher" / (row["id"] + ".pt"), weights_only=True)


def training_set(rows, tok):
    items = []
    for row in rows:
        if row["split"] != "train":
            continue
        teacher = teacher_cache(row)
        if not teacher["answer"]:
            continue
        prefix = tok.encode(prompt(row), add_special_tokens=False)
        full = tok.encode(
            prompt(row) + " " + teacher["answer"] + "\n", add_special_tokens=False
        )
        assert full[: len(prefix)] == prefix
        items.append((row, full, len(prefix), teacher["state"]))
    return items


def permute(items, seed):
    groups = defaultdict(list)
    for idx, (r, *_) in enumerate(items):
        first = r["question"].lower().split()[0]
        groups[
            first
            if first in ("what", "who", "where", "when", "how", "which", "why")
            else "other"
        ].append(idx)
    rng = random.Random(seed)
    perm = list(range(len(items)))
    for group in groups.values():
        if len(group) < 2:
            raise ValueError("Question group too small for a derangement")
        rng.shuffle(group)
        for a, b in zip(group, group[1:] + group[:1]):
            perm[a] = b
    return perm


def fit(model, tok, items, mode, seed):
    torch.manual_seed(seed)
    adapter = Adapter(model.config.hidden_size).cuda()
    params = list(adapter.parameters())
    opt = torch.optim.AdamW(params, lr=0.001, weight_decay=0.01)
    targets = torch.stack([r[3] for r in items]).cuda()
    index = permute(items, seed) if mode == "shuffled" else list(range(len(items)))
    rng = random.Random(seed)
    history = []
    with adapt(model, adapter):
        for epoch in range(2):
            order = list(range(len(items)))
            rng.shuffle(order)
            for offset in range(0, len(order), 16):
                ix = order[offset : offset + 16]
                if len(ix) < 3:
                    raise ValueError("Relational loss requires at least three examples")
                tokens = [items[i][1] for i in ix]
                lengths = [items[i][2] for i in ix]
                maxlen = max(map(len, tokens))
                ids = torch.tensor(
                    [s + [tok.pad_token_id] * (maxlen - len(s)) for s in tokens],
                    device="cuda",
                )
                batch = torch.arange(len(ix), device="cuda")
                positions = torch.tensor(lengths, device="cuda") - 1
                feat = []
                hook = model.model.layers[15].register_forward_hook(
                    lambda mod, args, out, feat=feat, batch=batch, positions=positions: (
                        feat.append(out[batch, positions])
                    )
                )
                try:
                    hidden = model.model(
                        input_ids=ids, use_cache=False
                    ).last_hidden_state
                finally:
                    hook.remove()
                lengths_all = torch.tensor([len(s) for s in tokens], device="cuda")
                pos = torch.arange(maxlen - 1, device="cuda")[None, :]
                mask = (pos >= positions[:, None]) & (pos < lengths_all[:, None] - 1)
                logits = model.get_output_embeddings()(hidden[:, :-1][mask]).float()
                losses = F.cross_entropy(logits, ids[:, 1:][mask], reduction="none")
                ans = (losses / mask.sum(1)[:, None].expand_as(mask)[mask]).sum() / len(
                    ix
                )
                rel = correlation(feat[0], targets[[index[i] for i in ix]])
                loss = ans if mode == "answers" else ans + 1 - rel
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grad = nn.utils.clip_grad_norm_(params, 1.0)
                if not torch.isfinite(grad):
                    raise ValueError("Non-finite gradient")
                opt.step()
                history.append([ans.item(), rel.item(), grad.item()])
            print(
                seed,
                mode,
                "epoch",
                epoch + 1,
                "mean loss and corr",
                np.mean(history[-((len(order) + 15) // 16) :], axis=0)[:2],
                flush=True,
            )
    torch.save(adapter.state_dict(), WORK / f"adapter_{mode}_{seed}.pt")
    return adapter, history


@torch.inference_mode()
def evaluate(model, tok, rows, adapter, name):
    test = [r for r in rows if r["split"] == "test"]
    teacher_states = torch.stack([teacher_cache(r)["state"] for r in test])
    geometry = None
    public = {r["id"]: {} for r in test}
    raw = {}
    with adapt(model, adapter):
        for alt in (False, True):
            order = sorted(
                range(len(test)),
                key=lambda j: len(test[j]["context"]) + len(test[j]["question"]),
            )
            states = {}
            for off in range(0, len(order), 16):
                ix = order[off : off + 16]
                x = tok(
                    [prompt(test[j], alt) for j in ix],
                    padding=True,
                    add_special_tokens=False,
                    return_tensors="pt",
                ).to("cuda")
                captured = []

                def record(mod, args, out, captured=captured):
                    if not captured:
                        captured.append(out[:, -1].detach().cpu().float())

                hook = model.model.layers[15].register_forward_hook(record)
                try:
                    seq = model.generate(
                        **x,
                        max_new_tokens=16,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=tok.pad_token_id,
                    )
                finally:
                    hook.remove()
                texts = tok.batch_decode(
                    seq[:, x.input_ids.shape[1] :], skip_special_tokens=True
                )
                for j, text, vector in zip(ix, texts, captured[0]):
                    answer = next(
                        (s.strip() for s in text.splitlines() if s.strip()), ""
                    )
                    row = test[j]
                    key = "alternate" if alt else "original"
                    public[row["id"]][key] = scores(answer, row["refs"])
                    raw[(row["id"], key)] = text
                    states[j] = vector
            if not alt:
                student_states = torch.stack([states[j] for j in range(len(test))])
                geometry = correlation(student_states, teacher_states).item()
                torch.save(student_states.half(), WORK / f"heldout_{name}.pt")
    torch.save(raw, WORK / f"raw_{name}.pt")
    return {"geometry": geometry, "trials": public}


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "modes",
        nargs="*",
        default=["native", "answers", "aligned", "shuffled"],
        choices=["native", "answers", "aligned", "shuffled"],
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    tok = AutoTokenizer.from_pretrained(
        WEIGHTS / "lfm", padding_side="left", local_files_only=True
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            WEIGHTS / "lfm",
            device_map="cuda",
            dtype=torch.bfloat16,
            local_files_only=True,
        )
        .eval()
        .requires_grad_(False)
    )
    rows = json.loads((WORK / "rows.json").read_text())
    items = training_set(rows, tok)
    for seed in args.seeds:
        for mode in args.modes:
            name = "native" if mode == "native" else f"{mode}_{seed}"
            path = RESULTS / (name + ".json")
            if path.exists():
                continue
            adapter, trace = (
                (None, []) if mode == "native" else fit(model, tok, items, mode, seed)
            )
            result = evaluate(model, tok, rows, adapter, name)
            result.update(training_examples=len(items), history=trace)
            save(path, result)
            print(
                name,
                "heldout geometry",
                result["geometry"],
                "EM F1",
                np.mean([x["original"] for x in result["trials"].values()], axis=0),
                flush=True,
            )


if __name__ == "__main__":
    main()
