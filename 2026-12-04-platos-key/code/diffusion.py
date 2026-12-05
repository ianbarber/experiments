"""First-pass subject keys with a fixed eight-mask canvas and deterministic full denoising."""

import json
import sys
from collections import defaultdict
from contextlib import ExitStack

import torch
from safetensors import safe_open
from study import WORK, match, readrows, save_pilot, scan, tokenize
from transformers import PreTrainedTokenizerFast


class Diffusion:
    def __init__(self, rows):
        path = WORK / "weights" / "llada"
        self.tok = PreTrainedTokenizerFast.from_pretrained(path)
        self.inputs, self.pos = tokenize(self.tok, rows)
        sys.path.insert(0, str(path.parent))
        from dataclasses import fields

        from llada.configuration_llada import ModelConfig
        from llada.modeling_llada import LLaDAModel

        config = json.loads((path / "config.json").read_text())
        kw = {f.name: config[f.name] for f in fields(ModelConfig) if f.name in config}
        kw["init_device"] = "meta"
        self.model = LLaDAModel(ModelConfig(**kw), init_params=False).eval()
        # Load exactly the pinned author's model, bypassing the legacy HF wrapper.
        params = {}
        for shard in sorted(path.glob("*.safetensors")):
            with safe_open(shard, framework="pt", device="cpu") as weights:
                for k in weights.keys():  # noqa: SIM118 -- safe_open provides keys()
                    params[k.removeprefix("model.")] = weights.get_tensor(k).to(
                        "cuda", torch.bfloat16
                    )
        self.model.load_state_dict(params, strict=True, assign=True)
        self.depths = [4, 8, 12, 16]
        self.width = config["d_model"]
        self.mask = config["mask_token_id"]

    @torch.inference_mode()
    def generate(self, indices, targets=None, capture=None, raw=False):
        results = [None] * len(indices)
        groups = defaultdict(list)
        for n, i in enumerate(indices):
            groups[len(self.inputs[i])].append(n)
        for length, items in groups.items():
            for start in range(0, len(items), 24):
                ns = items[start : start + 24]
                ids = [indices[n] for n in ns]
                tokens = torch.tensor(
                    [self.inputs[i] + [self.mask] * 8 for i in ids], device="cuda"
                )
                batch = torch.arange(len(ns), device="cuda")
                positions = torch.tensor([self.pos[i] for i in ids], device="cuda")
                for step in range(8):
                    with ExitStack() as stack:
                        if capture is not None and step == 0:
                            for slot, layer in enumerate(self.depths):

                                def extract(
                                    mod,
                                    args,
                                    out,
                                    slot=slot,
                                    ids=ids,
                                    batch=batch,
                                    positions=positions,
                                ):
                                    capture[ids, slot] = (
                                        out[0][batch, positions].float().cpu().numpy()
                                    )

                                stack.callback(
                                    self.model.transformer.blocks[layer - 1]
                                    .register_forward_hook(extract)
                                    .remove
                                )
                        logits = (
                            self.model(tokens, use_cache=False)
                            .logits[:, length:]
                            .float()
                        )
                    # Fill the most confident uncommitted position. Mask itself
                    # is an input sentinel and cannot be a lexical answer.
                    logits[:, :, self.mask] = -torch.inf
                    best = logits.argmax(-1)
                    prob = logits.softmax(-1).gather(-1, best.unsqueeze(-1)).squeeze(-1)
                    pos = prob.masked_fill(
                        tokens[:, length:] != self.mask, -torch.inf
                    ).argmax(-1)
                    tokens[batch, length + pos] = best[batch, pos]
                for n, seq in zip(ns, tokens[:, length:].tolist()):
                    if self.tok.eos_token_id in seq:
                        seq = seq[: seq.index(self.tok.eos_token_id)]
                    text = self.tok.decode(
                        seq,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )
                    results[n] = (
                        text
                        if raw
                        else {"hit": match(text, targets[n], True), "text": text}
                    )
        return results


if __name__ == "__main__":
    rows = readrows()
    model = Diffusion(rows)
    ids = json.loads((WORK / "pilot_ids.json").read_text())
    save_pilot(
        "llada",
        [
            {
                "case": rows[i]["case"],
                "prompt": rows[i]["prompt"],
                "answer": rows[i]["answer"],
                "output": s,
            }
            for i, s in zip(ids, model.generate(ids, raw=True))
        ],
    )
    scan(model, "llada", rows)
