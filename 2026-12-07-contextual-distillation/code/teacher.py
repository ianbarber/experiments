"""Generate Qwen's answers and cache the pre-answer residual, once per item."""

import argparse
import json

import torch
from data import RESULTS, WEIGHTS, WORK, prompt, save, scores
from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
from transformers import (
    AutoTokenizer,
    BitsAndBytesConfig,
    Qwen3_5ForConditionalGeneration,
)
from transformers.models.qwen3_5 import modeling_qwen3_5


def short_scan(query, key, value, **kwargs):
    names = (
        "g",
        "beta",
        "initial_state",
        "output_final_state",
        "use_qk_l2norm_in_kernel",
        "cu_seqlens",
    )
    return fused_recurrent_gated_delta_rule(
        query, key, value, **{k: kwargs[k] for k in names if k in kwargs}
    )


def first_line(text):
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


@torch.inference_mode()
def main(pilot):
    torch.set_num_threads(4)
    rows = json.loads((WORK / "rows.json").read_text())
    tok = AutoTokenizer.from_pretrained(
        WEIGHTS / "large", padding_side="left", local_files_only=True
    )
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        WEIGHTS / "large",
        device_map="cuda",
        dtype=torch.bfloat16,
        local_files_only=True,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    ).eval()
    modeling_qwen3_5.torch_chunk_gated_delta_rule = short_scan
    layer = model.model.language_model.layers[
        model.config.text_config.num_hidden_layers * 2 // 3 - 1
    ]
    cache = WORK / "teacher"
    cache.mkdir(exist_ok=True)
    ids = [i for i, r in enumerate(rows) if (r["split"] == "pilot") == pilot]
    ids.sort(key=lambda i: len(rows[i]["context"]) + len(rows[i]["question"]))
    for off in range(0, len(ids), 8):
        ix = ids[off : off + 8]
        if all((cache / (rows[i]["id"] + ".pt")).exists() for i in ix):
            continue
        inputs = tok(
            [prompt(rows[i]) for i in ix],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to("cuda")
        feats = []

        def record(mod, args, out, feats=feats):
            if not feats:
                feats.append(out[:, -1].detach().cpu().half().clone())

        hook = layer.register_forward_hook(record)
        try:
            generated = model.generate(
                **inputs,
                max_new_tokens=16,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
            )
        finally:
            hook.remove()
        decoded = tok.batch_decode(
            generated[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
        )
        for i, raw, feat in zip(ix, decoded, feats[0]):
            dest = cache / (rows[i]["id"] + ".pt")
            temp = dest.with_suffix(".part")
            torch.save({"state": feat, "raw": raw, "answer": first_line(raw)}, temp)
            temp.replace(dest)
        if off % 64 == 0:
            print("extracted", off + len(ix), "of", len(ids), flush=True)
    evidence = []
    for i in ids:
        r = rows[i]
        answer = torch.load(cache / (r["id"] + ".pt"))["answer"]
        em, f1 = scores(answer, r["refs"])
        evidence.append(
            {
                "id": r["id"],
                "split": r["split"],
                "em": em,
                "f1": f1,
                "empty": not answer,
            }
        )
    save(RESULTS / ("teacher_pilot.json" if pilot else "teacher_scores.json"), evidence)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    main(p.parse_args().pilot)
