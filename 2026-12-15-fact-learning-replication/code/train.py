"""Train from scratch and log fixed, held-out probes throughout learning."""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from catalog import FIELDS, VALUES, Catalog
from model import Decoder


def sample_items(size, active, batch, generator, device):
    # Shared random numbers give paired schedules identical draws after expansion.
    return torch.randint(size, (batch,), generator=generator, device=device) % active


@torch.inference_mode()
def evaluate(model, catalog, probes, n, subset):
    docs, ids = probes
    # Each ten-word sentence ends in "value .". Index the preceding logit,
    # counting the initial BOS. All predictions use the full vocabulary.
    positions = torch.arange(
        catalog.length - 2, docs.size(1) - 2, catalog.length, device=docs.device
    )
    logits = torch.cat([model(b[:, :-1], positions) for b in docs.split(256)]).float()
    target = docs[:, positions + 1]
    logp = logits.log_softmax(-1)
    losses = -logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    best, prediction = logp.max(-1)
    correct = (prediction == target).float()
    conf = best.exp()
    wrong = (conf > 0.5) & (prediction != target)
    metrics = {}
    for name, s in (("known", slice(0, n)), ("novel", slice(n, None))):
        metrics.update(
            {
                f"{name}_loss": losses[s].mean(),
                f"{name}_acc": correct[s].mean(),
                f"{name}_first": correct[s, 0].mean(),
                f"{name}_confidence": conf[s].mean(),
                f"{name}_wrong50": wrong[s].float().mean(),
            }
        )
    for name, mask in (("subset", ids[:n] < subset), ("rest", ids[:n] >= subset)):
        metrics[f"{name}_acc"] = (correct[:n].mean(1) * mask).sum() / mask.sum()
    result = dict(zip(metrics, torch.stack(list(metrics.values())).tolist()))
    # The very first prompt in each panel is fixed before training.
    examples = {}
    for name, index in [("known", 0), ("novel", n)]:
        scores, choices = logp[index, 0].topk(3)
        examples[name] = {
            "prompt": catalog.decode(docs[index, 1 : catalog.length - 1]),
            "answer": catalog.words[target[index, 0].item()],
            "prob": math.exp(-losses[index, 0].item()),
            "top": [(catalog.words[i], p) for i, p in zip(choices.tolist(), scores.exp().tolist())],
        }
    return result, examples


def train(args):
    device = args.device
    torch.manual_seed(args.seed)
    catalog = Catalog(args.items, args.probes, args.seed, device)
    n = args.probes
    subset = args.items // args.factor
    # Proportional, fixed sample from each stratum, with the first example
    # drawn from outside the early subset. No evaluation RNG is used by training.
    g = torch.Generator(device=device).manual_seed(args.seed + 1)
    m = n // args.factor
    ids = torch.cat(
        (
            subset + torch.randperm(args.items - subset, generator=g, device=device)[: n - m],
            torch.randperm(subset, generator=g, device=device)[:m],
            args.items + torch.arange(n, device=device),
        )
    )
    docs, _ = catalog.render(ids, g, held_out=True)
    rng = torch.Generator(device=device).manual_seed(args.seed + 2)
    config = {
        "vocab": len(catalog.words),
        "length": docs.size(1) - 1,
        "width": args.width,
        "layers": args.layers,
    }
    model = Decoder(**config).to(device)
    cuda = device == "cuda"
    bf16 = cuda and torch.cuda.is_bf16_supported()
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1, fused=cuda
    )
    out = Path(args.out) / f"{args.schedule}-{args.seed}"
    out.mkdir(parents=True, exist_ok=False)
    info = dict(
        vars(args),
        model=config,
        parameters=sum(p.numel() for p in model.parameters()),
        baseline=sum(math.log(len(v)) for v in VALUES.values()) / len(FIELDS),
        chance=sum(1 / len(v) for v in VALUES.values()) / len(FIELDS),
        switch=args.warm_steps if args.schedule == "warmup" else 0,
        gpu=torch.cuda.get_device_name() if cuda else None,
        bf16=bf16,
        torch=torch.__version__,
    )
    print(json.dumps(info), flush=True)
    (out / "config.json").write_text(json.dumps(info, indent=2) + "\n")
    start = time.perf_counter()
    with (
        (out / "metrics.csv").open("w", newline="") as file,
        (out / "examples.jsonl").open("w") as examples,
    ):
        running = torch.zeros((), device=device)
        previous = 0
        for step in range(args.steps + 1):
            lr = (
                1e-7
                + (args.lr - 1e-7)
                * (1 + math.cos(math.pi * max(step - 1, 0) / max(args.steps - 1, 1)))
                / 2
            )
            if step:
                active = subset if step <= info["switch"] else args.items
                items = sample_items(args.items, active, args.batch, rng, device)
                tokens, _ = catalog.render(items, rng)
                opt.param_groups[0]["lr"] = lr
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                    logits = model(tokens[:, :-1])
                    loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
                running += loss.detach()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            if step % args.eval_every and step not in (
                5,
                10,
                20,
                30,
                40,
                args.steps,
                args.warm_steps,
            ):
                continue
            model.eval()
            with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                metrics, example = evaluate(model, catalog, (docs, ids), n, subset)
            model.train()
            if not all(math.isfinite(v) for v in metrics.values()):
                raise RuntimeError(f"Nonfinite evaluation at step {step}")
            row = dict(
                step=step,
                tokens=step * args.batch * config["length"],
                lr=lr,
                train_loss=running.item() / (step - previous) if step else None,
                **metrics,
                seconds=time.perf_counter() - start,
            )
            if step == 0:
                log = csv.DictWriter(file, fieldnames=row, lineterminator="\n")
                log.writeheader()
            log.writerow(row)
            file.flush()
            print(json.dumps(dict(step=step, **example)), file=examples, flush=True)
            running.zero_()
            previous = step
            print(
                f"{step:5}  {row['seconds']:6.1f}s   loss {row['known_loss']:.3f}  "
                f"recall {row['known_acc']:6.2%}   first {row['known_first']:6.2%}  "
                f"novel {row['novel_loss']:.3f}   confident errors {row['novel_wrong50']:6.2%}",
                flush=True,
            )
    torch.save(
        {"model": model.state_dict(), "config": config, "words": catalog.words}, out / "final.pt"
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", choices=["uniform", "warmup"], default="uniform")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--items", type=int, default=16384)
    parser.add_argument("--probes", type=int, default=1024, help="per panel")
    parser.add_argument(
        "--factor", type=int, default=8, help="divide catalog size by this during warm-up"
    )
    parser.add_argument("--warm-steps", type=int, default=512)
    parser.add_argument("--steps", type=int, default=5120)
    parser.add_argument("--eval-every", type=int, default=64)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument(
        "--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out", default="runs")
    args = parser.parse_args()
    if (
        args.factor < 2
        or not 0 < args.probes <= args.items
        or args.items % args.factor
        or args.probes % args.factor
    ):
        parser.error(
            "factor must be >= 2 and divide both items and probes, with 0 < probes <= items"
        )
    if min(args.steps, args.eval_every, args.batch, args.layers, args.width, args.lr) <= 0:
        parser.error("training parameters must be positive")
    if args.schedule == "warmup" and not 0 < args.warm_steps < args.steps:
        parser.error("warm-steps must be between 0 and steps")
    return args


if __name__ == "__main__":
    train(parse_args())
