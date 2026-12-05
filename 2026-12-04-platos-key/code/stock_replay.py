"""Replay the held-out Qwen recipient trials with the stock Transformers delta-rule implementation."""

from probes import setup
from study import RESULTS, save
from transfer import Study, pairs, score
from transformers.models.qwen3_5 import modeling_qwen3_5

if __name__ == "__main__":
    stock = modeling_qwen3_5.torch_chunk_gated_delta_rule
    for donor in ("lfm", "mamba", "llada"):
        study = Study(donor, "qwen")
        a, b, x, y, fitted, shuffled = setup(study)
        modeling_qwen3_5.torch_chunk_gated_delta_rule = stock
        trials = pairs(study.rows, study.ids, "test", 42, 512)
        d = [i for i, j in trials]
        r = [j for i, j in trials]
        layer = study.rdepth[b]
        native = study.lm.generate(r, [study.rows[i]["answer"] for i in r])
        conditions = {
            "fit": y.restore(x.project(d) @ fitted),
            "shuffle": y.restore(x.project(d) @ shuffled),
            "self_swap": study.rk[d, b],
        }
        outcomes = {
            key: score(study.lm, study.rows, trials, v, layer)
            for key, v in conditions.items()
        }
        save(
            RESULTS / f"stock_{study.tag}.json",
            [
                dict(
                    donor=study.rows[i]["case"],
                    recipient=study.rows[j]["case"],
                    rel=study.rows[i]["rel"],
                    native_own=native[n]["hit"],
                    **{k: v[n]["hit"] for k, v in outcomes.items()},
                )
                for n, (i, j) in enumerate(trials)
            ],
        )
        del study
