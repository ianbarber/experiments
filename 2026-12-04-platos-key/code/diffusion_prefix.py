"""Does allowing the diffusion donor to see the suffix explain transfer?"""

import gc
from collections import defaultdict
from contextlib import ExitStack

import numpy as np
import torch
from diffusion import Diffusion
from probes import selected
from study import RESULTS, WORK, readrows, save
from transfer import Coordinates, Study, overlap, pairs, rotation, score


@torch.inference_mode()
def extract():
    rows = readrows()
    ids = overlap(["llada", "qwen"])
    donor = Diffusion(rows)
    groups = defaultdict(list)
    for i in ids:
        groups[donor.pos[i] + 1].append(i)
    keys = np.lib.format.open_memmap(
        WORK / "prefix_keys.npy",
        mode="w+",
        dtype=np.float16,
        shape=(len(rows), 4, donor.width),
    )
    for length, group in groups.items():
        for chunk in range(0, len(group), 24):
            batch = group[chunk : chunk + 24]
            tokens = torch.tensor(
                [donor.inputs[i][:length] + [donor.mask] * 8 for i in batch],
                device="cuda",
            )
            with ExitStack() as stack:
                for slot, depth in enumerate(donor.depths):

                    def take(mod, args, out, slot=slot, batch=batch, length=length):
                        keys[batch, slot] = out[0][:, length - 1].float().cpu().numpy()

                    stack.callback(
                        donor.model.transformer.blocks[depth - 1]
                        .register_forward_hook(take)
                        .remove
                    )
                donor.model(tokens, use_cache=False)
    keys.flush()


if __name__ == "__main__":
    extract()
    gc.collect()
    torch.cuda.empty_cache()
    st = Study("llada", "qwen")
    a, b = selected(st)
    xx = Coordinates(np.load(WORK / "prefix_keys.npy", mmap_mode="r"), st.train, a, 256)
    yy = Coordinates(st.rk, st.train, b, 256)
    R = rotation(xx, yy)
    data = {}
    for seed in (42, 43):
        p = pairs(st.rows, st.ids, "test", seed, 512)
        ids = [i for i, j in p]
        out = score(st.lm, st.rows, p, yy.restore(xx.project(ids) @ R), st.rdepth[b])
        data[str(seed)] = [
            {
                "donor": st.rows[i]["case"],
                "recipient": st.rows[j]["case"],
                "rel": st.rows[i]["rel"],
                "prefix": v["hit"],
            }
            for (i, j), v in zip(p, out)
        ]
    save(RESULTS / "diffusion_prefix.json", data)
