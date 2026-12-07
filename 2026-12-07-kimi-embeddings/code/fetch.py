"""Fetch only the Kimi input matrix plus vocabulary and benchmark data."""

import concurrent.futures
import hashlib
import json
import struct
import sys
from pathlib import Path
from urllib.request import Request, urlopen

KIMI = "https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/"
ARC = "https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/"
COMMONSENSE = "https://huggingface.co/datasets/tau/commonsense_qa/resolve/94630fe30dad47192a8546eb75f094926d47e155/data/validation-00000-of-00001.parquet"
WIKITEXT = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet"
scratch = Path(sys.argv[1])
scratch.mkdir(exist_ok=True, parents=True)
tensor = "language_model.model.embed_tokens.weight"


def read_range(url, start, end):
    request = Request(
        f"{url}?range={start}-{end}", headers={"Range": f"bytes={start}-{end}"}
    )
    with urlopen(request, timeout=150) as stream:
        if stream.status != 206 or not stream.headers["Content-Range"].startswith(
            f"bytes {start}-{end}/"
        ):
            raise ValueError("Server did not honor the requested byte range")
        data = stream.read()
    if len(data) != end - start + 1:
        raise ValueError("Incomplete range")
    return data


def download(name, url):
    with urlopen(url, timeout=90) as stream:
        (scratch / name).write_bytes(stream.read())


def run():
    index = json.loads(urlopen(KIMI + "model.safetensors.index.json").read())
    shard = KIMI + index["weight_map"][tensor]
    header_size = struct.unpack("<Q", read_range(shard, 0, 7))[0]
    metadata = json.loads(read_range(shard, 8, 7 + header_size))[tensor]
    assert metadata["dtype"] == "BF16" and metadata["shape"] == [163840, 7168]
    start, end = [byte + 8 + header_size for byte in metadata["data_offsets"]]
    chunk = 32 * 1024**2
    path = scratch / "kimi.bf16"
    if not path.exists():

        def fetch(start_at):
            return read_range(shard, start_at, min(end, start_at + chunk) - 1)

        temp = path.with_suffix(".part")
        with concurrent.futures.ThreadPoolExecutor(6) as pool, temp.open("wb") as out:
            for part in pool.map(fetch, range(start, end, chunk)):
                out.write(part)
        assert temp.stat().st_size == end - start
        temp.replace(path)
    download("tiktoken.model", KIMI + "tiktoken.model")
    for subset in ("ARC-Challenge", "ARC-Easy"):
        download(subset + ".parquet", ARC + subset + "/test-00000-of-00001.parquet")
    download("CommonsenseQA.parquet", COMMONSENSE)
    download("wikitext.parquet", WIKITEXT)
    for path in sorted(scratch.glob("*")):
        if path.suffix in (".bf16", ".parquet", ".model"):
            with path.open("rb") as inp:
                print(
                    path.name,
                    path.stat().st_size,
                    hashlib.file_digest(inp, "sha256").hexdigest(),
                    flush=True,
                )


if __name__ == "__main__":
    run()
