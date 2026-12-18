"""Rebuild the original 128-place panel and the matching web training crops.

Run from code/. The published experiment contains no source text or weights.
"""

import csv
import hashlib
import io
import json
import random
import re
import subprocess
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pyarrow.parquet as pq
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers

DATA = Path(__file__).resolve().parent / "_cache"
N, CITIES, SOURCES, VOCAB = 16384, 128, 3, 3072
SEED = 250321676
REV = "3ba9d605774198c5868892d7a8deda78031a781f"
URL = f"https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/resolve/{REV}/fineweb-edu-dedup/train-00000-of-00234.parquet"
PARTS = [
    ("prefix", 0, 188971341, "423ab68b2b5a4d08c13d2c1b34a424a6d6799abaf4916d7c734869d303ebe0a0"),
    (
        "second",
        188971342,
        380983910,
        "0b23a15c7be377e8d59f22c511ccf12390bbe94fd106127ff50b1e409cbcf7bb",
    ),
    (
        "footer",
        2390926887,
        2395121190,
        "3a3239b26998a11db1c353fd02806c9cd321926f4732d5fe9e439d3d56a96780",
    ),
]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source():
    # Arrow can read only the selected row groups using the original footer.
    # Insert no padding between the prefix and footer, as we never read the gap.
    buf = io.BytesIO()
    for name, start, end, checksum in PARTS:
        path = DATA / name
        if not path.exists() or sha(path) != checksum:
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "--range",
                    f"{start}-{end}",
                    URL,
                    "-o",
                    str(path),
                ],
                check=True,
            )
        if sha(path) != checksum:
            raise ValueError(f"Unexpected bytes for {name}")
        buf.write(path.read_bytes())
    pf = pq.ParquetFile(buf)
    assert pf.metadata.row_group(128).column(0).dictionary_page_offset == PARTS[1][2] + 1
    seen = set()
    for b in pf.iter_batches(
        batch_size=2000, row_groups=list(range(128)), columns=["text", "metadata.url"]
    ):
        for text, meta in zip(b.column(0).to_pylist(), b.column(1).to_pylist()):
            try:
                host = urlsplit(meta["url"]).hostname
            except ValueError:
                continue
            if not host or not text:
                continue
            host = host.lower().removeprefix("www.")
            text = " ".join(text.split())
            key = hashlib.sha256(text.casefold().encode()).digest()
            if key in seen or len(text) < 1350:
                continue
            seen.add(key)
            fold = hashlib.sha256(host.encode()).digest()[0] % 10
            yield ("valid" if fold == 0 else "test" if fold == 1 else "train"), host, text


CENSUS_URL = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2024_Gazetteer/2024_Gaz_place_national.zip"
DIGEST = "cf262fc92b2326f7a8c62a89d156a60eb17d64d6d35f7a62310c43bb08972c06"
STATES = {
    "AL": "Alabama",
    "AK": "Alaska",
    "AZ": "Arizona",
    "AR": "Arkansas",
    "CA": "California",
    "CO": "Colorado",
    "CT": "Connecticut",
    "DE": "Delaware",
    "FL": "Florida",
    "GA": "Georgia",
    "HI": "Hawaii",
    "ID": "Idaho",
    "IL": "Illinois",
    "IN": "Indiana",
    "IA": "Iowa",
    "KS": "Kansas",
    "KY": "Kentucky",
    "LA": "Louisiana",
    "ME": "Maine",
    "MD": "Maryland",
    "MA": "Massachusetts",
    "MI": "Michigan",
    "MN": "Minnesota",
    "MS": "Mississippi",
    "MO": "Missouri",
    "MT": "Montana",
    "NE": "Nebraska",
    "NV": "Nevada",
    "NH": "New Hampshire",
    "NJ": "New Jersey",
    "NM": "New Mexico",
    "NY": "New York",
    "NC": "North Carolina",
    "ND": "North Dakota",
    "OH": "Ohio",
    "OK": "Oklahoma",
    "OR": "Oregon",
    "PA": "Pennsylvania",
    "RI": "Rhode Island",
    "SC": "South Carolina",
    "SD": "South Dakota",
    "TN": "Tennessee",
    "TX": "Texas",
    "UT": "Utah",
    "VT": "Vermont",
    "VA": "Virginia",
    "WA": "Washington",
    "WV": "West Virginia",
    "WI": "Wisconsin",
    "WY": "Wyoming",
}
PATTERN = re.compile(
    r"\b((?:[A-Z][a-z]+ ){0,2}[A-Z][a-z]+), (" + "|".join(STATES.values()) + r")\b"
)


def places():
    path = DATA / "places.zip"
    if not path.is_file():
        subprocess.run(["curl", "--retry", "3", "-fsSL", CENSUS_URL, "-o", str(path)], check=True)
    if sha(path) != DIGEST:
        raise ValueError("Census gazetteer checksum failed")
    with zipfile.ZipFile(path) as z:
        rows = csv.DictReader(
            io.TextIOWrapper(z.open(z.namelist()[0]), encoding="latin-1"), delimiter="\t"
        )
        return {
            (r["NAME"].rsplit(" ", 1)[0], STATES[r["USPS"]]) for r in rows if r["USPS"] in STATES
        }


def collect():
    known = places()
    candidates = defaultdict(list)
    pool = []
    for i, (fold, host, text) in enumerate(source()):
        if fold != "train":
            continue
        pool.append((i, host, text[:1700]))
        for m in PATTERN.finditer(text):
            city, state = m.groups()
            if (city, state) not in known or city in STATES.values() or len(city) < 4:
                continue
            before = text[max(0, m.start() - 650) : m.start()]
            after = text[m.end() : m.end() + 500]
            if len(before) < 180 or before[-1] != " " or len(after) < 90:
                continue
            if city in before[-330:] or state in before[-330:] or city in after[:200]:
                continue
            candidates[city, state].append((host, i, before, after))
    rows = [(c, s, docs) for (c, s), docs in sorted(candidates.items())]
    return pool, rows


def matcher(names):
    return re.compile(
        r"\b(?:" + "|".join(map(re.escape, sorted(names, key=lambda s: (-len(s), s)))) + r")\b",
        re.IGNORECASE,
    )


def tokenizer(texts):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        texts,
        trainers.BpeTrainer(
            vocab_size=VOCAB - len(STATES),
            show_progress=False,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    tok.add_tokens([AddedToken(" " + name, normalized=False) for name in STATES.values()])
    assert tok.get_vocab_size() == VOCAB
    tok.save(str(DATA / "tokenizer.json"))
    return tok


def choose(candidates, names, tok, rng):
    # Exclude other candidate names even if they will not be in the final panel.
    any_city = matcher(names)
    frequency = Counter(d[0] for c, s, docs in candidates for d in docs)
    used = set()
    train = set()
    held = set()
    panel = []
    rng.shuffle(candidates)
    for city, state, docs in sorted(candidates, key=lambda x: len(x[2])):
        if any_city.search(city).group() != city:
            continue
        pos = rng.randint(64, 92)
        answer = tok.token_to_id(" " + state)
        valid = []
        rng.shuffle(docs)
        for host, i, before, after in docs:
            if i in used:
                continue
            prefix = tok.encode(before + city + ",").ids[-pos:]
            suffix = tok.encode(" " + state + after).ids[: 129 - pos]
            if len(prefix) != pos or len(suffix) != 129 - pos or suffix[0] != answer:
                continue
            left = tok.decode(prefix)
            full = tok.decode(prefix + suffix)
            if any_city.findall(full) != [city] or matcher([state]).search(left):
                continue
            words = re.findall(r"\w+", left.lower())
            grams = {tuple(words[j : j + 8]) for j in range(len(words) - 7)}
            if len(grams) < 9 or any(grams & d[-1] or d[0] == host for d in valid):
                continue
            valid.append((host, i, prefix + suffix, grams))
        # Prefer rare hosts for the holdout. A host never crosses a role globally.
        for test in sorted(valid, key=lambda d: frequency[d[0]]):
            if test[0] in train:
                continue
            rest = [d for d in valid if d != test and d[0] not in held][:SOURCES]
            if len(rest) != SOURCES:
                continue
            held.add(test[0])
            train.update(d[0] for d in rest)
            used.update(d[1] for d in rest + [test])
            panel.append((city, state, pos, rest + [test]))
            break
    print("Eligible after allocating independent pages", len(panel), flush=True)
    assert len(panel) >= CITIES
    rng.shuffle(panel)
    panel = panel[:CITIES]
    # Fix reciprocal, different-state foils before training.
    for _ in range(10000):
        rng.shuffle(panel)
        if all(panel[j][1] != panel[j + 1][1] for j in range(0, CITIES, 2)):
            return panel
    raise ValueError("No valid pairing")


def main():
    rng = random.Random(SEED)
    DATA.mkdir(exist_ok=True)
    pool, rows = collect()
    count = Counter(c for c, s, docs in rows)
    candidates = [row for row in rows if count[row[0]] == 1 and len({d[0] for d in row[2]}) >= 4]
    names = {c for c, s, docs in candidates}
    # Avoid ambiguous generic English words and nested candidate names.
    names -= {"Lead", "Mobile", "West Hartford"}
    candidates = [row for row in candidates if row[0] in names]
    skip = matcher(names)
    hosts = {d[0] for c, s, docs in candidates for d in docs}
    background = []
    for i, host, text in pool:
        if host not in hosts and not skip.search(text):
            background.append((i, host, text))
            if len(background) >= N:
                break
    print("Background", len(background), flush=True)
    assert len(background) == N
    tok = tokenizer([t for i, h, t in background[:4096]])
    panel = choose(candidates, names, tok, rng)
    # Source passages determine eligibility and the panel order only.
    # The models below train on synthetic sentences and the screened web pool.
    texts = [t for _, _, t in background]
    train = np.array([v.ids[:256] for v in tok.encode_batch(texts)], dtype=np.int32)
    states = np.array([tok.token_to_id(" " + s) for s in STATES.values()], dtype=np.int32)
    answer = np.array([tok.token_to_id(" " + s) for _, s, _, _ in panel], dtype=np.int32)
    arrays = {"train": train, "states": states, "answer": answer}
    verify(arrays)
    np.savez(DATA / "corpus.npz", **arrays)
    (DATA / "panel.json").write_text(json.dumps([[c, s] for c, s, _, _ in panel]))


def verify(arrays):
    expected = {
        "states": "817a74f7a3e282ab84160feb2cec45599bf0141ef1a7de20b3536504ba0685e7",
        "answer": "9112a61327f7c33f186f597efdf5b75bd56dcc15182b3f932dd53544a6f7a353",
        "train": "aa5728bc94ba8fa1d048a9f2b1f7173c5633c8b7390ebcf30278536c77aa4acc",
    }
    for key, checksum in expected.items():
        if hashlib.sha256(arrays[key].tobytes()).hexdigest() != checksum:
            raise ValueError(f"Corpus mismatch for {key}")
    if (
        sha(DATA / "tokenizer.json")
        != "cf7db64b8163ae447fd8daf08ac51e828448a355c94c714d60f287634ff2a87e"
    ):
        raise ValueError("Tokenizer mismatch")


def load():
    with np.load(DATA / "corpus.npz") as z:
        data = {key: z[key] for key in ("train", "states", "answer")}
    verify(data)
    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    panel = json.loads((DATA / "panel.json").read_text())
    if [tok.decode([int(i)]) for i in data["answer"]] != [" " + s for _, s in panel]:
        raise ValueError("Answer tokens do not match panel")
    return data, tok, panel


if __name__ == "__main__":
    main()
