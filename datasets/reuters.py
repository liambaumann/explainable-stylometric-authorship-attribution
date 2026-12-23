# Reuters C50 raw dataset (train + test folder) -> shared format (3 jsonl splits)
#
# in:  data/raw/reuters/C50train/, C50test/  (one folder per author, one file per text)
# out: data/reuters/<split>.jsonl  (train, val, test)
# one line per text: author, text
# authors and files sorted
# C50test is split per author into 25 val and 25 test texts, drawn with seed 0

import json
import os
import random

VAL_COUNT = 25
SEED = 0


def visible(folder):
    # skips hidden files
    return sorted(name for name in os.listdir(folder) if not name.startswith("."))

os.makedirs("data/reuters", exist_ok=True)

source = "data/raw/reuters/C50train"
with open("data/reuters/train.jsonl", "w") as out:
    for author in visible(source):
        for name in visible(f"{source}/{author}"):
            with open(f"{source}/{author}/{name}") as f:
                out.write(json.dumps({"author": author, "text": f.read()}) + "\n")

source = "data/raw/reuters/C50test"
rng = random.Random(SEED)
with open("data/reuters/val.jsonl", "w") as val, open("data/reuters/test.jsonl", "w") as test:
    for author in visible(source):
        names = visible(f"{source}/{author}")
        val_ids = set(rng.sample(range(len(names)), VAL_COUNT))
        for i, name in enumerate(names):
            out = val if i in val_ids else test
            with open(f"{source}/{author}/{name}") as f:
                out.write(json.dumps({"author": author, "text": f.read()}) + "\n")
