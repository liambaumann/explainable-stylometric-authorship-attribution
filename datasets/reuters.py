# Reuters C50 raw dataset (train + test folder) -> shared format (2 jsonl splits)
#
# in:  data/raw/reuters/C50train/, C50test/  (one folder per author, one file per text)
# out: data/reuters/<split>.jsonl  (train, test)
# one line per text: author, text
# authors and files sorted

import json
import os


def visible(folder):
    # skips hidden files
    return sorted(name for name in os.listdir(folder) if not name.startswith("."))

os.makedirs("data/reuters", exist_ok=True)
for split in ["train", "test"]:
    source = f"data/raw/reuters/C50{split}"
    with open(f"data/reuters/{split}.jsonl", "w") as out:
        for author in visible(source):
            for name in visible(f"{source}/{author}"):
                with open(f"{source}/{author}/{name}") as f:
                    out.write(json.dumps({"author": author, "text": f.read()}) + "\n")
