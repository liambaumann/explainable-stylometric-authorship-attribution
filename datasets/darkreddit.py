# darkreddit raw dataset (3 jsonl splits) -> shared format (3 jsonl splits)
#
# in:  data/raw/darkreddit/darkreddit_authorship_attribution_<split>_anon.jsonl
# out: data/darkreddit/<split>.jsonl  (train, val, test)
# one line per text: author, text
# keeps the source order

import json
import os

os.makedirs("data/darkreddit", exist_ok=True)
for split in ["train", "val", "test"]:
    with open(f"data/raw/darkreddit/darkreddit_authorship_attribution_{split}_anon.jsonl") as f, \
         open(f"data/darkreddit/{split}.jsonl", "w") as out:
        for line in f:
            row = json.loads(line)
            out.write(json.dumps({"author": row["author"], "text": row["comment"]}) + "\n")