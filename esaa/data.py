# loader for converted datasets in data/<dataset>

import json
import os
import random

from esaa import DATA_DIR


def load_texts(dataset, split, data_dir=DATA_DIR):
    # text ids are their index in their author's list, so the line order must not change
    path = os.path.join(data_dir, dataset, f"{split}.jsonl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing, convert the dataset first: python datasets/{dataset}.py")
    by_author = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            by_author.setdefault(row["author"], []).append(row["text"])
    return {author: by_author[author] for author in sorted(by_author)}


def sample_ids(texts_by_author, count, seed=0):
    # count=None, or an author with count or fewer texts: all ids
    rng = random.Random(seed)
    samples = {}
    for author in sorted(texts_by_author):
        num_texts = len(texts_by_author[author])
        if count is None or num_texts <= count:
            samples[author] = list(range(num_texts))
        else:
            samples[author] = sorted(rng.sample(range(num_texts), count))
    return samples
