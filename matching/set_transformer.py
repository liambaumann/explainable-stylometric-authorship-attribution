# set transformer: maps the signature words that occur in a comment onto the author centroids, as a
# matching method. Trains every signature type, k and unit vectors combination
#
# python -m matching.set_transformer --name <name> --signatures <signatures> --centroids <centroids>
#     [--width 16] [--overwrite]
#
# writes: matching.csv and settings.json

import argparse
import copy
import csv
import os
import random

import torch
from torch import nn

from esaa import check_new_run, write_settings
from esaa.data import load_texts
from esaa.model import load_model
from matching.run import (
    KS,
    evaluate,
    load_inputs,
    rows_by_author,
    top_signatures,
    word_counts,
)

STEP = "set_transformer"
SIGNATURE_TYPES = ["cosine_shift", "effect_vector", "frequency"]
UNIT_VECTORS = ["learned", "background-delta"]
NUM_BLOCKS = 2
NUM_HEADS = 4
FEEDFORWARD_FACTOR = 4
OUTPUT_DIM = 512
DROPOUT = 0.0
TEMPERATURE = 0.07
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.01
BATCH_SIZE = 64
MAX_EPOCHS = 100
PATIENCE = 10
SEED = 0
HOLDOUT_FRACTION = 0.1
HOLDOUT_SEED = 0
EVAL_BATCH_SIZE = 512


def background_deltas(table, vectors, pooled):
    # raw − corrected Delta is the word's background Delta, the same for every author who has the word,
    # so the first author's row is taken
    background = vectors["raw"].double() - vectors["corrected"].double()
    first_row = {}
    for i, row in enumerate(table):
        first_row.setdefault(row["word"], i)
    rows = [first_row[word] for word in pooled]
    return background[rows].float()


def holdout_split(labels, num_authors):
    train_ids, holdout_ids = [], []
    for author in range(num_authors):
        ids = [i for i, label in enumerate(labels) if label == author]
        held = set(
            random.Random(HOLDOUT_SEED).sample(ids, round(HOLDOUT_FRACTION * len(ids)))
        )
        train_ids += [i for i in ids if i not in held]
        holdout_ids += sorted(held)
    return train_ids, holdout_ids


def comment_sets(comment_counts, pooled):
    # per comment (pooled indices, count / number of words); a comment with none of the words gets
    # index len(pooled), the learned empty element
    index = {word: j for j, word in enumerate(pooled)}
    sets = []
    for counts, num_words in comment_counts:
        items = sorted(
            (index[word], count / num_words)
            for word, count in counts.items()
            if word in index
        )
        if not items:
            items = [(len(pooled), 0.0)]
        indices = torch.tensor([j for j, _ in items])
        values = torch.tensor([value for _, value in items], dtype=torch.float32)
        sets.append((indices, values))
    return sets


def collate(sets, ids):
    lengths = [len(sets[i][0]) for i in ids]
    length = max(lengths)
    indices = torch.zeros(len(ids), length, dtype=torch.long)
    values = torch.zeros(len(ids), length)
    padding = torch.ones(len(ids), length, dtype=torch.bool)
    for row, (i, n) in enumerate(zip(ids, lengths)):
        indices[row, :n] = sets[i][0]
        values[row, :n] = sets[i][1]
        padding[row, :n] = False
    return indices, values, padding


class SetTransformer(nn.Module):
    def __init__(self, num_words, width, unit_vectors, background=None):
        super().__init__()
        self.num_words = num_words
        self.unit_vectors = unit_vectors
        if unit_vectors == "learned":
            self.unit_embedding = nn.Embedding(num_words, width)
        else:
            self.register_buffer("background", background)
            self.background_projection = nn.Linear(background.shape[1], width)
        self.input = nn.Linear(width + 1, width)
        self.empty = nn.Parameter(torch.randn(width))
        block = nn.TransformerEncoderLayer(
            width,
            NUM_HEADS,
            FEEDFORWARD_FACTOR * width,
            dropout=DROPOUT,
            batch_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            block, NUM_BLOCKS, enable_nested_tensor=False
        )
        self.seed = nn.Parameter(torch.randn(1, 1, width))
        self.pool = nn.MultiheadAttention(
            width, NUM_HEADS, dropout=DROPOUT, batch_first=True
        )
        self.output = nn.Linear(width, OUTPUT_DIM)

    def forward(self, indices, values, padding):
        empty = indices == self.num_words
        safe = indices.clamp(max=self.num_words - 1)
        if self.unit_vectors == "learned":
            vectors = self.unit_embedding(safe)
        else:
            vectors = self.background_projection(self.background[safe])
        elements = self.input(torch.cat([vectors, values.unsqueeze(-1)], dim=-1))
        elements = torch.where(
            empty.unsqueeze(-1), self.empty.expand_as(elements), elements
        )
        # no positional information, so the output ignores the order of the elements
        hidden = self.blocks(elements, src_key_padding_mask=padding)
        query = self.seed.expand(len(hidden), -1, -1)
        pooled, _ = self.pool(
            query, hidden, hidden, key_padding_mask=padding, need_weights=False
        )
        return self.output(pooled.squeeze(1))


def predict(model, sets, ids):
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(ids), EVAL_BATCH_SIZE):
            outputs.append(model(*collate(sets, ids[start : start + EVAL_BATCH_SIZE])))
    return torch.cat(outputs)


def cosine_sims(outputs, centroids):
    # (comments × authors)
    return (
        nn.functional.normalize(outputs, dim=1)
        @ nn.functional.normalize(centroids, dim=1).T
    )


def train_one(
    sets,
    labels,
    train_ids,
    holdout_ids,
    centroids,
    num_words,
    width,
    unit_vectors,
    background,
):
    torch.manual_seed(SEED)
    model = SetTransformer(num_words, width, unit_vectors, background)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    generator = torch.Generator().manual_seed(SEED)
    targets = nn.functional.normalize(centroids, dim=1)

    best_top1, best_state, since_best = -1.0, None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(train_ids), generator=generator).tolist()
        for start in range(0, len(order), BATCH_SIZE):
            ids = [train_ids[j] for j in order[start : start + BATCH_SIZE]]
            outputs = model(*collate(sets, ids))
            logits = nn.functional.normalize(outputs, dim=1) @ targets.T / TEMPERATURE
            loss = nn.functional.cross_entropy(logits, labels[ids])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        sims = cosine_sims(predict(model, sets, holdout_ids), centroids)
        top1, _, _ = evaluate(sims, labels[holdout_ids])
        print(f"epoch {epoch}: holdout top-1 {top1:.2%}")
        if top1 > best_top1:
            best_top1, best_state, since_best = (
                top1,
                copy.deepcopy(model.state_dict()),
                0,
            )
        else:
            since_best += 1
        if since_best >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return model, best_top1


def main():
    parser = argparse.ArgumentParser(
        description="set transformer matching on the signatures"
    )
    parser.add_argument("--name", required=True)
    parser.add_argument("--signatures", required=True)
    parser.add_argument("--centroids", required=True)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    path = check_new_run(STEP, args.name, args.overwrite)
    table, vectors, settings, authors, centroids = load_inputs(
        args.signatures, args.centroids
    )
    centroids = centroids.float()
    by_author = rows_by_author(table, authors)

    # LUAR is only needed for its tokenizer and words here, nothing is embedded
    luar = load_model(settings["model"])
    train_counts, train_labels = word_counts(
        luar, load_texts(settings["dataset"], "train"), authors
    )
    test_counts, test_labels = word_counts(
        luar, load_texts(settings["dataset"], "test"), authors
    )
    train_ids, holdout_ids = holdout_split(train_labels, len(authors))
    train_labels = torch.tensor(train_labels)
    test_labels = torch.tensor(test_labels)

    rows = []
    for signature in SIGNATURE_TYPES:
        for k in KS:
            signatures = top_signatures(by_author, signature, k)
            pooled = set()
            for entries in signatures.values():
                for _, row in entries:
                    pooled.add(row["word"])
            pooled = sorted(pooled)
            train_sets = comment_sets(train_counts, pooled)
            test_sets = comment_sets(test_counts, pooled)

            for unit_vectors in UNIT_VECTORS:
                print(f"{signature}, k = {k}, {unit_vectors}")
                background = None
                if unit_vectors == "background-delta":
                    background = background_deltas(table, vectors, pooled)
                model, holdout_top1 = train_one(
                    train_sets,
                    train_labels,
                    train_ids,
                    holdout_ids,
                    centroids,
                    len(pooled),
                    args.width,
                    unit_vectors,
                    background,
                )
                sims = cosine_sims(
                    predict(model, test_sets, list(range(len(test_sets)))), centroids
                )
                top1, map_, macro_f1 = evaluate(sims, test_labels)
                print(f"test top-1 {top1:.2%}")
                rows.append(
                    [
                        "set_transformer",
                        signature,
                        k,
                        unit_vectors,
                        holdout_top1,
                        top1,
                        map_,
                        macro_f1,
                    ]
                )

    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "matching.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "method",
                "signature",
                "k",
                "unit_vectors",
                "holdout_top1",
                "top1",
                "map",
                "macro_f1",
            ]
        )
        writer.writerows(rows)
    write_settings(
        path,
        {
            "signatures": args.signatures,
            "centroids": args.centroids,
            "dataset": settings["dataset"],
            "model": settings["model"],
            "signature_types": SIGNATURE_TYPES,
            "ks": KS,
            "unit_vectors": UNIT_VECTORS,
            "width": args.width,
        },
    )
    print("saved", path)


if __name__ == "__main__":
    main()
