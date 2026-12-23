# truncation: does cutting texts at 510 content tokens change attribution, compared with splitting
# long texts into consecutive pieces of at most 510 tokens
#
# python -m truncation.run --name <name> --dataset <dataset>
#                          [--count 50|all] [--authors all|<n>] [--overwrite]
#
# writes: truncation.csv, texts.csv (one row per test text) and settings.json

import argparse
import csv
import os
import random

import torch

from esaa import check_new_run, write_settings
from esaa.centroids import DEFAULT_COUNT, SEED, parse_count
from esaa.data import load_texts, sample_ids
from esaa.model import MAX_LENGTH, load_model
from matching.run import cosine_matrix, embed_texts, evaluate

STEP = "truncation"
MODEL = "luar-mud"
# <s> and </s> take the other two positions
PIECE_LENGTH = MAX_LENGTH - 2


def split_text(model, text):
    content_ids = model.tokenizer(text, add_special_tokens=False)["input_ids"]
    pieces = []
    for start in range(0, len(content_ids), PIECE_LENGTH):
        piece_ids = content_ids[start : start + PIECE_LENGTH]
        # cleanup would drop the spaces before punctuation, which are part of the tokens
        pieces.append(model.tokenizer.decode(piece_ids, clean_up_tokenization_spaces=False))
    return pieces


def split_centroids(model, train, authors, samples):
    # the same train texts as the truncated centroids, all their pieces as one episode per author
    rows = []
    for author in authors:
        pieces = []
        for i in samples[author]:
            pieces.extend(split_text(model, train[author][i]))
        rows.append(model.embed_author(pieces))
    return torch.stack(rows)


def embed_split_texts(model, texts_by_author, authors):
    # one episode per test text, texts in author order
    embeddings = []
    for author in authors:
        for text in texts_by_author[author]:
            embeddings.append(model.embed_author(split_text(model, text)))
    return torch.stack(embeddings)


def true_author_ranks(scores, labels):
    # the ranks evaluate in matching/run.py averages, ties in the true author's favour
    true_scores = scores[torch.arange(len(labels)), labels]
    return (scores > true_scores.unsqueeze(1)).sum(dim=1) + 1


def main():
    parser = argparse.ArgumentParser(description="attribution with truncated against split texts")
    parser.add_argument("--name", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--count", type=parse_count, default=DEFAULT_COUNT)
    parser.add_argument("--authors", type=parse_count, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    path = check_new_run(STEP, args.name, args.overwrite)
    model = load_model(MODEL)
    train = load_texts(args.dataset, "train")
    # drawn over all authors, so each keeps the text ids compute_centroids gives it
    samples = sample_ids(train, args.count, SEED)
    authors = list(samples)
    if args.authors is not None:
        authors = sorted(random.Random(SEED).sample(authors, args.authors))
    truncated = []
    for author in authors:
        truncated.append(model.embed_author([train[author][i] for i in samples[author]]))
    truncated_centroids = torch.stack(truncated)
    test = load_texts(args.dataset, "test")
    labels = []
    texts = []
    for label, author in enumerate(authors):
        for i, text in enumerate(test[author]):
            labels.append(label)
            content_tokens = len(model.tokenizer(text, add_special_tokens=False)["input_ids"])
            texts.append([author, i, content_tokens])
    labels = torch.tensor(labels)

    variants = [
        ("truncated", truncated_centroids, embed_texts(model, test, authors)),
        ("split", split_centroids(model, train, authors, samples), embed_split_texts(model, test, authors)),
    ]
    rows = []
    ranks = []
    for variant, centroids, embeddings in variants:
        scores = cosine_matrix(embeddings.double(), centroids.double())
        rows.append([variant, *evaluate(scores, labels)])
        ranks.append(true_author_ranks(scores, labels))

    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "truncation.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", "top1", "map", "macro_f1"])
        writer.writerows(rows)
    with open(os.path.join(path, "texts.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["author", "text_id", "content_tokens", "truncated_rank", "split_rank"])
        for text, truncated_rank, split_rank in zip(texts, *ranks):
            writer.writerow([*text, truncated_rank.item(), split_rank.item()])
    write_settings(
        path,
        {
            "dataset": args.dataset,
            "model": MODEL,
            "count": "all" if args.count is None else args.count,
            "authors": "all" if args.authors is None else args.authors,
            "seed": SEED,
            "piece_length": PIECE_LENGTH,
            "test": "all test texts of these authors",
        },
    )
    print("saved", path)


if __name__ == "__main__":
    main()
