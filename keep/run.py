# keep: similarity and rank of the true author when only a test text's k top or random tokens are kept
#
# python -m keep.run --name <name> --centroids <centroids> [--total 50] [--overwrite]
#
# writes: keep.csv and settings.json

import argparse
import csv
import os
import random

import torch

from esaa import check_new_run, write_settings
from esaa.centroids import load_centroids
from esaa.data import load_texts, sample_ids
from esaa.model import load_model
from esaa.scoring import occlusion_scores, positions_by_score

STEP = "keep"
NS = [1, 2, 3]
KS = [1, 2, 5, 10, 20, 50]
RANDOM_SEEDS = list(range(10))
SAMPLE_SEED = 0
DEFAULT_TOTAL = 50


def keep_top_windows(ranking, n, k):
    # gaps between the chosen windows can be shorter than n, then partly overlapping windows fill up to k
    kept = set()
    for start in ranking:
        if not kept.intersection(range(start, start + n)):
            kept.update(range(start, start + min(n, k - len(kept))))
    for start in ranking:
        free = [p for p in range(start, start + n) if p not in kept]
        kept.update(free[: k - len(kept)])
    return kept


def run_text(model, token_ids, centroid_matrix, true_index):
    # [(n, k, selection, seed, similarity, rank), ...]
    num_tokens = len(token_ids) - 2
    content = set(range(1, num_tokens + 1))
    ks = [k for k in KS if k < num_tokens]

    variants = [("", "", "full", "", set())]
    for n in NS:
        _, scores = occlusion_scores(model, token_ids, centroid_matrix[true_index], n)
        ranking = positions_by_score(scores)
        # a text shorter than n has no windows
        if not ranking:
            continue
        variants += [
            (n, k, "top", "", content - keep_top_windows(ranking, n, k)) for k in ks
        ]
    for seed in RANDOM_SEEDS:
        order = list(range(1, num_tokens + 1))
        random.Random(seed).shuffle(order)
        variants += [("", k, "random", seed, content - set(order[:k])) for k in ks]

    embeddings = model.embed(token_ids, [sorted(replace) for *_, replace in variants])
    sims = torch.nn.functional.cosine_similarity(
        embeddings.unsqueeze(1), centroid_matrix.unsqueeze(0), dim=2
    )
    true_sims = sims[:, true_index]
    # ties count in the true author's favour
    ranks = (sims > true_sims.unsqueeze(1)).sum(dim=1) + 1
    results = zip(variants, true_sims.tolist(), ranks.tolist())
    return [
        (n, k, selection, seed, sim, rank)
        for (n, k, selection, seed, _), sim, rank in results
    ]


def main():
    parser = argparse.ArgumentParser(
        description="similarity and rank when only the top or random tokens are kept"
    )
    parser.add_argument("--name", required=True)
    parser.add_argument("--centroids", required=True)
    parser.add_argument("--total", type=int, default=DEFAULT_TOTAL)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    path = check_new_run(STEP, args.name, args.overwrite)
    authors, centroid_matrix, centroid_settings = load_centroids(args.centroids)
    dataset, model_name = centroid_settings["dataset"], centroid_settings["model"]

    test = load_texts(dataset, "test")
    per_author = args.total // len(test)
    if per_author < 1:
        parser.error(
            f"--total {args.total} is less than one text per author ({len(test)} authors)"
        )
    samples = sample_ids(test, per_author, SAMPLE_SEED)
    num_texts = sum(len(ids) for ids in samples.values())

    model = load_model(model_name)
    rows = []
    done = 0
    for author, ids in samples.items():
        for text_id in ids:
            token_ids, _ = model.tokenize(test[author][text_id])
            results = run_text(model, token_ids, centroid_matrix, authors.index(author))
            done += 1
            print(
                f"[{done}/{num_texts}] {author} {text_id}: {len(token_ids) - 2} tokens, full rank {results[0][5]}"
            )
            rows.extend([author, text_id, *result] for result in results)

    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "keep.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["author", "text_id", "n", "k", "selection", "seed", "similarity", "rank"]
        )
        writer.writerows(rows)
    write_settings(
        path,
        {
            "dataset": dataset,
            "model": model_name,
            "centroids": args.centroids,
            "split": "test",
            "total": args.total,
            "per_author": per_author,
            "sample_seed": SAMPLE_SEED,
            "ns": NS,
            "ks": KS,
            "random_seeds": RANDOM_SEEDS,
            "perturbation": "doc_mean",
            "mode": "plain",
        },
    )
    print("saved", path)


if __name__ == "__main__":
    main()
