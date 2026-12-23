# occlusion: per test text, n = 1 occlusion scores, then two experiments on them
# 1. removal: similarity drop when the k top, bottom or random tokens are replaced
# 2. keep: similarity and rank of the true author when only the k top or random tokens are kept
#
# python -m occlusion.run --name <name> --centroids <centroids> [--total 50|all] [--overwrite]
#
# writes: scores.csv, removal.csv, keep.csv and settings.json

import argparse
import csv
import os
import random

import torch

from esaa import check_new_run, write_settings
from esaa.centroids import load_centroids, parse_count
from esaa.data import load_texts, sample_ids
from esaa.model import load_model
from esaa.scoring import occlusion_scores, positions_by_score, similarities

STEP = "occlusion"
KS = [1, 2, 5, 10, 20, 50]
RANDOM_SEEDS = list(range(10))
SAMPLE_SEED = 0
DEFAULT_TOTAL = 50


# shared scoring

def score_text(model, token_ids, centroid):
    # (base similarity, scores, ks shorter than the text, [(selection, seed, ranking), ...])
    base, scores = occlusion_scores(model, token_ids, centroid)
    num_tokens = len(scores)
    ks = [k for k in KS if k < num_tokens]

    rankings = [
        ("top", "", positions_by_score(scores)),
        ("bottom", "", positions_by_score(scores, descending=False)),
    ]
    for seed in RANDOM_SEEDS:
        order = list(range(1, num_tokens + 1))
        random.Random(seed).shuffle(order)
        rankings.append(("random", seed, order))
    return base, scores, ks, rankings


# experiment 1 (Removal)

def removal_results(model, token_ids, centroid, base, ks, rankings):
    # [(k, selection, seed, similarity), ...]
    results = [(0, "full", "", base)]
    variants = []
    for k in ks:
        for selection, seed, ranking in rankings:
            variants.append((k, selection, seed, ranking[:k]))
    if not variants:
        return results

    replace = [positions for *_, positions in variants]
    sims = similarities(model, token_ids, centroid, replace)
    for (k, selection, seed, _), sim in zip(variants, sims.tolist()):
        results.append((k, selection, seed, sim))
    return results


# experiment 2 (Keep)

def keep_results(model, token_ids, centroid_matrix, true_index, ks, rankings):
    # [(k, selection, seed, similarity, rank), ...]
    content = set(range(1, len(token_ids) - 1))
    variants = [(0, "full", "", set())]
    for selection, seed, ranking in rankings:
        if selection == "bottom":
            continue
        for k in ks:
            variants.append((k, selection, seed, content - set(ranking[:k])))

    replace = [sorted(positions) for *_, positions in variants]
    embeddings = model.embed(token_ids, replace)
    sims = torch.nn.functional.cosine_similarity(
        embeddings.unsqueeze(1), centroid_matrix.unsqueeze(0), dim=2
    )
    true_sims = sims[:, true_index]
    # ties count in the true author's favour
    ranks = (sims > true_sims.unsqueeze(1)).sum(dim=1) + 1

    results = []
    for (k, selection, seed, _), sim, rank in zip(variants, true_sims.tolist(), ranks.tolist()):
        results.append((k, selection, seed, sim, rank))
    return results


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="n = 1 occlusion scores with removal and keep")
    parser.add_argument("--name", required=True)
    parser.add_argument("--centroids", required=True)
    parser.add_argument("--total", type=parse_count, default=DEFAULT_TOTAL)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    path = check_new_run(STEP, args.name, args.overwrite)
    authors, centroid_matrix, centroid_settings = load_centroids(args.centroids)
    dataset, model_name = centroid_settings["dataset"], centroid_settings["model"]

    test = load_texts(dataset, "test")
    # None: every test text
    per_author = None
    if args.total is not None:
        per_author = args.total // len(test)
        if per_author < 1:
            parser.error(f"--total {args.total} is less than one text per author ({len(test)} authors)")
    samples = sample_ids(test, per_author, SAMPLE_SEED)
    num_texts = sum(len(ids) for ids in samples.values())

    model = load_model(model_name)
    score_rows, removal_rows, keep_rows = [], [], []
    done = 0
    for author, ids in samples.items():
        true_index = authors.index(author)
        centroid = centroid_matrix[true_index]
        for text_id in ids:
            token_ids, tokens = model.tokenize(test[author][text_id])
            base, scores, ks, rankings = score_text(model, token_ids, centroid)
            removals = removal_results(model, token_ids, centroid, base, ks, rankings)
            keeps = keep_results(model, token_ids, centroid_matrix, true_index, ks, rankings)
            done += 1
            print(
                f"[{done}/{num_texts}] {author} {text_id}: {len(scores)} tokens, "
                f"base {base:.4f}, full rank {keeps[0][4]}"
            )

            for position, score in enumerate(scores.tolist(), start=1):
                score_rows.append([author, text_id, position, tokens[position], score])
            for result in removals:
                removal_rows.append([author, text_id, *result])
            for result in keeps:
                keep_rows.append([author, text_id, *result])

    os.makedirs(path, exist_ok=True)
    write_csv(os.path.join(path, "scores.csv"), ["author", "text_id", "position", "token", "score"], score_rows)
    write_csv(os.path.join(path, "removal.csv"), ["author", "text_id", "k", "selection", "seed", "similarity"], removal_rows)
    write_csv(os.path.join(path, "keep.csv"), ["author", "text_id", "k", "selection", "seed", "similarity", "rank"], keep_rows)
    write_settings(path, {
        "dataset": dataset,
        "model": model_name,
        "centroids": args.centroids,
        "split": "test",
        "total": "all" if args.total is None else args.total,
        "per_author": "all" if per_author is None else per_author,
        "sample_seed": SAMPLE_SEED,
        "ks": KS,
        "random_seeds": RANDOM_SEEDS,
        "perturbation": "doc_mean",
        "mode": "plain",
    })
    print("saved", path)


if __name__ == "__main__":
    main()
