# removal: similarity drop when a test text's k top, bottom or random tokens are replaced
#
# python -m removal.run --name <name> --centroids <centroids> [--total 50] [--overwrite]
#
# writes: scores.csv, removal.csv and settings.json

import argparse
import csv
import os
import random

from esaa import check_new_run, write_settings
from esaa.centroids import load_centroids
from esaa.data import load_texts, sample_ids
from esaa.model import load_model
from esaa.scoring import occlusion_scores, positions_by_score, similarities

STEP = "removal"
KS = [1, 2, 5, 10, 20, 50]
RANDOM_SEEDS = list(range(10))
SAMPLE_SEED = 0
DEFAULT_TOTAL = 50


def run_text(model, token_ids, centroid):
    # (base similarity, scores, [(k, selection, seed, similarity), ...])
    base, scores = occlusion_scores(model, token_ids, centroid)
    num_tokens = len(scores)

    top = positions_by_score(scores)
    bottom = positions_by_score(scores, descending=False)
    random_orders = {}
    for seed in RANDOM_SEEDS:
        order = list(range(1, num_tokens + 1))
        random.Random(seed).shuffle(order)
        random_orders[seed] = order

    variants = []
    for k in KS:
        if num_tokens <= k:
            continue
        variants.append((k, "top", "", top[:k]))
        variants.append((k, "bottom", "", bottom[:k]))
        for seed, order in random_orders.items():
            variants.append((k, "random", seed, order[:k]))
    if not variants:
        return base, scores, []

    sims = similarities(model, token_ids, centroid, [positions for *_, positions in variants])
    return base, scores, [(k, selection, seed, sim) for (k, selection, seed, _), sim in zip(variants, sims.tolist())]


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="similarity drop when top, bottom or random tokens are replaced")
    parser.add_argument("--name", required=True)
    parser.add_argument("--centroids", required=True)
    parser.add_argument("--total", type=int, default=DEFAULT_TOTAL)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    path = check_new_run(STEP, args.name, args.overwrite)
    authors, centroid_matrix, centroid_settings = load_centroids(args.centroids)
    centroids = dict(zip(authors, centroid_matrix))
    dataset, model_name = centroid_settings["dataset"], centroid_settings["model"]

    test = load_texts(dataset, "test")
    per_author = args.total // len(test)
    if per_author < 1:
        parser.error(f"--total {args.total} is less than one text per author ({len(test)} authors)")
    samples = sample_ids(test, per_author, SAMPLE_SEED)
    num_texts = sum(len(ids) for ids in samples.values())

    model = load_model(model_name)
    score_rows, removal_rows = [], []
    done = 0
    for author, ids in samples.items():
        for text_id in ids:
            token_ids, tokens = model.tokenize(test[author][text_id])
            base, scores, removals = run_text(model, token_ids, centroids[author])
            done += 1
            print(f"[{done}/{num_texts}] {author} {text_id}: {len(scores)} tokens, base {base:.4f}")

            removal_rows.append([author, text_id, 0, "full", "", base])
            score_rows.extend(
                [author, text_id, position, tokens[position], score]
                for position, score in enumerate(scores.tolist(), start=1)
            )
            removal_rows.extend([author, text_id, k, selection, seed, sim] for k, selection, seed, sim in removals)

    os.makedirs(path, exist_ok=True)
    write_csv(os.path.join(path, "scores.csv"), ["author", "text_id", "position", "token", "score"], score_rows)
    write_csv(os.path.join(path, "removal.csv"), ["author", "text_id", "k", "selection", "seed", "similarity"], removal_rows)
    write_settings(path, {
        "dataset": dataset,
        "model": model_name,
        "centroids": args.centroids,
        "split": "test",
        "total": args.total,
        "per_author": per_author,
        "sample_seed": SAMPLE_SEED,
        "ks": KS,
        "random_seeds": RANDOM_SEEDS,
        "perturbation": "doc_mean",
        "mode": "plain",
        "n": 1,
    })
    print("saved", path)


if __name__ == "__main__":
    main()
