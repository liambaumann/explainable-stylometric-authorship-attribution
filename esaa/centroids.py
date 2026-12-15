# author centroids: computed once by this step and saved in results/centroids/<name>/
#
# python -m esaa.centroids --dataset <dataset> --name <name>
#                            [--model luar-mud] [--count 50|all] [--overwrite]
#
# writes: centroids.pt (authors), texts.csv (the train texts used) and settings.json

import argparse
import csv
import os

import torch

from esaa import check_new_run, read_settings, run_path, write_settings
from esaa.data import load_texts, sample_ids

STEP = "centroids"
DEFAULT_COUNT = 50

SEED = 0


def compute_centroids(model, dataset, count=DEFAULT_COUNT, seed=SEED):
    # (authors, centroids of shape (authors, H), {author: train text ids}). count=None uses
    # every train text
    train = load_texts(dataset, "train")
    samples = sample_ids(train, count, seed)
    rows = []
    for i, (author, ids) in enumerate(samples.items()):
        print(f"[{i + 1}/{len(samples)}] {author}: {len(ids)} texts")
        rows.append(model.embed_author([train[author][j] for j in ids]))
    return list(samples), torch.stack(rows), samples


def save_centroids(name, authors, centroids, samples, settings):
    path = run_path(STEP, name)
    os.makedirs(path, exist_ok=True)
    torch.save(
        {"authors": authors, "centroids": centroids}, os.path.join(path, "centroids.pt")
    )
    with open(os.path.join(path, "texts.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["author", "text_id"])
        for author, ids in samples.items():
            writer.writerows([author, i] for i in ids)
    write_settings(path, settings)
    return path


def load_centroids(name):
    # (authors, centroids of shape (authors, H), settings)
    settings = read_settings(STEP, name)
    saved = torch.load(os.path.join(run_path(STEP, name), "centroids.pt"))
    return saved["authors"], saved["centroids"], settings


def parse_count(value):
    return None if value == "all" else int(value)


def main():
    from esaa.model import MODELS, load_model

    parser = argparse.ArgumentParser(description="compute and save author centroids")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", default="luar-mud", choices=sorted(MODELS))
    parser.add_argument("--count", type=parse_count, default=DEFAULT_COUNT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    check_new_run(STEP, args.name, args.overwrite)
    model = load_model(args.model)
    authors, centroids, samples = compute_centroids(
        model, args.dataset, args.count, SEED
    )
    settings = {
        "dataset": args.dataset,
        "model": args.model,
        "count": "all" if args.count is None else args.count,
        "seed": SEED,
    }
    print("saved", save_centroids(args.name, authors, centroids, samples, settings))


if __name__ == "__main__":
    main()
