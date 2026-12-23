# signatures: per author and word, how much the author's val comments depend on the word
#
# python -m signatures.run --name <name> --dataset <dataset>
#                          [--model luar-mud] [--count 50|all] [--overwrite]
#
# Writes:
# - `signatures.csv`: one row per author and word: `author, word, n, cosine_shift, cosine_shift_d20, effect_vector, frequency`
# - `vectors.pt`: `rows`, raw and corrected \Delta per row, `val_mean`
# - `settings.json`

import argparse
import csv
import os
from collections import Counter

import torch

from esaa import check_new_run, read_settings, run_path, write_settings
from esaa.centroids import parse_count
from esaa.data import load_texts, sample_ids
from esaa.model import MODELS, load_model

STEP = "signatures"
DEFAULT_COUNT = 50
SAMPLE_SEED = 0
# a word gets a replaced variant only if it occurs at least this often in its author's sample
MIN_COUNT = 2
# damping × n / (n + d) keeps words found in few comments from ranking high
DAMPING = 5
# sensitivity check for the cosine shift only, not a main setting
DAMPING_D20 = 20


def prepare_comments(model, val, samples):
    # all comments are split into words before any embedding, since the minimum-occurrence rule
    # needs the author's whole sample
    comments = []
    occurrences = {author: Counter() for author in samples}
    for author, ids in samples.items():
        for text_id in ids:
            token_ids, tokens = model.tokenize(val[author][text_id])
            positions = {}
            for word, word_positions in model.words(tokens):
                positions.setdefault(word, []).extend(word_positions)
                occurrences[author][word] += 1
            comments.append((author, token_ids, positions))
    return comments, occurrences


def embed_comments(model, comments, occurrences):
    # (per author and word: the comments' plain and replaced embeddings, all plain embeddings)
    gathered = {author: {} for author in occurrences}
    plain_embeddings = []
    for i, (author, token_ids, positions) in enumerate(comments):
        words = [word for word in positions if occurrences[author][word] >= MIN_COUNT]
        replace = [[]]
        for word in words:
            replace.append(positions[word])
        embeddings = model.embed(token_ids, replace)
        plain_embeddings.append(embeddings[0])
        for word, replaced in zip(words, embeddings[1:]):
            plain_list, replaced_list = gathered[author].setdefault(word, ([], []))
            plain_list.append(embeddings[0])
            replaced_list.append(replaced)
        print(
            f"[{i + 1}/{len(comments)}] {author}: {len(token_ids) - 2} tokens, {len(words)} words"
        )
    return gathered, plain_embeddings


def raw_scores(plain, replaced):
    # float64, as in the old repo
    plain = torch.stack(plain).double()
    replaced = torch.stack(replaced).double()
    cosine_shift = (
        1
        - torch.nn.functional.cosine_similarity(
            plain.mean(dim=0), replaced.mean(dim=0), dim=0
        ).item()
    )
    delta = (plain - replaced).mean(dim=0)
    return cosine_shift, delta


def frequencies(occurrences):
    # a word's share of all word occurrences in the author's sample
    freq = {}
    for author, counts in occurrences.items():
        total = sum(counts.values())
        freq[author] = {}
        for word, count in counts.items():
            freq[author][word] = count / total
    return freq


def score_words(gathered, occurrences):
    # (signatures.csv rows, raw and corrected Delta in the same row order)
    authors = list(gathered)
    raw = {}
    for author in authors:
        raw[author] = {}
        for word, (plain, replaced) in gathered[author].items():
            raw[author][word] = raw_scores(plain, replaced)

    # zero-filled background: summed over the authors that have the word, divided by all authors
    bg_cosine_shift = {}
    bg_delta = {}
    for author in authors:
        for word, (cosine_shift, delta) in raw[author].items():
            bg_cosine_shift[word] = bg_cosine_shift.get(word, 0.0) + cosine_shift
            bg_delta[word] = bg_delta.get(word, torch.zeros_like(delta)) + delta
    for word in bg_cosine_shift:
        bg_cosine_shift[word] = bg_cosine_shift[word] / len(authors)
        bg_delta[word] = bg_delta[word] / len(authors)

    freq = frequencies(occurrences)
    rows = []
    raw_deltas = []
    corrected_deltas = []
    for author in authors:
        for word, (cosine_shift, delta) in raw[author].items():
            # the comments of the author's sample that contain the word
            n = len(gathered[author][word][0])
            corrected_delta = delta - bg_delta[word]
            bgf = 0.0
            for other in authors:
                bgf += freq[other].get(word, 0.0)
            bgf = bgf / len(authors)
            rows.append(
                [
                    author,
                    word,
                    n,
                    (cosine_shift - bg_cosine_shift[word]) * n / (n + DAMPING),
                    (cosine_shift - bg_cosine_shift[word]) * n / (n + DAMPING_D20),
                    corrected_delta.norm().item() * n / (n + DAMPING),
                    (freq[author][word] - bgf) * n / (n + DAMPING),
                ]
            )
            raw_deltas.append(delta)
            corrected_deltas.append(corrected_delta)
    return rows, raw_deltas, corrected_deltas


def load_signatures(name):
    # (signatures.csv rows, vectors.pt, settings). Row i of the table is row i of the vectors
    settings = read_settings(STEP, name)
    path = run_path(STEP, name)
    with open(os.path.join(path, "signatures.csv"), newline="") as f:
        table = list(csv.DictReader(f))
    for row in table:
        row["n"] = int(row["n"])
        for column in (
            "cosine_shift",
            "cosine_shift_d20",
            "effect_vector",
            "frequency",
        ):
            row[column] = float(row[column])
    vectors = torch.load(os.path.join(path, "vectors.pt"))
    return table, vectors, settings


def main():
    parser = argparse.ArgumentParser(
        description="word signatures per author from val comments"
    )
    parser.add_argument("--name", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", default="luar-mud", choices=sorted(MODELS))
    parser.add_argument("--count", type=parse_count, default=DEFAULT_COUNT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    path = check_new_run(STEP, args.name, args.overwrite)
    val = load_texts(args.dataset, "val")
    samples = sample_ids(val, args.count, SAMPLE_SEED)

    model = load_model(args.model)
    comments, occurrences = prepare_comments(model, val, samples)
    gathered, plain_embeddings = embed_comments(model, comments, occurrences)
    rows, raw_deltas, corrected_deltas = score_words(gathered, occurrences)

    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "signatures.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "author",
                "word",
                "n",
                "cosine_shift",
                "cosine_shift_d20",
                "effect_vector",
                "frequency",
            ]
        )
        writer.writerows(rows)
    torch.save(
        {
            # row i of raw and corrected belongs to row i of signatures.csv
            "rows": [[row[0], row[1]] for row in rows],
            "raw": torch.stack(raw_deltas).float(),
            "corrected": torch.stack(corrected_deltas).float(),
            # mean plain embedding of all sampled val comments, for Delta-sum in Matching
            "val_mean": torch.stack(plain_embeddings).double().mean(dim=0).float(),
        },
        os.path.join(path, "vectors.pt"),
    )
    write_settings(
        path,
        {
            "dataset": args.dataset,
            "model": args.model,
            "split": "val",
            "count": "all" if args.count is None else args.count,
            "sample_seed": SAMPLE_SEED,
            "unit": "word",
            "min_count": MIN_COUNT,
            "damping": DAMPING,
            "damping_d20": DAMPING_D20,
            "background": "zero-filled",
            "perturbation": "doc_mean",
            "mode": "plain",
        },
    )
    print("saved", path)


if __name__ == "__main__":
    main()
