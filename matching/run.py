# matching: can the signatures attribute unseen test comments? TF-SVM and Δ-sum on each author's
# top-k words, against random words and the full-model ceiling
#
# python -m matching.run --name <name> --signatures <signatures> --centroids <centroids> [--overwrite]
#
# writes: matching.csv and settings.json

import argparse
import csv
import os
import random
from collections import Counter

import scipy.sparse
import torch
from sklearn.svm import LinearSVC

from esaa import check_new_run, write_settings
from esaa.centroids import load_centroids
from esaa.data import load_texts
from esaa.model import load_model
from signatures.run import load_signatures

STEP = "matching"
SIGNATURE_TYPES = ["score1", "score1_d20", "score2", "frequency"]
KS = [1, 2, 5, 10, 20, 50, "all"]
RANDOM_SEEDS = list(range(10))
SVM_RANDOM_STATE = 0


def load_inputs(signatures_name, centroids_name):
    # (signature table, vectors, signature settings, authors, centroid matrix)
    table, vectors, settings = load_signatures(signatures_name)
    authors, centroid_matrix, centroid_settings = load_centroids(centroids_name)
    # the two runs are made separately, so nothing else stops them from mismatching
    for key in ("dataset", "model"):
        if centroid_settings[key] != settings[key]:
            raise SystemExit(
                f"signatures {signatures_name!r} are for {key} {settings[key]!r}, "
                f"centroids {centroids_name!r} for {centroid_settings[key]!r}"
            )
    return table, vectors, settings, authors, centroid_matrix


def rows_by_author(table, authors):
    # {author: [(row in vectors.pt, row), ...]}
    by_author = {author: [] for author in authors}
    for i, row in enumerate(table):
        by_author[row["author"]].append((i, row))
    return by_author


def top_signatures(by_author, key, k):
    # each author's top k words by key ("all": all of them), ties by word
    signatures = {}
    for author, entries in by_author.items():
        ranked = sorted(entries, key=lambda entry: (-entry[1][key], entry[1]["word"]))
        if k != "all":
            ranked = ranked[:k]
        signatures[author] = ranked
    return signatures


def random_signatures(by_author, k, seed):
    # one generator per seed and k, authors in order
    rng = random.Random(seed)
    signatures = {}
    for author, entries in by_author.items():
        candidates = sorted(entries, key=lambda entry: entry[1]["word"])
        signatures[author] = rng.sample(candidates, min(k, len(candidates)))
    return signatures


def word_counts(model, texts_by_author, authors):
    # per comment (word counts, number of words) and its author's index, comments in author order
    counts = []
    labels = []
    for label, author in enumerate(authors):
        for text in texts_by_author[author]:
            _, tokens = model.tokenize(text)
            words = [word for word, _ in model.words(tokens)]
            counts.append((Counter(words), len(words)))
            labels.append(label)
    return counts, labels


def embed_texts(model, texts_by_author, authors):
    # plain embeddings, comments in author order
    embeddings = []
    for author in authors:
        for text in texts_by_author[author]:
            token_ids, _ = model.tokenize(text)
            embeddings.append(model.embed(token_ids)[0])
            if len(embeddings) % 100 == 0:
                print(f"embedded {len(embeddings)} test comments")
    return torch.stack(embeddings)


def tf_matrix(comment_counts, features):
    # rows: comments, columns: features, value = occurrences of the word / the comment's words
    column = {word: j for j, word in enumerate(features)}
    rows, cols, values = [], [], []
    for i, (counts, num_words) in enumerate(comment_counts):
        for word, count in counts.items():
            j = column.get(word)
            if j is not None:
                rows.append(i)
                cols.append(j)
                values.append(count / num_words)
    return scipy.sparse.csr_matrix((values, (rows, cols)), shape=(len(comment_counts), len(features)))


def fit_tf_svm(signatures, train_counts, train_labels):
    # (svm, features): the features are the union of all authors' signature words
    features = set()
    for entries in signatures.values():
        for _, row in entries:
            features.add(row["word"])
    features = sorted(features)
    svm = LinearSVC(class_weight="balanced", random_state=SVM_RANDOM_STATE)
    svm.fit(tf_matrix(train_counts, features), train_labels)
    return svm, features


def fit_delta_sum(signatures, authors, corrected):
    # one profile per author: the sum of its words' corrected Δ, length 1
    profiles = []
    for author in authors:
        rows = [i for i, _ in signatures[author]]
        profiles.append(corrected[rows].sum(dim=0))
    profiles = torch.stack(profiles)
    return profiles / profiles.norm(dim=1, keepdim=True)


def cosine_matrix(a, b):
    # (rows of a × rows of b)
    return torch.nn.functional.cosine_similarity(a.unsqueeze(1), b.unsqueeze(0), dim=2)


def evaluate(scores, labels):
    # (correct, reciprocal rank sum, total) from one score per comment and author;
    # ties count in the true author's favour
    true_scores = scores[torch.arange(len(labels)), labels]
    ranks = (scores > true_scores.unsqueeze(1)).sum(dim=1) + 1
    return (ranks == 1).sum().item(), (1.0 / ranks).sum().item(), len(labels)


def main():
    parser = argparse.ArgumentParser(description="TF-SVM and Δ-sum matching on the signatures")
    parser.add_argument("--name", required=True)
    parser.add_argument("--signatures", required=True)
    parser.add_argument("--centroids", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    path = check_new_run(STEP, args.name, args.overwrite)
    table, vectors, settings, authors, centroid_matrix = load_inputs(args.signatures, args.centroids)
    by_author = rows_by_author(table, authors)
    corrected = vectors["corrected"].double()
    val_mean = vectors["val_mean"].double()

    model = load_model(settings["model"])
    train_counts, train_labels = word_counts(model, load_texts(settings["dataset"], "train"), authors)
    test = load_texts(settings["dataset"], "test")
    test_counts, test_labels = word_counts(model, test, authors)
    test_labels = torch.tensor(test_labels)
    test_embeddings = embed_texts(model, test, authors).double()

    ceiling = evaluate(cosine_matrix(test_embeddings, centroid_matrix.double()), test_labels)
    rows = [["ceiling", "", "", "", *ceiling]]

    def match(signatures, signature, k, seed):
        svm, features = fit_tf_svm(signatures, train_counts, train_labels)
        # decision_function's columns follow svm.classes_, which must be the author indices
        assert list(svm.classes_) == list(range(len(authors)))
        svm_scores = torch.tensor(svm.decision_function(tf_matrix(test_counts, features)))
        rows.append(["tf_svm", signature, k, seed, *evaluate(svm_scores, test_labels)])
        profiles = fit_delta_sum(signatures, authors, corrected)
        delta_scores = cosine_matrix(test_embeddings - val_mean, profiles)
        rows.append(["delta_sum", signature, k, seed, *evaluate(delta_scores, test_labels)])

    for k in KS:
        for signature in SIGNATURE_TYPES:
            match(top_signatures(by_author, signature, k), signature, k, "")
        if k != "all":
            for seed in RANDOM_SEEDS:
                match(random_signatures(by_author, k, seed), "random", k, seed)
        print(f"k = {k} done")

    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "matching.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "signature", "k", "seed", "correct", "rr_sum", "total"])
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
            "random_seeds": RANDOM_SEEDS,
            "svm": {"model": "LinearSVC", "class_weight": "balanced", "random_state": SVM_RANDOM_STATE},
            "test": "all test comments",
        },
    )
    print("saved", path)


if __name__ == "__main__":
    main()
