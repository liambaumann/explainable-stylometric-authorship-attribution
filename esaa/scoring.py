# occlusion scoring with doc_mean. Scores skip <s> and </s> so scores[i] is position i + 1

import torch


def similarities(model, token_ids, centroid, replace):
    embeddings = model.embed(token_ids, replace)
    return torch.nn.functional.cosine_similarity(embeddings, centroid.unsqueeze(0), dim=1)


def occlusion_scores(model, token_ids, centroid, n=1):
    # score: how much the similarity drops when only the n tokens from this position on are replaced
    starts = range(1, len(token_ids) - n)
    sims = similarities(model, token_ids, centroid, [[]] + [list(range(s, s + n)) for s in starts])
    base = sims[0]
    return base.item(), base - sims[1:]


def positions_by_score(scores, descending=True):
    # in case of ties: lower position first
    order = torch.argsort(scores, descending=descending, stable=True)
    return (order + 1).tolist()
