# occlusion scoring with doc_mean. Scores skip <s> and </s> so scores[i] is position i + 1

import torch


def similarities(model, token_ids, centroid, replace):
    embeddings = model.embed(token_ids, replace)
    return torch.nn.functional.cosine_similarity(embeddings, centroid.unsqueeze(0), dim=1)


def occlusion_scores(model, token_ids, centroid):
    # score: how much the similarity drops when only this token is replaced
    content_positions = range(1, len(token_ids) - 1)
    sims = similarities(model, token_ids, centroid, [[]] + [[p] for p in content_positions])
    base = sims[0]
    return base.item(), base - sims[1:]


def positions_by_score(scores, descending=True):
    # in case of ties: lower position first
    order = torch.argsort(scores, descending=descending, stable=True)
    return (order + 1).tolist()
