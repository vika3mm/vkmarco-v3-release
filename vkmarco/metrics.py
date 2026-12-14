import numpy as np


_DISCOUNT = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))


def _layout(query_ids):
    starts = np.r_[0, np.flatnonzero(query_ids[1:] != query_ids[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(query_ids)])
    positions = np.arange(len(query_ids)) - np.repeat(starts, sizes)
    weights = np.zeros(len(query_ids), dtype=np.float64)
    top = positions < 10
    weights[top] = _DISCOUNT[positions[top]]
    return starts, sizes, weights


def ndcg_by_query(query_ids, labels, scores, tie_keys):
    """nDCG@10 in QueryId order, using ascending tie_keys on equal scores."""
    query_ids, labels, scores, tie_keys = map(np.asarray, (query_ids, labels, scores, tie_keys))
    if not (query_ids.ndim == labels.ndim == scores.ndim == tie_keys.ndim == 1
            and len(query_ids) == len(labels) == len(scores) == len(tie_keys) and len(labels)):
        raise ValueError("nDCG expects non-empty equally sized one-dimensional arrays")
    scores = scores.astype(np.float64, copy=False)
    if not np.isfinite(scores).all() or not np.isin(labels, (0, 1, 2, 3)).all():
        raise ValueError("Invalid relevance label or prediction")
    order = np.lexsort((tie_keys, -scores, query_ids))
    ideal = np.lexsort((-labels.astype(np.int8), query_ids))
    starts, _, weights = _layout(query_ids[order])
    gains = np.exp2(labels.astype(np.float64)) - 1
    observed = np.add.reduceat(gains[order] * weights, starts)
    maximum = np.add.reduceat(gains[ideal] * weights, starts)
    return np.divide(observed, maximum, out=np.zeros_like(observed), where=maximum > 0)


def ndcg_at_10(query_ids, labels, scores, tie_keys):
    """Macro average of per-query nDCG@10."""
    return float(np.mean(ndcg_by_query(query_ids, labels, scores, tie_keys)))


def normalize_by_query(scores, sorted_query_ids):
    """Population z-score for candidates that are contiguous by QueryId."""
    scores = np.asarray(scores, dtype=np.float64)
    starts, sizes, _ = _layout(sorted_query_ids)
    means = np.add.reduceat(scores, starts) / sizes
    centered = scores - np.repeat(means, sizes)
    scales = np.sqrt(np.add.reduceat(centered**2, starts) / sizes)
    return centered / np.repeat(np.maximum(scales, 1e-6), sizes)
