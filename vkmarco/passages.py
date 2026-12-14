import re
from bisect import bisect_left
from collections import Counter


WORD = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text):
    return WORD.findall(text.lower().replace("ё", "е"))


def windows(length, size=96, stride=64):
    if length <= size:
        return [(0, length)]
    starts = list(range(0, length - size + 1, stride))
    if starts[-1] != length - size:
        starts.append(length - size)
    return [(start, start + size) for start in starts]


def passage_scores(length, positions, weights, *, size=96, stride=64):
    """Score only windows reached by a query hit; soft BM25 length normalisation."""
    bounds = windows(length, size, stride)
    hits = Counter()
    for token, occurrences in positions.items():
        candidate_windows = set()
        # A dense term is cheaper to count once per window.
        if len(occurrences) >= len(bounds):
            candidate_windows = range(len(bounds))
        else:
            for position in occurrences:
                w = min(position // stride, len(bounds) - 1)
                for index in range(max(0, w - (size + stride - 1) // stride), min(len(bounds), w + 2)):
                    start, end = bounds[index]
                    if start <= position < end:
                        candidate_windows.add(index)
        weight = weights.get(token, 1.0)
        for index in candidate_windows:
            start, end = bounds[index]
            count = bisect_left(occurrences, end) - bisect_left(occurrences, start)
            if count:
                norm = 0.3 + 0.7 * (end - start) / size
                hits[index] += weight * 2.2 * count / (count + 1.2 * max(norm, 0.30))
    ranked = sorted(hits.items(), key=lambda item: (-item[1], item[0]))
    if not ranked:
        return [(bounds[0][0], bounds[0][1], 0.0)]
    return [(bounds[idx][0], bounds[idx][1], score) for idx, score in ranked]


def select_passages(body, query_tokens, weights):
    """Choose two distinct Body excerpts with their original characters and casing."""
    matches = list(WORD.finditer(body))
    terms = set(query_tokens)
    hits = {term: [] for term in terms}
    for position, match in enumerate(matches):
        term = match.group().lower().replace("ё", "е")
        if term in hits:
            hits[term].append(position)
    chosen = passage_scores(len(matches), {term: values for term, values in hits.items() if values}, weights)
    first = chosen[0]
    second = next((window for window in chosen[1:] if
                   max(0, min(first[1], window[1]) - max(first[0], window[0])) <= 32), None)

    def excerpt(window):
        start, end, _ = window
        return body[matches[start].start():matches[end - 1].end()][:1400] if end > start else ""

    return excerpt(first), excerpt(second) if second else ""
