import re
import unicodedata
from bisect import bisect_left
from collections import Counter
from functools import lru_cache
from math import log1p, sqrt
from urllib.parse import unquote, urlsplit

from .passages import WORD, passage_scores


MORPH = (
    "bm25_body", "bm25_title", "bm25f", "text_coverage", "title_coverage", "body_coverage",
    "idf_coverage", "extra_matches", "title_tf", "body_tf",
)
POSITION = (
    "exact_title", "exact_body", "bigram_title", "bigram_body", "trigram_title", "trigram_body",
    "ordered_coverage", "adjacent_inverse_distance", "first_hit", "first_hit_rel",
    "matched_window", "full_window", "window_density", "hit_density",
    "passage_bm25_max", "passage_bm25_top3_mean", "passage_start_rel", "passage_coverage",
    "passage_weighted_coverage", "passage_exact", "passage_bigram", "lead_coverage",
)
URL = (
    "host_matches", "path_matches", "decoded_path_matches", "queryparam_matches", "host_coverage",
    "path_coverage", "host_translit", "path_translit", "path_depth", "unique_segments",
    "params", "has_params", "subdomains", "has_percent", "decoded_delta",
    "host_char_jaccard", "path_char_jaccard", "url_exact_phrase",
)
SIM = (
    "tfidf_title", "tfidf_body", "tfidf_passage", "jaccard_title", "jaccard_body", "jaccard_passage",
    "weighted_title_passage", "char_title", "char_passage", "char_cover_title", "char_cover_passage",
    "typo_title", "typo_passage", "partial_title", "partial_passage",
)
FAMILIES = {
    "E12": tuple(f"{prefix}_{name}" for prefix in ("yo", "stem") for name in MORPH),
    "E13": tuple(f"pos_{name}" for name in POSITION),
    "E14": tuple(f"adv_url_{name}" for name in URL),
    "E15": tuple(f"sim_{name}" for name in SIM),
}
SCOPED_NAMES = FAMILIES["E13"] + FAMILIES["E15"]
RUSSIAN = re.compile(r"[а-я]+\Z")
TRANSLIT = str.maketrans(dict(zip(
    "абвгдежзийклмнопрстуфхцчшщъыьэюя",
    ("a", "b", "v", "g", "d", "e", "zh", "z", "i", "y", "k", "l", "m", "n", "o", "p",
     "r", "s", "t", "u", "f", "kh", "ts", "ch", "sh", "shch", "", "y", "", "e", "yu", "ya"),
)))


def normalize(word):
    return word.replace("ё", "е")


def stemmer():
    from nltk.stem.snowball import RussianStemmer

    russian = RussianStemmer()

    @lru_cache(maxsize=180_000)
    def stem(word):
        fixed = normalize(word)
        return russian.stem(fixed) if len(fixed) >= 3 and RUSSIAN.fullmatch(fixed) else fixed

    return stem


def words(text):
    return WORD.findall(text.lower())


def _norm_word_forms(counter, stem):
    yo, stems = Counter(), Counter()
    for word, count in counter.items():
        yo[normalize(word)] += count
        stems[stem(word)] += count
    return yo, stems


def postings(tokens, wanted):
    out = {}
    for offset, token in enumerate(tokens):
        if token in wanted:
            found = out.get(token)
            if found is None:
                out[token] = [offset]
            else:
                found.append(offset)
    return out


def min_window(position_by_term):
    """Length of the shortest contiguous window containing all supplied terms."""
    events = sorted((offset, term) for term, offsets in position_by_term.items() for offset in offsets)
    if not events:
        return 0
    queue, left, count = {}, 0, 0
    best = events[-1][0] - events[0][0] + 1
    for offset, term in events:
        if term not in queue:
            count += 1
            queue[term] = 0
        queue[term] += 1
        while count == len(position_by_term):
            start, left_term = events[left]
            best = min(best, offset - start + 1)
            queue[left_term] -= 1
            if not queue[left_term]:
                del queue[left_term]
                count -= 1
            left += 1
    return best


def _occurs(phrase, tokens, positions):
    if not phrase:
        return False
    expected = tuple(phrase)
    return any(tuple(tokens[start:start + len(expected)]) == expected for start in positions.get(expected[0], ()))


def _ngrams_match(grams, tokens, positions):
    return sum(_occurs(gram, tokens, positions) for gram in grams) / max(1, len(grams))


def _ordered(query, positions):
    # Longest ordered subsequence, keeping the earliest feasible document offset at each length.
    endpoints = [-1]
    for term in query:
        values = positions.get(term, ())
        if not values:
            continue
        for length in range(len(endpoints) - 1, -1, -1):
            index = bisect_left(values, endpoints[length] + 1)
            if index < len(values):
                position = values[index]
                if length + 1 == len(endpoints):
                    endpoints.append(position)
                elif position < endpoints[length + 1]:
                    endpoints[length + 1] = position
    return (len(endpoints) - 1) / max(1, len(query))


def position_common(context, title, body, title_positions, body_positions):
    q, unique, bigrams, trigrams = (context[key] for key in ("q", "unique", "bigrams", "trigrams"))
    window = min_window(body_positions)
    first = min((positions[0] for positions in body_positions.values()), default=len(body))
    proximity = 0.0
    for first_word, second_word in bigrams:
        first_occurrences = body_positions.get(first_word, ())
        second_occurrences = body_positions.get(second_word, ())
        best = len(body) + 1
        for offset in first_occurrences:
            index = bisect_left(second_occurrences, offset + 1)
            if index < len(second_occurrences):
                best = min(best, second_occurrences[index] - offset)
                if best == 1:
                    break
        if best <= len(body):
            proximity += 1 / best
    return (
        _occurs(q, title, title_positions), _occurs(q, body, body_positions),
        _ngrams_match(bigrams, title, title_positions), _ngrams_match(bigrams, body, body_positions),
        _ngrams_match(trigrams, title, title_positions), _ngrams_match(trigrams, body, body_positions),
        _ordered(q, body_positions), proximity / max(1, len(bigrams)), first, first / max(1, len(body)),
        window, window if len(body_positions) == len(unique) else 0,
        len(body_positions) / max(1, window), sum(map(len, body_positions.values())) / max(1, len(body)),
    )


def position_passage(context, body, positions, weight):
    ranked = passage_scores(len(body), positions, weight)
    start, end, best = ranked[0]
    passage = body[start:end]
    in_passage = set(context["unique"]).intersection(passage)
    query = context["q"]
    small_postings = postings(passage, in_passage)
    top = ranked[:3]
    features = (best, sum(item[2] for item in top) / len(top), start / max(1, len(body)),
                len(in_passage) / max(1, len(context["unique"])),
                _coverage(in_passage, weight, context["unique"]),
                _occurs(query, passage, small_postings),
                _ngrams_match(context["bigrams"], passage, small_postings),
                sum(any(offset < 96 for offset in values[:1]) for values in positions.values())
                / max(1, len(context["unique"])))
    return features, passage


def chargrams(tokens):
    text = " " + " ".join(tokens) + " "
    return {text[i:i + 3] for i in range(len(text) - 2)}


def jaccard(first, second):
    return len(first & second) / max(1, len(first | second))


def _query_variants(terms):
    deleted, swapped = {}, {}
    for token in terms:
        if not 4 <= len(token) <= 24:
            continue
        for i in range(len(token)):
            deleted.setdefault(token[:i] + token[i + 1:], set()).add(token)
            if i + 1 < len(token):
                swapped.setdefault(token[:i] + token[i + 1] + token[i] + token[i + 2:], set()).add(token)
    return deleted, swapped


def _fuzzy(context, document):
    query = context["unique"]
    missing = query - document
    if not missing:
        return 0.0, 0.0
    deleted_q, swapped = context["variants"]
    allowed = context["fuzzy_lengths"]
    edits, partial = set(), set()
    for word in document:
        if len(word) not in allowed:
            continue
        edits.update(deleted_q.get(word, ()))
        edits.update(swapped.get(word, ()))
        for i in range(len(word)):
            shortened = word[:i] + word[i + 1:]
            if shortened in missing and len(shortened) >= 4:
                edits.add(shortened)
            edits.update(deleted_q.get(shortened, ()))
        if len(word) >= 4:
            for term in missing:
                if len(term) >= 4 and len(term) != len(word) and (word.startswith(term) or term.startswith(word)):
                    partial.add(term)
    return len(edits & missing) / len(query), len(partial) / len(query)


def _coverage(found, weight, query):
    return sum(weight[token] for token in found) / max(1e-10, sum(weight[token] for token in query))


def _cosine(query_tf, document, weight, norm=None):
    query_norm = sqrt(sum(((1 + log1p(count - 1)) * weight[token]) ** 2 for token, count in query_tf.items()))
    if norm is None:
        norm = document_norm(document, weight)
    product = sum((1 + log1p(query_count - 1)) * (1 + log1p(document[token] - 1)) * weight[token] ** 2
                  for token, query_count in query_tf.items() if token in document)
    return min(1.0, product / (query_norm * norm)) if query_norm and norm else 0.0


def document_norm(counter, weight):
    """TF–IDF norm projected onto the known query-token vocabulary."""
    return sqrt(sum(((1 + log1p(count - 1)) * weight[word]) ** 2 for word, count in counter.items() if word in weight))


def sim_common(context, title_tokens, title_words, passage):
    qchars = context["chars"]
    title_chars, passage_chars = chargrams(title_tokens), chargrams(passage)
    passage_counter = Counter(passage)
    passage_words = set(passage_counter)
    title_typo, title_partial = _fuzzy(context, title_words)
    passage_typo, passage_partial = _fuzzy(context, passage_words)
    return passage_counter, passage_words, (
        jaccard(qchars, title_chars), jaccard(qchars, passage_chars),
        len(qchars & title_chars) / max(1, len(qchars)), len(qchars & passage_chars) / max(1, len(qchars)),
        title_typo, passage_typo, title_partial, passage_partial,
    )


def similarities(context, title, body, title_words, body_words, passage, weight, norms, common):
    passage_counter, passage_words, additional = common
    query = context["unique"]
    return (
        _cosine(context["tf"], title, weight, norms[0]), _cosine(context["tf"], body, weight, norms[1]),
        _cosine(context["tf"], passage_counter, weight),
        jaccard(query, title_words), jaccard(query, body_words), jaccard(query, passage_words),
        _coverage(query & (title_words | passage_words), weight, query), *additional,
    )


def _host_ascii(host):
    try:
        return ".".join(label.encode("ascii").decode("idna") if label.startswith("xn--") else label
                        for label in host.split("."))
    except UnicodeError:
        return host


def url_parts(value):
    value = value.strip()
    try:
        parsed = urlsplit(value if "://" in value or value.startswith("//") else "//" + value)
        host, path, query = _host_ascii(parsed.hostname or ""), parsed.path, parsed.query
    except ValueError:
        host, path, query = "", value.partition("?")[0], value.partition("?")[2]
    decoded_path = unquote(path)
    raw_segments = [item for item in path.split("/") if item]
    zone = lambda part: set(normalize(word) for word in words(part))
    return (zone(host), zone(path), zone(decoded_path), zone(unquote(query)), len(raw_segments),
            len(set(raw_segments)), len(query.split("&")) if query else 0, max(0, host.count(".") - 1),
            "%" in value, max(0, len(path) - len(decoded_path)),
            words(unicodedata.normalize("NFC", host)), words(unicodedata.normalize("NFC", decoded_path)))


def url_features(context, parsed):
    host, plain, path, params, depth, segments, n_params, subdomains, percent, delta, host_tokens, path_tokens = parsed
    q = context["yo"]
    translit = context["translit"]
    host_hits, path_hits = len(host & q), len(path & q)
    return (host_hits, len(plain & q), path_hits, len(params & q),
            host_hits / max(1, len(q)), path_hits / max(1, len(q)), len(host & translit), len(path & translit),
            depth, segments, n_params, n_params > 0, subdomains, percent, delta,
            jaccard(context["chars"], chargrams(host_tokens)), jaccard(context["chars"], chargrams(path_tokens)),
            bool(context["yo_phrase"] and f" {context['yo_phrase']} " in f" {' '.join(map(normalize, path_tokens))} "))


def query_context(tokens, stem):
    unique = set(tokens)
    yo = set(map(normalize, tokens))
    return {"q": tokens, "unique": unique, "tf": Counter(tokens), "chars": chargrams(tokens), "yo": yo,
            "yo_phrase": " ".join(map(normalize, tokens)), "translit": {word.translate(TRANSLIT) for word in yo if RUSSIAN.fullmatch(word)},
            "bigrams": list(dict.fromkeys(zip(tokens, tokens[1:]))), "trigrams": list(dict.fromkeys(zip(tokens, tokens[1:], tokens[2:]))),
            "variants": _query_variants(unique), "fuzzy_lengths": {len(word) + d for word in unique if 4 <= len(word) <= 24 for d in (-1, 0, 1)},
            "morph": (list(dict.fromkeys(map(normalize, tokens))), list(dict.fromkeys(map(stem, tokens))))}
