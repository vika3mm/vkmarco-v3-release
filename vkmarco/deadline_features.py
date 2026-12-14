"""Derive query-relative and domain features without reading corpus text."""
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from .deadline_models import ARTIFACTS, OUTPUT, read_json
from .domain_prior import encode
from .ltr_data import RankingData


RELATIVE = ("stem_bm25f", "sim_tfidf_title", "sim_tfidf_passage", "sim_char_title",
            "pos_passage_bm25_max", "domain_site_mean_gain")
RELATIVE_FIELDS = ("minmax", "from_median", "from_top", "from_runner_up", "percentile")


def _column(data, name):
    return data.x[:, data.names.index(name)]


def _attach(data, values, names):
    if not np.isfinite(values).all() or set(names) & set(data.names):
        raise ValueError("Invalid values or duplicate feature names")
    matrix = np.column_stack((data.x, values)).astype(np.float32, copy=False)
    return RankingData(np.ascontiguousarray(matrix), data.names + tuple(names), data.qid, data.did,
                       data.object_id, data.label)


def relative(data):
    x = data.x[:, [data.names.index(name) for name in RELATIVE]]
    out = np.empty((len(x), len(RELATIVE_FIELDS), len(RELATIVE)), dtype=np.float32)
    starts = np.r_[0, np.cumsum(data.groups())]
    for left, right in zip(starts[:-1], starts[1:]):
        group = x[left:right]
        low, top = group.min(axis=0), group.max(axis=0)
        runner_up = np.partition(group, -2, axis=0)[-2] if len(group) > 1 else top
        out[left:right, 0] = np.divide(group - low, top - low, out=np.zeros_like(group), where=top > low)
        out[left:right, 1] = group - np.median(group, axis=0)
        out[left:right, 2] = group - top
        out[left:right, 3] = group - runner_up
        out[left:right, 4] = rankdata(group, axis=0, method="average") / len(group)
    domain = _column(data, "domain_site_mean_gain")
    morphology = _column(data, "stem_bm25f")
    passage = _column(data, "sim_tfidf_passage")
    title = _column(data, "sim_tfidf_title")
    interactions = (domain * passage, domain * title, morphology / np.sqrt(1 + _column(data, "body_length")),
                    title * np.log1p(_column(data, "title_length")))
    names = [f"dq_{name}_{op}" for op in RELATIVE_FIELDS for name in RELATIVE]
    names += ["dq_domain_passage", "dq_domain_title", "dq_bm25_body_length", "dq_title_length_similarity"]
    return _attach(data, np.column_stack((out.reshape(len(x), -1), *interactions)), names)


def _unique_support(qid, did, domain, mapped, ref):
    domain_count = int(mapped.max()) + 1
    keys, group = np.unique(qid.astype(np.int64) * domain_count + domain, return_inverse=True)
    ref_domain = ref & (domain != 0)
    active = np.bincount(group[ref_domain], minlength=len(keys)) > 0
    query_counts = np.bincount(keys[active] % domain_count, minlength=domain_count)[domain] - active[group]
    doc_counts = np.bincount(did[ref], minlength=len(mapped))
    active_doc = (doc_counts > 0) & (mapped > 0)
    support = np.bincount(mapped[active_doc], minlength=domain_count)[domain]
    exclusive = ref_domain & (doc_counts[did] == 1)
    support -= np.bincount(group[exclusive], minlength=len(keys))[group]
    return np.log1p(query_counts).astype(np.float32), np.log1p(support).astype(np.float32)


def _domain_cache(scope):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS / f"domain_{scope}.npz"
    if path.exists():
        return path
    source = Path(read_json(OUTPUT / "run.json")["cache"])
    with np.load(source / "index.npz") as index:
        qid, did, labels, splits = (index[name] for name in ("qid", "did", "label", "split"))
    with np.load(OUTPUT / "extended/document_domains.npz") as artifact:
        domains = artifact["ids"]
    ref = splits == 0 if scope == "fit" else splits < 3
    values, names = [], []
    for kind, mapped in zip(("host", "site"), domains):
        domain = mapped[did]
        qsupport, docs = _unique_support(qid, did, domain, mapped, ref)
        values.extend((qsupport, docs))
        names.extend((f"dd_{kind}_log_queries", f"dd_{kind}_log_documents"))
        for smoothing in (6, 90):
            posterior = encode(qid, domain, labels, ref, smoothing=smoothing)
            for col, metric in enumerate(("label", "gain", "high", "best"), 1):
                values.append(posterior[:, col])
                names.append(f"dd_{kind}_{metric}_smooth{smoothing}")
    order = np.lexsort((did, qid))
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, names=names, qid=qid[order], did=did[order], values=np.column_stack(values)[order])
    temporary.rename(path)
    return path


def domain(data, scope):
    with np.load(_domain_cache(scope)) as cache:
        qid, did, expanded = (cache[name] for name in ("qid", "did", "values"))
        names = cache["names"].tolist()
    rows = np.isin(qid, np.unique(data.qid))
    if not np.array_equal(qid[rows], data.qid) or not np.array_equal(did[rows], data.did):
        raise ValueError("Domain inputs do not align with the fixed ranking groups")
    values = expanded[rows]
    qcount = np.expm1(values[:, names.index("dd_site_log_queries")])
    posterior = values[:, names.index("dd_site_gain_smooth6")]
    confidence = qcount / (qcount + 5)
    base = _column(data, "domain_site_mean_gain")
    features = (confidence, confidence * (posterior - base), posterior * _column(data, "sim_tfidf_passage"),
                posterior * _column(data, "sim_tfidf_title"), posterior * _column(data, "stem_text_coverage"))
    names += ["dd_site_confidence", "dd_site_gain_shift", "dd_site_gain_passage", "dd_site_gain_title",
              "dd_site_gain_coverage"]
    return _attach(data, np.column_stack((values, *features)), names)


def augment(data, feature_set, scope):
    if feature_set == "domain":
        return domain(data, scope)
    if feature_set == "relative":
        return relative(data)
    raise ValueError(f"Unknown feature set {feature_set}")
