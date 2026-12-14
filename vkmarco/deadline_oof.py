"""Check a query-length gate using out-of-fold predictions on Fit only."""
from pathlib import Path
from time import perf_counter

import numpy as np

from .data_io import atomic_json
from .deadline_models import ARTIFACTS, MODELS, OUTPUT, fit_model, load_features, persist_model, read_json, score_model, seconds_left
from .domain_prior import NAMES, encode
from .ltr_artifacts import get_report
from .ltr_data import RankingData
from .metrics import ndcg_by_query, normalize_by_query


ANCHORS = ("E23", "E19.all")
LENGTH_REGIONS = (3, 6)
GRID = (.05, .15, .25, .35, .45, .55)


def length_region(values):
    return np.searchsorted(LENGTH_REGIONS, values, side="left")


def oof():
    summary = ARTIFACTS / "adaptive_oof.json"
    if summary.exists() or seconds_left() < 210:
        return
    begin = perf_counter()
    data = load_features("fit")
    qid, query_index = np.unique(data.qid, return_inverse=True)
    rng = np.random.default_rng(907)
    fold_by_query = rng.permutation(len(qid)) % 2
    folds = fold_by_query[query_index]
    with np.load(OUTPUT / "extended/document_domains.npz") as source:
        domains = source["ids"][:, data.did]
    domain_positions = [data.names.index(name) for name in NAMES]
    raw = {name: np.empty(len(data.label), dtype=np.float64) for name in ANCHORS}
    for fold in (0, 1):
        train_rows = folds != fold
        x = data.x.copy()
        x[:, domain_positions] = np.column_stack([encode(data.qid, lookup, data.label, train_rows) for lookup in domains])
        fold_data = RankingData(x, data.names, data.qid, data.did, data.object_id, data.label)
        del x
        train, valid = fold_data.take(train_rows), fold_data.take(~train_rows)
        del fold_data
        for name in ANCHORS:
            report = get_report(OUTPUT, name)
            params = {**report["params"], "iterations": report["best_iteration"]}
            path = MODELS / f"oof_{name}_fold{fold}.cbm"
            print(f"OOF {fold} {name}: {len(train.groups())} Fit queries", flush=True)
            model, _, trees = fit_model("catboost", train.columns(report["names"]), None, params, "GPU")
            raw[name][~train_rows] = score_model(model, valid.columns(report["names"]), "catboost", trees)
            persist_model(model, path)
            del model
        del train, valid
    standard = [normalize_by_query(raw[name], data.qid) for name in ANCHORS]
    lengths = data.x[:, data.names.index("query_length")]
    starts = np.r_[0, np.cumsum(data.groups())][:-1]
    regions = length_region(lengths[starts])
    metrics = np.array([ndcg_by_query(data.qid, data.label, (1 - w) * standard[0] + w * standard[1], data.did)
                        for w in GRID])
    global_optimum = GRID[int(np.argmax(metrics.mean(axis=1)))]
    local_optima = [GRID[int(np.argmax(metrics[:, regions == i].mean(axis=1)))] for i in range(len(LENGTH_REGIONS) + 1)]
    shifts = np.clip((np.asarray(local_optima) - global_optimum) / 2, -.12, .12)
    row_weights = global_optimum + shifts[length_region(lengths)]
    result = ndcg_by_query(data.qid, data.label, (1 - row_weights) * standard[0] + row_weights * standard[1], data.did)
    delta = result - metrics[GRID.index(global_optimum)]
    fold_deltas = [float(delta[fold_by_query == fold].mean()) for fold in (0, 1)]
    np.savez_compressed(ARTIFACTS / "adaptive_oof_predictions.npz", qid=data.qid, did=data.did,
                        label=data.label, folds=folds, **raw)
    output = {"grid": GRID, "length_regions": LENGTH_REGIONS, "global_optimum": global_optimum,
              "region_optima": local_optima, "shifts": shifts.tolist(), "delta": float(delta.mean()),
              "fold_deltas": fold_deltas, "allow_dev_trial": bool(delta.mean() > .0004 and min(fold_deltas) > 0),
              "training_scope": "two grouped OOF folds of Fit with recomputed domain priors",
              "fit_queries": len(qid), "seconds": perf_counter() - begin}
    atomic_json(summary, output)
    print(output, flush=True)


if __name__ == "__main__":
    oof()
