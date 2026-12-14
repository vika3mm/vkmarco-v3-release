import csv
import itertools
import json
import shutil
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from . import submission
from .data_io import atomic_json
from .features import DEFAULT_BM25, DEFAULT_BM25F, PairFeatures, export_features
from .metrics import ndcg_at_10, normalize_by_query


COLS = ("experiment_id", "approach", "hypothesis", "hyperparameters", "feature_groups",
        "dev_ndcg_at_10", "seconds", "status", "conclusion")


def _rows(keys, split):
    selected = np.flatnonzero(keys["split"] == split)
    tie = keys["object_id"] if split == 3 else keys["did"]
    return selected[np.lexsort((tie[selected], keys["qid"][selected]))]


class Journal:
    def __init__(self, path):
        self.path = path
        self.entries = []

    def log(self, identifier, approach, hypothesis, parameters, groups, score, elapsed, status, conclusion):
        row = dict(zip(COLS, (identifier, approach, hypothesis, json.dumps(parameters, sort_keys=True),
                              groups, "" if score is None else f"{score:.10f}",
                              f"{elapsed:.6f}", status, conclusion)))
        self.entries.append(row)
        temporary = self.path.with_suffix(".tmp")
        with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLS)
            writer.writeheader()
            writer.writerows(self.entries)
        temporary.replace(self.path)
        print(f"{identifier} {status} dev={row['dev_ndcg_at_10']} ({elapsed:.3f} s)", flush=True)


def _predict(experiment, parameters, features, query_ids):
    if experiment == "E01":
        return features.bm25(1, **parameters)
    if experiment in {"E02", "E03"}:
        return features.bm25f(**parameters)
    base = normalize_by_query(features.bm25f(**parameters["bm25f"]), query_ids)
    text, title = features.coverage()
    return base + parameters["text_weight"] * text + parameters["title_weight"] * title


def _available_output(path):
    if any((path / name).exists() for name in ("experiment_results.csv", "selection.json", "submission_bm25_best.csv")):
        path /= datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_features(cache, output, scope):
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    export_features(cache / "index.npz", cache / "raw_stats.npz", output / f"features_{scope}",
                    selection["feature_bm25f"], scope)


def run(data, cache, output, requested_submission=None):
    started = perf_counter()
    stats, index = cache / "raw_stats.npz", cache / "index.npz"
    if not stats.exists() or not index.exists():
        raise FileNotFoundError("Run prepare first to build the lexical statistics cache")
    if requested_submission is not None and requested_submission.exists():
        raise FileExistsError(f"Submission already exists: {requested_submission}")
    output = _available_output(output)
    print(f"Experiment output: {output}", flush=True)
    shutil.copyfile(cache / "query_split.csv", output / "query_split.csv")
    journal = Journal(output / "experiment_results.csv")
    with np.load(index) as source:
        keys = {name: source[name] for name in ("qid", "did", "split", "object_id", "label")}
    dev = _rows(keys, 1)
    dev_qid, dev_did, dev_labels = (keys[name][dev] for name in ("qid", "did", "label"))
    prepared = perf_counter()
    features = PairFeatures.from_cache(stats, index, dev)
    print(f"Dev cache loaded in {perf_counter() - prepared:.2f} s", flush=True)

    def evaluate(identifier, family, approach, hypothesis, parameters, groups, reference=None):
        step = perf_counter()
        try:
            predictions = _predict(family, parameters, features, dev_qid)
            score = ndcg_at_10(dev_qid, dev_labels, predictions, dev_did)
        except Exception as error:
            journal.log(identifier, approach, hypothesis, parameters, groups, None,
                        perf_counter() - step, "failed", f"{type(error).__name__}: {error}")
            raise
        conclusion = ("Базовая линия на Dev." if reference is None else
                      f"Разница с опорной конфигурацией на Dev: {score - reference:+.6f}.")
        journal.log(identifier, approach, hypothesis, parameters, groups, score,
                    perf_counter() - step, "completed", conclusion)
        return score

    score_e01 = evaluate("E01", "E01", "BM25 Body", "Совпадения в основном тексте дают базовое ранжирование.",
                         DEFAULT_BM25, "body_tf;body_idf;body_length")
    score_e02 = evaluate("E02", "E02", "BM25F Title+Body", "Заголовок добавляет сигнал к основному тексту.",
                         DEFAULT_BM25F, "title;body;union_idf", score_e01)
    step = perf_counter()
    grid = [dict(k1=k1, b_title=0.3, b_body=b_body, weight_title=weight) for k1, b_body, weight
            in itertools.product((0.8, 1.5), (0.5, 0.75), (2.0, 5.0))]
    e03 = [(score_e02, DEFAULT_BM25F)]
    for number, parameters in enumerate(grid, 1):
        score = evaluate(f"E03.{number:02d}", "E03", "BM25F grid", "Нормализация длины и вес заголовка влияют на Dev.",
                         parameters, "title;body;union_idf", score_e02)
        e03.append((score, parameters))
    score_e03, params_e03 = max(e03, key=lambda candidate: candidate[0])
    journal.log("E03", "BM25F tuned", "Небольшой поиск на Dev улучшает или сохраняет BM25F.",
                params_e03, "title;body;union_idf", score_e03, perf_counter() - step, "completed",
                f"Максимум сетки и E02, дельта к E02 {score_e03 - score_e02:+.6f}.")

    step = perf_counter()
    e04 = []
    for number, (text_weight, title_weight) in enumerate(((0.25, 0.0), (0.5, 0.0), (0.25, 0.25),
                                                         (0.5, 0.25), (0.75, 0.35)), 1):
        parameters = {"bm25f": params_e03, "text_weight": text_weight, "title_weight": title_weight}
        score = evaluate(f"E04.{number:02d}", "E04", "BM25F + coverage",
                         "IDF-взвешенное покрытие влияет на результаты сверх BM25F.",
                         parameters, "bm25f_zscore;text_coverage;title_coverage", score_e03)
        e04.append((score, parameters))
    score_e04, params_e04 = max(e04, key=lambda candidate: candidate[0])
    journal.log("E04", "BM25F + coverage tuned", "Покрытие запроса в полях улучшает BM25F.",
                params_e04, "bm25f_zscore;text_coverage;title_coverage", score_e04,
                perf_counter() - step, "completed", f"Лучшая добавка, дельта к E03 {score_e04 - score_e03:+.6f}.")

    identifier, dev_score, params = max((("E01", score_e01, DEFAULT_BM25), ("E02", score_e02, DEFAULT_BM25F),
                                        ("E03", score_e03, params_e03), ("E04", score_e04, params_e04)),
                                       key=lambda candidate: candidate[1])
    chosen = {"experiment_id": identifier, "dev_ndcg_at_10": dev_score, "hyperparameters": params,
              "feature_bm25f": params_e03, "statistics_scope": "fit"}
    atomic_json(output / "selection.json", chosen)
    print(f"Selected {identifier} at dev {dev_score:.8f}", flush=True)
    del features

    test = _rows(keys, 3)
    scores = _predict(identifier, params, PairFeatures.from_cache(stats, index, test), keys["qid"][test])
    submission_path = requested_submission or output / "submission_bm25_best.csv"
    submission.write(submission_path, data, keys["object_id"][test], scores)
    print(f"Submission verified: {submission_path}", flush=True)

    holdout = _rows(keys, 2)
    step = perf_counter()
    scores = _predict(identifier, params, PairFeatures.from_cache(stats, index, holdout), keys["qid"][holdout])
    holdout_score = ndcg_at_10(keys["qid"][holdout], keys["label"][holdout], scores, keys["did"][holdout])
    atomic_json(output / "holdout.json", {"experiment_id": identifier, "ndcg_at_10": holdout_score,
                "queries": int(len(np.unique(keys["qid"][holdout]))), "seconds": perf_counter() - step})
    print(f"Independent holdout: {holdout_score:.8f}", flush=True)
    export_features(index, stats, output / "features_fit", params_e03)
    atomic_json(output / "run.json", {"selection": chosen, "holdout_ndcg_at_10": holdout_score,
                "submission": str(submission_path), "seconds": perf_counter() - started,
                "cache": str(Path(cache).resolve())})
