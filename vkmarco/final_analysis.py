import csv
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .data_io import FILES, atomic_json
from .ltr_artifacts import get_report, prediction_scores, report_path
from .ltr_data import load_part
from .ltr_train import read_model
from .metrics import ndcg_by_query


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _doc_headers(cache, documents):
    found = {}
    for metadata in sorted((cache / "documents").glob("*.json")):
        info = _read(metadata)
        if not info["count"]:
            continue
        wanted = {doc for doc in documents - found.keys() if info["first"] <= doc <= info["last"]}
        if not wanted:
            continue
        with metadata.with_suffix(".tsv").open("rb", buffering=2**20) as file:
            for line in iter(file.readline, b""):
                doc = int(line[1:10])
                if doc not in wanted:
                    continue
                _, url, title, _ = line.decode("utf-8").split("\t", 3)
                try:
                    host = urlsplit(url if "://" in url else "//" + url).hostname or ""
                except ValueError:
                    host = ""
                found[doc] = {"title": title[:180], "host": host[:100]}
                wanted.remove(doc)
                if not wanted:
                    break
    if found.keys() != documents:
        raise ValueError(f"{len(documents - found.keys())} example documents are absent from the source cache")
    return found


def _picked_examples(dev, qid, scores, per_query, delta, query_text, count=3):
    starts = np.r_[0, np.cumsum(dev.groups())]
    best = [int(i) for i in np.argsort(-delta, kind="stable") if delta[i] > 0][:count]
    worst = [int(i) for i in np.argsort(delta, kind="stable") if delta[i] < 0][:count]
    examples = []
    documents = set()
    for name, ids in (("improved", best), ("worsened", worst)):
        for i in ids:
            query_id = int(qid[i])
            rows = np.arange(starts[i], starts[i + 1])
            ranked = {}
            for model, values in scores.items():
                chosen = rows[np.lexsort((dev.did[rows], -values[rows]))[:10]]
                ranked[model] = [{"rank": int(rank), "document_id": f"D{dev.did[row]:09d}",
                                  "label": int(dev.label[row]), "score": float(values[row])}
                                 for rank, row in enumerate(chosen, 1)]
                documents.update(map(int, dev.did[chosen]))
            examples.append({"group": name, "query_id": query_id, "query": query_text[query_id],
                             "candidate_count": len(rows), "delta_vs_bm25f": float(delta[i]),
                             "ndcg_at_10": {model: float(values[i]) for model, values in per_query.items()},
                             "rankings": ranked})
    return examples, documents


def _importance(path, components):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(("component", "method", "feature", "importance", "share_within_component"))
        for component in components:
            algorithm = component["algorithm"]
            model = read_model(Path(component["model"]), algorithm)
            if algorithm == "catboost":
                method = "PredictionValuesChange"
                values = model.get_feature_importance(type=method)
            else:
                method = "gain"
                values = model.feature_importance(importance_type=method)
            for i in np.argsort(-values):
                writer.writerow((component["id"], method, component["names"][i], float(values[i]),
                                 float(values[i] / max(1e-12, values.sum()))))
    temporary.replace(path)


def analyze(output, data=Path("data"), *, artifact_root=None, selection=None):
    root = artifact_root if artifact_root is not None else output / "final"
    root.mkdir(parents=True, exist_ok=True)
    final = selection if selection is not None else _read(root / "selection.json")
    name = final["winner"]
    manifest = _read(output / "features_fit/schema.json")
    dev = load_part(output / "features_fit", "dev", manifest["features"])
    base = dev.x[:, dev.names.index("bm25f")]
    reference = prediction_scores(report_path(output, "E23").with_name("dev_predictions.parquet"), dev)
    chosen = prediction_scores(report_path(output, name).with_name("dev_predictions.parquet"), dev)
    predictions = {"BM25F": base, "E23": reference, "final": chosen}
    ndcg = {key: ndcg_by_query(dev.qid, dev.label, values, dev.did) for key, values in predictions.items()}
    if not np.isclose(ndcg["BM25F"].mean(), get_report_score(output), rtol=0, atol=1e-9):
        raise ValueError("The BM25F file does not match the recorded Dev baseline")
    if not np.isclose(ndcg["final"].mean(), final["dev_ndcg_at_10"], rtol=0, atol=1e-12):
        raise ValueError("Final Dev predictions do not match the frozen score")
    dev_export = root / "dev_evaluation.parquet"
    dev_table = pa.table({"QueryId": dev.qid, "DocumentId": dev.did, "Label": dev.label, **predictions})
    temporary = dev_export.with_suffix(".tmp")
    pq.write_table(dev_table, temporary, compression="zstd")
    temporary.replace(dev_export)
    starts = np.r_[0, np.cumsum(dev.groups())]
    qid = dev.qid[starts[:-1]]
    lengths = dev.x[starts[:-1], dev.names.index("query_length")].astype(int)
    n_candidates = np.diff(starts)
    coverage = dev.x[:, dev.names.index("text_coverage")]
    max_coverage = np.maximum.reduceat(coverage, starts[:-1])
    n_grade3 = np.add.reduceat(dev.label == 3, starts[:-1])
    partitions = (
        ("query_length", (("1–3 токена", lengths <= 3), ("4–6 токенов", (lengths >= 4) & (lengths <= 6)),
                          ("7+ токенов", lengths >= 7))),
        ("lexical_coverage", (("Лучшее покрытие < 0,7", max_coverage < .7),
                              ("Лучшее покрытие от 0,7 до 1", (max_coverage >= .7) & (max_coverage < 1 - 1e-7)),
                              ("Есть полное покрытие", max_coverage >= 1 - 1e-7))),
        ("candidate_count", (("До 25 кандидатов", n_candidates <= 25),
                             ("26–40 кандидатов", (n_candidates >= 26) & (n_candidates <= 40)),
                             ("41+ кандидат", n_candidates >= 41))),
        ("grade3_count", (("Нет оценки 3", n_grade3 == 0), ("Одна оценка 3", n_grade3 == 1),
                          ("Две и более оценки 3", n_grade3 >= 2))),
    )
    slices = []
    for segment, groups in partitions:
        for label, mask in groups:
            if mask.any():
                slices.append({"segment": segment, "bucket": label, "queries": int(mask.sum()),
                               **{key: float(values[mask].mean()) for key, values in ndcg.items()},
                               "delta_vs_bm25f": float((ndcg["final"][mask] - ndcg["BM25F"][mask]).mean())})
    temp = root / "slices.tmp"
    with temp.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(slices[0]))
        writer.writeheader()
        writer.writerows(slices)
    temp.replace(root / "slices.csv")

    with (data / FILES[2]).open(encoding="utf-8") as source:
        texts = {int(q): text for q, text in (line.rstrip("\r\n").split("\t", 1) for line in source)}
    delta = ndcg["final"] - ndcg["BM25F"]
    examples, docs = _picked_examples(dev, qid, predictions, ndcg, delta, texts)
    source = Path(_read(output / "run.json")["cache"])
    headers = _doc_headers(source, docs)
    for example in examples:
        for ranking in example["rankings"].values():
            for item in ranking:
                item.update(headers[int(item["document_id"][1:])])
    atomic_json(root / "examples.json", examples)
    atomic_json(root / "error_summary.json", {"final": name, "queries": len(qid),
                "improved_vs_bm25f": int(np.count_nonzero(delta > 1e-12)),
                "worsened_vs_bm25f": int(np.count_nonzero(delta < -1e-12)),
                "tied_vs_bm25f": int(np.count_nonzero(np.abs(delta) <= 1e-12)),
                "mean_ndcg": {key: float(values.mean()) for key, values in ndcg.items()}})
    _importance(root / "final_feature_importance.csv", final["components"])
    print(f"Analyzed {len(qid):,} Dev queries, saved {len(examples)} concrete ranking examples", flush=True)


def get_report_score(output):
    with (output / "experiment_results.csv").open(newline="", encoding="utf-8-sig") as file:
        return float(next(row["dev_ndcg_at_10"] for row in csv.DictReader(file) if row["experiment_id"] == "E03"))
