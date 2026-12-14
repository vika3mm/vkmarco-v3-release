import csv
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .data_io import atomic_json
from .metrics import ndcg_at_10


SUMMARY_FIELDS = ("n_features", "best_iteration", "device", "fit_seconds",
                  "evaluation_scope", "pilot_dev_ndcg_at_10", "kaggle_public_ndcg_at_10")


def journal(path, record):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        columns = list(reader.fieldnames)
        rows = list(reader)
    for position, row in enumerate(rows):
        if row["experiment_id"] == record["experiment_id"]:
            rows[position] = record
            break
    else:
        rows.append(record)
    columns += [name for name in SUMMARY_FIELDS if name not in columns]
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_predictions(path, data, scores):
    if len(scores) != len(data.qid) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid predictions for {path}")
    table = pa.table({
        "QueryId": data.qid, "DocumentId": [f"D{doc:09d}" for doc in data.did],
        "ObjectId": pa.array(data.object_id, mask=data.object_id == 0),
        "Label": pa.array(data.label, mask=data.label < 0),
        "Score": np.asarray(scores, dtype=np.float64),
    })
    temp = path.with_suffix(".tmp")
    pq.write_table(table, temp, compression="zstd")
    temp.replace(path)


def prediction_scores(path, data):
    table = pq.read_table(path, columns=["QueryId", "DocumentId", "Score"])
    if (not np.array_equal(table["QueryId"].to_numpy(), data.qid)
            or any(int(doc[1:]) != did for doc, did in zip(table["DocumentId"].to_pylist(), data.did))
            or len(table) != len(data.qid)):
        raise ValueError(f"Prediction alignment mismatch in {path}")
    return table["Score"].to_numpy()


def evaluate(data, scores):
    return ndcg_at_10(data.qid, data.label, scores, data.did)


def report_path(output, identifier):
    return output / "ltr" / identifier / "report.json"


def get_report(output, identifier):
    return json.loads(report_path(output, identifier).read_text(encoding="utf-8"))


def log_record(output, report, *, announce=True):
    record = {
        "experiment_id": report["id"], "approach": report["approach"], "hypothesis": report["hypothesis"],
        "hyperparameters": json.dumps(report.get("params", {}), sort_keys=True),
        "feature_groups": report.get("feature_groups", ""), "n_features": len(report.get("names", [])) or "",
        "dev_ndcg_at_10": f'{report["dev_ndcg_at_10"]:.10f}' if "dev_ndcg_at_10" in report else "",
        "seconds": f'{report.get("seconds", 0):.6f}', "status": report["status"],
        "conclusion": report.get("conclusion", ""), "device": report.get("device", ""),
        "fit_seconds": f'{report["fit_seconds"]:.6f}' if "fit_seconds" in report else "",
        "best_iteration": report.get("best_iteration", ""),
        "evaluation_scope": report.get("evaluation_scope", "full_dev" if "dev_ndcg_at_10" in report else ""),
        "pilot_dev_ndcg_at_10": f'{report["pilot_dev_ndcg_at_10"]:.10f}' if "pilot_dev_ndcg_at_10" in report else "",
        "kaggle_public_ndcg_at_10": f'{report["kaggle_public_ndcg_at_10"]:.10f}' if "kaggle_public_ndcg_at_10" in report else "",
    }
    journal(output / "experiment_results.csv", record)
    path = report_path(output, report["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, report)
    if announce:
        print(f'{report["id"]} {report["status"]} dev={record["dev_ndcg_at_10"]} '
              f'trees={record["best_iteration"]} time={record["seconds"]}s', flush=True)


def compare(output, report, reference):
    delta = report["dev_ndcg_at_10"] - reference["dev_ndcg_at_10"]
    comparison = {"reference": reference["id"], "delta_dev_ndcg_at_10": delta}
    if report.get("comparison") == comparison:
        return
    report["comparison"] = comparison
    note = f'Разница с {reference["id"]} на Dev {delta:+.6f}.'
    if report.get("fixed_iterations"):
        note += " На обоих наборах признаков использовано одинаковое число деревьев."
    report["conclusion"] = note
    log_record(output, report, announce=False)
