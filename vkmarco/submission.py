import csv
import math

import numpy as np


EXPECTED_ROWS = 63_546
COLUMNS = ["ObjectId", "Score"]


def _sample_ids(data):
    with (data / "sample_submission.csv").open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != COLUMNS:
            raise ValueError("Unexpected columns in sample submission")
        object_ids = [int(row["ObjectId"]) for row in reader]
    if len(object_ids) != EXPECTED_ROWS or len(set(object_ids)) != EXPECTED_ROWS:
        raise ValueError("Unexpected sample submission size or duplicate ObjectId")
    return object_ids


def validate(path, data):
    expected = _sample_ids(data)
    actual = []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != COLUMNS:
            raise ValueError("Expected columns ObjectId,Score")
        for line, row in enumerate(reader, 2):
            if len(row) != 2 or not math.isfinite(float(row[1])):
                raise ValueError(f"Invalid record at line {line}")
            actual.append(int(row[0]))
    if len(actual) != EXPECTED_ROWS or len(set(actual)) != EXPECTED_ROWS:
        raise ValueError("Unexpected row count or duplicate ObjectId")
    if actual != expected:
        raise ValueError("ObjectId values or order disagree with the sample submission")
    return len(actual)


def write(path, data, object_ids, scores):
    if path.exists():
        raise FileExistsError(f"Submission already exists: {path}")
    expected = _sample_ids(data)
    object_ids, scores = np.asarray(object_ids), np.asarray(scores, dtype=np.float64)
    if len(object_ids) != EXPECTED_ROWS or len(scores) != EXPECTED_ROWS or not np.isfinite(scores).all():
        raise ValueError("Invalid predictions for submission")
    mapped = dict(zip(map(int, object_ids), map(float, scores)))
    if mapped.keys() != set(expected):
        raise ValueError("ObjectId in predictions disagrees with sample submission")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(COLUMNS)
        writer.writerows((object_id, mapped[object_id]) for object_id in expected)
    validate(temporary, data)
    temporary.rename(path)  # On Windows rename fails if the destination appeared in the meantime.
    return path
