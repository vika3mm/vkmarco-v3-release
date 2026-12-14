import csv
import json
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import rankdata


KEYS = ("QueryId", "DocumentId", "ObjectId", "Label")
PARTS = ("fit", "dev", "holdout", "test")
RELATIVE_COLUMNS = (
    "bm25_title", "bm25_body", "bm25f", "title_length", "body_length", "title_matches",
    "body_matches", "title_tf_idf_sum", "body_tf_idf_sum", "title_idf_coverage",
    "body_idf_coverage", "text_idf_coverage", "url_idf_coverage", "url_tf_idf_sum",
)
RELATIVE_SUFFIXES = ("_q_z", "_q_pct", "_q_diff_max")


@dataclass
class RankingData:
    x: np.ndarray
    names: tuple
    qid: np.ndarray
    did: np.ndarray
    object_id: np.ndarray
    label: np.ndarray

    def groups(self):
        boundaries = np.flatnonzero(self.qid[1:] != self.qid[:-1]) + 1
        return np.diff(np.r_[0, boundaries, len(self.qid)]).astype(np.int32)

    def take(self, rows):
        return RankingData(self.x[rows], self.names, self.qid[rows], self.did[rows],
                           self.object_id[rows], self.label[rows])

    def columns(self, names):
        names = tuple(names)
        if names == self.names:
            return self
        selected = [self.names.index(name) for name in names]
        return RankingData(np.ascontiguousarray(self.x[:, selected]), names, self.qid, self.did,
                           self.object_id, self.label)


def verify_tables(root, split_path):
    settings = json.loads((root / "schema.json").read_text(encoding="utf-8"))
    names = tuple(settings["features"])
    if len(names) != 36 or len(set(names)) != 36 or set(names) & set(KEYS):
        raise ValueError(f"Unexpected feature manifest in {root}")
    with split_path.open(newline="", encoding="utf-8") as source:
        split = {int(row["QueryId"]): row["Split"] for row in csv.DictReader(source)}
    original_schema = None
    for part in PARTS:
        with pq.ParquetFile(root / f"{part}.parquet") as data:
            schema = data.schema_arrow
            if tuple(schema.names) != KEYS + names or (original_schema is not None and schema != original_schema):
                raise ValueError(f"Schema mismatch in {part}")
            original_schema = schema
            table = data.read(columns=list(KEYS))
        qid = table["QueryId"].to_numpy()
        if len(qid) == 0 or np.any(qid[1:] < qid[:-1]):
            raise ValueError(f"Query groups are not contiguous in {part}")
        if set(np.unique(qid)) != {q for q, membership in split.items() if membership == part}:
            raise ValueError(f"Split membership mismatch in {part}")
        if part == "test":
            if table["Label"].null_count != len(qid) or len(np.unique(table["ObjectId"].to_numpy())) != len(qid):
                raise ValueError("Invalid test labels or object IDs")
        elif table["ObjectId"].null_count != len(qid) or set(table["Label"].to_pylist()) != {0, 1, 2, 3}:
            raise ValueError(f"Invalid train labels or object IDs in {part}")
        print(f"Verified {part}: {len(qid):,} rows, {len(np.unique(qid)):,} queries, {len(names)} columns", flush=True)
    return names


def load_part(root, part, names, relative=False):
    table = pq.read_table(root / f"{part}.parquet", columns=[*KEYS, *names])
    x = np.empty((len(table), len(names)), dtype=np.float32)
    for position, name in enumerate(names):
        x[:, position] = table[name].to_numpy()
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite features in {part}")
    qid = table["QueryId"].to_numpy().astype(np.int32, copy=False)
    did = np.fromiter((int(key[1:]) for key in table["DocumentId"].to_pylist()), np.int32, count=len(table))
    object_id = table["ObjectId"].fill_null(0).to_numpy().astype(np.int32, copy=False)
    label = table["Label"].fill_null(-1).to_numpy().astype(np.int8, copy=False)
    dataset = RankingData(x, tuple(names), qid, did, object_id, label)
    return add_relative(dataset) if relative else dataset


def add_relative(data):
    columns = [data.names.index(name) for name in RELATIVE_COLUMNS]
    sizes = data.groups()
    offsets = np.r_[0, np.cumsum(sizes)]
    width = len(data.names)
    relative_names = tuple(name + suffix for suffix in RELATIVE_SUFFIXES for name in RELATIVE_COLUMNS)
    output = np.empty((len(data.qid), width + len(relative_names)), dtype=np.float32)
    output[:, :width] = data.x
    selected = data.x[:, columns]
    count = len(columns)
    for start, end in zip(offsets[:-1], offsets[1:]):
        group = selected[start:end]
        centered = group - group.mean(axis=0, dtype=np.float64)
        deviation = group.std(axis=0, dtype=np.float64)
        output[start:end, width:width + count] = np.divide(
            centered, deviation, out=np.zeros_like(centered), where=deviation > 1e-12)
        output[start:end, width + count:width + 2 * count] = rankdata(group, axis=0, method="average") / (end - start)
        output[start:end, width + 2 * count:] = group - group.max(axis=0)
    return RankingData(output, data.names + relative_names, data.qid, data.did, data.object_id, data.label)


def sample_queries(data, count, seed):
    queries = np.unique(data.qid)
    chosen = np.random.default_rng(seed).choice(queries, size=min(count, len(queries)), replace=False)
    return data.take(np.isin(data.qid, chosen))


def combine(parts):
    names = parts[0].names
    if any(part.names != names for part in parts):
        raise ValueError("Training matrices have different schemas")
    keys = np.concatenate([part.qid for part in parts])
    order = np.argsort(keys, kind="stable")
    fields = [np.concatenate([getattr(part, field) for part in parts])[order]
              for field in ("x", "qid", "did", "object_id", "label")]
    return RankingData(fields[0], names, *fields[1:])
