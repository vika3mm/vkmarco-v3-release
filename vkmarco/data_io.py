import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np


FILES = (
    "vkmarco-docs.tsv",
    "vkmarco-doctrain-qrels.tsv",
    "vkmarco-doctrain-queries.tsv",
    "vkmarco-doceval-queries.tsv",
    "objects.csv",
    "sample_submission.csv",
)
SPLITS = ("fit", "dev", "holdout", "test")
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
CHUNK_BYTES = 192 * 1024**2


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def doc_number(value):
    if len(value) != 10 or value[0] != "D" or not value[1:].isascii() or not value[1:].isdigit():
        raise ValueError(f"Unexpected DocumentId {value!r}")
    return int(value[1:])


def words(text):
    return TOKEN.findall(text.lower())


def read_queries(path):
    queries = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            query, phrase = line.rstrip("\r\n").split("\t", 1)
            query = int(query)
            if query in queries:
                raise ValueError(f"Duplicate QueryId {query} in {path}")
            queries[query] = words(phrase)
    return queries


def versioned_cache(data, root):
    files = []
    for name in FILES:
        path = data / name
        meta = path.stat()
        entry = {"path": str(path.resolve()), "bytes": meta.st_size, "mtime_ns": meta.st_mtime_ns}
        if name != FILES[0]:
            entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        files.append(entry)
    sources = {}
    for name in ("data_io.py", "features.py"):
        sources[name] = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    fingerprint = {"files": files, "cache_source": sources}
    key = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[:16]
    cache = root / key
    cache.mkdir(parents=True, exist_ok=True)
    if not (cache / "inputs.json").exists():
        atomic_json(cache / "inputs.json", fingerprint)
    return cache


def make_index(data, cache):
    index = cache / "index.npz"
    split_path = cache / "query_split.csv"
    query_path = cache / "queries.json"
    if index.exists() and split_path.exists() and query_path.exists():
        return index

    from sklearn.model_selection import GroupShuffleSplit

    train = read_queries(data / FILES[2])
    test = read_queries(data / FILES[3])
    if train.keys() & test.keys():
        raise ValueError("Train and test share QueryId")
    train_ids = np.array(sorted(train), dtype=np.int32)
    dev_fit, holdout = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
                            .split(train_ids, groups=train_ids))
    rest = train_ids[dev_fit]
    fit, dev = next(GroupShuffleSplit(n_splits=1, test_size=3/17, random_state=43)
                    .split(rest, groups=rest))
    membership = {int(q): split for split, ids in enumerate(
        (rest[fit], rest[dev], train_ids[holdout], sorted(test))) for q in ids}

    records = []
    with (data / FILES[1]).open(encoding="utf-8") as source:
        for line in source:
            qid, flag, doc, label = line.split()
            qid, label = int(qid), int(label)
            if flag != "0" or not 0 <= label <= 3 or qid not in train:
                raise ValueError(f"Invalid train judgment for QueryId {qid}")
            records.append((qid, doc_number(doc), 0, label))
    with (data / FILES[4]).open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            qid, obj = int(row["QueryId"]), int(row["ObjectId"])
            if qid not in test or obj <= 0:
                raise ValueError(f"Invalid test object {obj}")
            records.append((qid, doc_number(row["DocumentId"]), obj, -1))
    raw = np.asarray(records, dtype=np.int32)
    qid, did, obj, label = (np.ascontiguousarray(column) for column in raw.T)
    if len(set(zip(qid, did))) != len(qid) or len(set(obj[obj > 0])) != np.count_nonzero(obj):
        raise ValueError("Duplicate query-document pair or ObjectId")
    if set(qid) != membership.keys():
        raise ValueError("Mismatch between query and candidate tables")
    split = np.fromiter((membership[int(q)] for q in qid), np.uint8, count=len(qid))
    queries = train | test
    unique_counts = {q: len(set(tokens)) for q, tokens in queries.items()}
    if not min(unique_counts.values()):
        raise ValueError("At least one query has no tokens")
    counts = np.fromiter((unique_counts[int(q)] for q in qid), np.int32, count=len(qid))
    pair_offsets = np.r_[0, np.cumsum(counts, dtype=np.int32)]
    doc_rows = np.argsort(did, kind="stable").astype(np.int32)
    doc_offsets = np.r_[0, np.cumsum(np.bincount(did), dtype=np.int32)].astype(np.int32)
    flags = np.zeros(len(doc_offsets) - 1, dtype=np.uint8)
    flags[did] = 1
    flags[did[split < 3]] |= 2
    flags[did[split == 0]] |= 4
    atomic_json(query_path, queries)
    temporary = split_path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("QueryId", "Split"))
        writer.writerows((qid, SPLITS[membership[qid]]) for qid in sorted(membership))
    temporary.replace(split_path)
    temporary = index.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, qid=qid, did=did, object_id=obj, label=label.astype(np.int8), split=split,
                 pair_offsets=pair_offsets, doc_rows=doc_rows, doc_offsets=doc_offsets, flags=flags)
    temporary.replace(index)
    return index


def extract(data, cache, index):
    """Write independent candidate shards with a restartable byte-range checkpoint."""
    directory = cache / "documents"
    directory.mkdir(exist_ok=True)
    corpus = data / FILES[0]
    with np.load(index) as arrays:
        flags = arrays["flags"]
    expected = int(np.count_nonzero(flags))
    seen = 0
    last = -1
    shards = []
    size = corpus.stat().st_size
    with corpus.open("rb", buffering=4 * 1024**2) as source:
        for number, start in enumerate(range(0, size, CHUNK_BYTES)):
            end = min(start + CHUNK_BYTES, size)
            path = directory / f"{number:03d}.tsv"
            done = path.with_suffix(".json")
            if done.exists() and path.exists():
                meta = json.loads(done.read_text(encoding="utf-8"))
                if path.stat().st_size != meta["bytes"]:
                    raise ValueError(f"Truncated document shard {path}")
            else:
                temporary = path.with_suffix(".tmp")
                if start:
                    source.seek(start - 1)
                    if source.read(1) != b"\n":
                        source.readline()
                else:
                    source.seek(0)
                position = source.tell()
                count, first, final = 0, None, None
                with temporary.open("wb", buffering=2 * 1024**2) as output:
                    while position < end:
                        line = source.readline()
                        if not line:
                            raise ValueError("Corpus ended before expected byte range")
                        position += len(line)
                        if line[:1] != b"D" or line[10:11] != b"\t":
                            raise ValueError(f"Invalid document key near byte {position}")
                        doc = int(line[1:10])
                        if doc < len(flags) and flags[doc]:
                            if final is not None and doc <= final:
                                raise ValueError(f"Repeated or unsorted candidate document {doc}")
                            if first is None:
                                first = doc
                            final = doc
                            output.write(line)
                            count += 1
                temporary.replace(path)
                meta = {"count": count, "first": first, "last": final, "bytes": path.stat().st_size}
                atomic_json(done, meta)
            if meta["count"]:
                if meta["first"] <= last:
                    raise ValueError(f"Candidate IDs overlap at shard {path}")
                last = meta["last"]
                shards.append(path)
            seen += meta["count"]
            if number % 10 == 0 or end == size:
                print(f"Corpus {end / size:.0%}, candidate documents {seen:,}", flush=True)
    if seen != expected:
        raise ValueError(f"Expected {expected} unique candidate documents, extracted {seen}")
    return shards
