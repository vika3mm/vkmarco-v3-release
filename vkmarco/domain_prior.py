"""Fit-only domain evidence and exact leave-one-query-out training encodings."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .data_io import SPLITS, atomic_json


SITE_SUFFIX = {"co.uk", "org.uk", "com.ua", "com.tr", "com.au", "co.jp", "com.br", "co.nz", "com.ru", "net.ru"}
NAMES = tuple(f"domain_{kind}_{name}" for kind in ("host", "site")
              for name in ("log_support", "mean_label", "mean_gain", "high_rate", "best_rate", "group_share"))


def _domains(value):
    try:
        value = value.decode("utf-8", "replace")
        host = (urlsplit(value if "://" in value or value.startswith("//") else "//" + value).hostname or "").lower().rstrip(".")
    except ValueError:
        return "", ""
    host = host.removeprefix("www.")
    if not host or "." not in host or ":" in host:
        return host, host
    labels = host.split(".")
    last_two = ".".join(labels[-2:])
    return host, ".".join(labels[-3:]) if last_two in SITE_SUFFIX and len(labels) >= 3 else last_two


def scan(base, output, sources=None):
    path = output / "document_domains.npz"
    if path.exists():
        return path
    with np.load(base / "index.npz") as source:
        needed = source["flags"] > 0
    ids = np.zeros((2, len(needed)), dtype=np.int32)
    observed = np.zeros(len(needed), dtype=bool)
    vocabulary = [{"": 0}, {"": 0}]
    for path_tsv in sources if sources is not None else sorted((base / "documents").glob("*.tsv")):
        with path_tsv.open("rb", buffering=2**20) as file:
            for line in file:
                did = int(line[1:10])
                stop = line.index(b"\t", 11)
                for col, domain in enumerate(_domains(line[11:stop])):
                    lookup = vocabulary[col]
                    ids[col, did] = lookup.setdefault(domain, len(lookup))
                observed[did] = True
    if not np.array_equal(needed, observed):
        raise ValueError("Domain traversal missed some documents")
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as file:
        np.savez(file, ids=ids)
    temp.replace(path)
    print(f"Domains extracted for {np.count_nonzero(observed):,} documents, "
          f"{len(vocabulary[0]):,} hosts / {len(vocabulary[1]):,} site keys", flush=True)
    return path


def encode(qid, domain, label, reference, smoothing=25):
    """For reference queries subtract their entire group from both domain and global priors."""
    _, qids = np.unique(qid, return_inverse=True)
    group_size = np.bincount(qids)[qids]
    reference = np.asarray(reference, dtype=bool)
    dom_count = int(domain.max()) + 1
    composite = qids.astype(np.int64) * dom_count + domain
    _, pair_groups = np.unique(composite, return_inverse=True)
    in_group = np.bincount(pair_groups)[pair_groups]
    source = reference & (domain > 0)
    ref_group = np.bincount(qids[reference], minlength=len(group_size))[:int(qids.max()) + 1]
    # Each QueryId belongs exclusively to reference or to evaluation.
    is_ref_query = ref_group[qids] > 0
    if not np.array_equal(is_ref_query, reference):
        raise ValueError("Domain reference cuts through a query group")
    reference_count = int(np.count_nonzero(reference))
    global_loo = reference_count - ref_group[qids]
    if (global_loo <= 0).any():
        raise ValueError("At least two labeled reference groups are required")
    support = (np.bincount(domain[source], minlength=dom_count)[domain] -
               np.bincount(pair_groups[source], minlength=int(pair_groups.max()) + 1)[pair_groups])
    stat = [np.log1p(support)]
    grade = np.maximum(0, label).astype(np.float64)
    for value in (grade, np.exp2(grade) - 1, grade >= 2, grade >= 3):
        value = value.astype(np.float64)
        total_per_query = np.bincount(qids[reference], weights=value[reference], minlength=len(ref_group))
        global_rate = (value[reference].sum() - total_per_query[qids]) / global_loo
        local = np.bincount(domain[source], weights=value[source], minlength=dom_count)[domain]
        local -= np.bincount(pair_groups[source], weights=value[source],
                             minlength=int(pair_groups.max()) + 1)[pair_groups]
        stat.append((local + smoothing * global_rate) / (support + smoothing))
    stat.append(np.where(domain > 0, in_group / group_size, 0))
    return np.column_stack(stat).astype(np.float32)


def build_tables(base, results, root, sources=None):
    started = perf_counter()
    root.mkdir(parents=True, exist_ok=True)
    with np.load(base / "index.npz") as index:
        qid, did, split, label = (index[name] for name in ("qid", "did", "split", "label"))
    targets = {scope: results / f"features_domain_{scope}" for scope in ("fit", "full_train")}
    if all((path / "schema.json").exists() and all((path / f"{part}.parquet").exists() for part in SPLITS)
           for path in targets.values()):
        return
    with np.load(scan(base, root, sources)) as cache:
        domains = cache["ids"][:, did]
    for scope, target in targets.items():
        target.mkdir(exist_ok=True)
        reference = split == 0 if scope == "fit" else split < 3
        values = np.column_stack([encode(qid, ids, label, reference) for ids in domains])
        for code, part in enumerate(SPLITS):
            selection = np.flatnonzero(split == code)
            rows = selection[np.lexsort((did[selection], qid[selection]))]
            columns = {"QueryId": pa.array(qid[rows]), "DocumentId": pa.array([f"D{doc:09d}" for doc in did[rows]])}
            columns.update({name: pa.array(values[rows, pos], type=pa.float32()) for pos, name in enumerate(NAMES)})
            path = target / f"{part}.parquet"
            temp = path.with_suffix(".tmp")
            pq.write_table(pa.table(columns), temp, compression="zstd")
            temp.replace(path)
        atomic_json(target / "schema.json", {"features": NAMES, "statistics_scope": scope,
                                             "smoothing": 25, "labeled_query_count": len(set(qid[reference]))})
    atomic_json(root / "domain_prepare.json", {"seconds": perf_counter() - started, "features": NAMES})
    print(f"Both domain scopes ready in {perf_counter() - started:.1f} seconds", flush=True)


def build(results):
    original = json.loads((results / "run.json").read_text(encoding="utf-8"))
    build_tables(Path(original["cache"]), results, results / "extended")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results"))
    build(parser.parse_args().output)
