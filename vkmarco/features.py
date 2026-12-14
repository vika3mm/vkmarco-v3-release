import json
import multiprocessing
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import psutil

from .data_io import SPLITS, atomic_json, words


FIELD_NAMES = ("title", "body", "url")
DEFAULT_BM25 = {"k1": 1.5, "b": 0.75}
DEFAULT_BM25F = {"k1": 1.5, "b_title": 0.3, "b_body": 0.7, "weight_title": 5.0}
MIB = 1024**2
_INDEX = None


def _init_worker(index, query_path):
    global _INDEX
    with np.load(index) as arrays:
        rows = {name: arrays[name] for name in ("qid", "flags", "doc_rows", "doc_offsets")}
    queries = {int(q): tokens for q, tokens in json.loads(query_path.read_text(encoding="utf-8")).items()}
    vocabulary = {word: i for i, word in enumerate(sorted(set().union(*queries.values())))}
    unique = {q: tuple(dict.fromkeys(tokens)) for q, tokens in queries.items()}
    phrases = {q: " " + " ".join(tokens) + " " for q, tokens in queries.items()}
    _INDEX = rows, vocabulary, unique, phrases


def _stats_shard(source, output=None, limit=None):
    rows, vocabulary, unique, phrases = _INDEX
    qids, flags, doc_rows, doc_offsets = (rows[name] for name in ("qid", "flags", "doc_rows", "doc_offsets"))
    vocab_set = vocabulary.keys()
    hist = [[Counter() for _ in range(3)] for _ in range(2)]
    lengths_sum = np.zeros((2, 2), dtype=np.int64)
    doc_counts = np.zeros(2, dtype=np.int64)
    pair_rows, doc_lengths, title_phrase = [], [], []
    tf = [[], [], []]
    processed = 0
    started = perf_counter()
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    with source.open("rb", buffering=2 * MIB) as documents:
        for line in documents:
            doc_id, url, title, body = line.decode("utf-8").split("\t", 3)
            doc = int(doc_id[1:])
            title_tokens, body_tokens, url_tokens = words(title), words(body), words(url)
            counters = (Counter(title_tokens), Counter(body_tokens), Counter(url_tokens))
            lengths = (len(title_tokens), len(body_tokens), len(url_tokens))
            flag = int(flags[doc])
            if flag & 2:
                title_hits = vocab_set & counters[0].keys()
                body_hits = vocab_set & counters[1].keys()
                hits = (title_hits, body_hits, title_hits | body_hits)
                stat_groups = (0, 1) if flag & 4 else (1,)
                for group in stat_groups:
                    doc_counts[group] += 1
                    lengths_sum[group, 0] += lengths[0]
                    lengths_sum[group, 1] += lengths[1]
                    for counter, tokens in zip(hist[group], hits):
                        counter.update(tokens)
            title_text = " " + " ".join(title_tokens) + " "
            start, end = doc_offsets[doc:doc + 2]
            for row in doc_rows[start:end]:
                query = int(qids[row])
                query_tokens = unique[query]
                pair_rows.append(row)
                doc_lengths.append(lengths)
                title_phrase.append(phrases[query] in title_text)
                for counts, counter in zip(tf, counters):
                    counts.extend(counter[token] for token in query_tokens)
            processed += 1
            if processed % 512 == 0:
                peak_rss = max(peak_rss, process.memory_info().rss)
            if limit is not None and processed >= limit:
                break

    df = np.zeros((2, 3, len(vocabulary)), dtype=np.int32)
    for group, fields in enumerate(hist):
        for field, counts in enumerate(fields):
            for word, count in counts.items():
                df[group, field, vocabulary[word]] = count
    if output is not None:
        temp = output.with_suffix(".tmp")
        with temp.open("wb") as stream:
            np.savez(stream, rows=np.asarray(pair_rows, dtype=np.int32),
                     lengths=np.asarray(doc_lengths, dtype=np.int32), title_phrase=np.asarray(title_phrase, dtype=np.bool_),
                     tf=np.asarray(tf, dtype=np.int32), df=df, doc_counts=doc_counts, lengths_sum=lengths_sum)
        temp.replace(output)
    return {"documents": processed, "seconds": perf_counter() - started,
            "peak_rss": max(peak_rss, process.memory_info().rss)}


def _memory_worker_limit(available, physical_cores):
    return max(1, min(4, physical_cores, int(max(0, available - 768 * MIB) // (450 * MIB))))


def pilot(shards, cache, index):
    path = cache / "pilot.json"
    memory = psutil.virtual_memory()
    ceiling = _memory_worker_limit(memory.available, psutil.cpu_count(logical=False) or 1)
    if path.exists():
        report = json.loads(path.read_text(encoding="utf-8"))
        workers = min(ceiling, report["selected_workers"])
        print(f"Cached pilot, workers {workers} with {memory.available / MIB:.0f} MiB available", flush=True)
        return workers
    sample = [shards[i] for i in np.linspace(0, len(shards) - 1, min(4, len(shards)), dtype=int)]
    args = (index, cache / "queries.json")
    trials = []
    for workers in (n for n in (1, 2, 4) if n <= ceiling and n <= len(sample)):
        started = perf_counter()
        if workers == 1:
            _init_worker(*args)
            trials_results = [_stats_shard(shard, limit=1600) for shard in sample]
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=args) as pool:
                tasks = [pool.submit(_stats_shard, shard, None, 1600) for shard in sample]
                trials_results = [task.result() for task in tasks]
        seconds = perf_counter() - started
        documents = sum(item["documents"] for item in trials_results)
        trial = {"workers": workers, "documents": documents, "seconds": seconds,
                 "docs_per_second": documents / seconds,
                 "peak_worker_rss_mib": max(item["peak_rss"] for item in trials_results) / MIB}
        trials.append(trial)
        print(f"Pilot {workers} process(es), {documents} docs, {seconds:.2f} s, "
              f"{trial['docs_per_second']:.0f} docs/s, peak worker {trial['peak_worker_rss_mib']:.0f} MiB", flush=True)
    best_rate = max(row["docs_per_second"] for row in trials)
    selected = next(row["workers"] for row in trials if row["docs_per_second"] >= 0.95 * best_rate)
    atomic_json(path, {"available_mib": round(memory.available / MIB), "worker_cap": ceiling,
                       "selected_workers": selected, "trials": trials})
    print(f"Selected {selected} process(es)", flush=True)
    return selected


def tokenize(shards, cache, index, workers):
    path = cache / "token_stats"
    path.mkdir(exist_ok=True)
    jobs = [(shard, path / (shard.stem + ".npz")) for shard in shards]
    pending = [(shard, output) for shard, output in jobs if not output.exists()]
    print(f"Token statistics: {len(jobs) - len(pending)}/{len(jobs)} shards cached", flush=True)
    started = perf_counter()
    documents, peak = 0, 0
    args = (index, cache / "queries.json")

    def report(position, stat):
        nonlocal documents, peak
        documents += stat["documents"]
        peak = max(peak, stat["peak_rss"])
        if position % 5 == 0 or position == len(pending):
            print(f"Tokenized {len(jobs) - len(pending) + position}/{len(jobs)} shards, "
                  f"{documents:,} new documents, {perf_counter() - started:.1f} s, "
                  f"worker peak RSS {peak / MIB:.0f} MiB, "
                  f"available RAM {psutil.virtual_memory().available / MIB:.0f} MiB", flush=True)

    if pending and workers == 1:
        _init_worker(*args)
        for position, pair in enumerate(pending, 1):
            report(position, _stats_shard(*pair))
    elif pending:
        remaining = iter(pending)
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init_worker, initargs=args) as pool:
            tasks = {pool.submit(_stats_shard, *next(remaining)) for _ in range(min(workers, len(pending)))}
            position = 0
            while tasks:
                done, tasks = wait(tasks, return_when=FIRST_COMPLETED)
                for task in done:
                    position += 1
                    report(position, task.result())
                if psutil.virtual_memory().available < 512 * MIB and tasks:
                    continue
                capacity = workers if psutil.virtual_memory().available >= 512 * MIB else 1
                for _ in range(max(0, capacity - len(tasks))):
                    pair = next(remaining, None)
                    if pair is None:
                        break
                    tasks.add(pool.submit(_stats_shard, *pair))
    if pending:
        atomic_json(cache / "tokenize_run.json", {"workers": workers, "new_documents": documents,
                    "seconds": perf_counter() - started, "peak_worker_rss_mib": round(peak / MIB, 1)})
    return [output for _, output in jobs]


def merge(cache, index, shard_stats):
    output = cache / "raw_stats.npz"
    if output.exists():
        return output
    with np.load(index) as arrays:
        offsets = arrays["pair_offsets"]
        qids = arrays["qid"]
        flags = arrays["flags"]
    queries = {int(q): tokens for q, tokens in json.loads((cache / "queries.json").read_text(encoding="utf-8")).items()}
    vocabulary = {word: i for i, word in enumerate(sorted(set().union(*queries.values())))}
    terms_by_query = {q: tuple(vocabulary[t] for t in dict.fromkeys(tokens)) for q, tokens in queries.items()}
    term_ids = np.fromiter((term for q in qids for term in terms_by_query[int(q)]),
                           dtype=np.int32, count=int(offsets[-1]))
    lengths = np.zeros((len(qids), 3), dtype=np.int32)
    phrase = np.zeros(len(qids), dtype=np.bool_)
    tf = np.zeros((3, offsets[-1]), dtype=np.int32)
    df = np.zeros((2, 3, len(vocabulary)), dtype=np.int32)
    doc_counts = np.zeros(2, dtype=np.int64)
    lengths_sum = np.zeros((2, 2), dtype=np.int64)
    seen = np.zeros(len(qids), dtype=np.bool_)
    for path in shard_stats:
        with np.load(path) as arrays:
            rows = arrays["rows"]
            if seen[rows].any() or len(np.unique(rows)) != len(rows):
                raise ValueError(f"Duplicate candidate pairs in raw stats {path}")
            seen[rows] = True
            lengths[rows], phrase[rows] = arrays["lengths"], arrays["title_phrase"]
            widths = offsets[rows + 1] - offsets[rows]
            local = np.r_[0, np.cumsum(widths, dtype=np.int32)]
            dest = np.repeat(offsets[rows] - local[:-1], widths) + np.arange(local[-1], dtype=np.int32)
            tf[:, dest] = arrays["tf"]
            df += arrays["df"]
            doc_counts += arrays["doc_counts"]
            lengths_sum += arrays["lengths_sum"]
    expected = [np.count_nonzero(flags & bit) for bit in (4, 2)]
    if not seen.all() or doc_counts.tolist() != expected or (df > doc_counts[:, None, None]).any():
        raise ValueError("Incomplete or inconsistent raw statistics")
    q_lengths = np.fromiter((len(queries[int(q)]) for q in qids), dtype=np.int32, count=len(qids))
    path = output.with_suffix(".tmp")
    with path.open("wb") as stream:
        np.savez(stream, lengths=lengths, q_lengths=q_lengths, term_ids=term_ids,
                 tf=tf, df=df, doc_counts=doc_counts, lengths_sum=lengths_sum, title_phrase=phrase)
    path.replace(output)
    return output


@dataclass
class PairFeatures:
    starts: np.ndarray
    counts: np.ndarray
    term_ids: np.ndarray
    tf: np.ndarray
    lengths: np.ndarray
    q_lengths: np.ndarray
    title_phrase: np.ndarray
    idf: np.ndarray
    averages: np.ndarray

    @classmethod
    def from_cache(cls, raw_path, index, rows, scope="fit"):
        group = {"fit": 0, "full_train": 1}[scope]
        with np.load(index) as keys, np.load(raw_path) as data:
            offsets = keys["pair_offsets"]
            counts = offsets[rows + 1] - offsets[rows]
            local = np.r_[0, np.cumsum(counts, dtype=np.int32)]
            term_positions = np.repeat(offsets[rows] - local[:-1], counts) + np.arange(local[-1], dtype=np.int32)
            n = data["doc_counts"][group]
            df = data["df"][group]
            idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
            average = np.maximum(1, data["lengths_sum"][group] / n).astype(np.float32)
            return cls(local[:-1], counts, data["term_ids"][term_positions],
                       data["tf"][:, term_positions].astype(np.float32), data["lengths"][rows],
                       data["q_lengths"][rows], data["title_phrase"][rows], idf, average)

    def sum_terms(self, array):
        return np.add.reduceat(array, self.starts)

    def _norm(self, field, b):
        return np.repeat(1 - b + b * self.lengths[:, field].astype(np.float32) / self.averages[field],
                         self.counts)

    def bm25(self, field, *, k1, b):
        tf = self.tf[field]
        return self.sum_terms(self.idf[field, self.term_ids] * ((k1 + 1) * tf) / (tf + k1 * self._norm(field, b)))

    def bm25f(self, *, k1, b_title, b_body, weight_title):
        combined = weight_title * self.tf[0] / self._norm(0, b_title) + self.tf[1] / self._norm(1, b_body)
        return self.sum_terms(self.idf[2, self.term_ids] * ((k1 + 1) * combined) / (k1 + combined))

    def coverage(self):
        weights = self.idf[2, self.term_ids]
        total = self.sum_terms(weights)
        any_text = (self.tf[0] > 0) | (self.tf[1] > 0)
        return (self.sum_terms(weights * any_text) / total,
                self.sum_terms(weights * (self.tf[0] > 0)) / total)

    def columns(self, bm25f_parameters):
        features = {"bm25_title": self.bm25(0, **DEFAULT_BM25), "bm25_body": self.bm25(1, **DEFAULT_BM25),
                    "bm25f": self.bm25f(**bm25f_parameters), "query_length": self.q_lengths,
                    "query_unique_terms": self.counts, "title_phrase": self.title_phrase.astype(np.uint8)}
        weights = self.idf[2, self.term_ids]
        total_idf = self.sum_terms(weights)
        features["query_idf_sum"] = total_idf
        features["query_idf_mean"] = (total_idf / self.counts).astype(np.float32)
        features["query_idf_max"] = np.maximum.reduceat(weights, self.starts)
        for field, name in enumerate(FIELD_NAMES):
            tf = self.tf[field]
            matched = tf > 0
            match_count = self.sum_terms(matched).astype(np.int32)
            matched_idf = self.sum_terms(weights * matched)
            features[f"{name}_length"] = self.lengths[:, field]
            features[f"{name}_matches"] = match_count
            features[f"{name}_coverage"] = (match_count / self.counts).astype(np.float32)
            features[f"{name}_tf_sum"] = self.sum_terms(tf)
            features[f"{name}_tf_max"] = np.maximum.reduceat(tf, self.starts)
            features[f"{name}_matched_idf_sum"] = matched_idf
            features[f"{name}_idf_coverage"] = matched_idf / total_idf
            features[f"{name}_tf_idf_sum"] = self.sum_terms(weights * tf)
        text_match = (self.tf[0] > 0) | (self.tf[1] > 0)
        features["text_matches"] = self.sum_terms(text_match).astype(np.int32)
        features["text_coverage"] = (features["text_matches"] / self.counts).astype(np.float32)
        features["text_idf_coverage"] = self.sum_terms(weights * text_match) / total_idf
        return features


def export_features(index, stats, output_dir, bm25f_parameters, scope="fit"):
    import pyarrow as pa
    import pyarrow.parquet as pq

    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(index) as source:
        keys = {name: source[name] for name in ("qid", "did", "split", "object_id", "label")}
    feature_names = None
    for code, split_name in enumerate(SPLITS):
        path = output_dir / f"{split_name}.parquet"
        selected = np.flatnonzero(keys["split"] == code)
        rows = selected[np.lexsort((keys["did"][selected], keys["qid"][selected]))]
        features = PairFeatures.from_cache(stats, index, rows, scope).columns(bm25f_parameters)
        if any(not np.isfinite(values).all() for values in features.values()):
            raise ValueError(f"Non-finite features in {split_name}")
        feature_names = list(features)
        values = {
            "QueryId": pa.array(keys["qid"][rows], type=pa.int32()),
            "DocumentId": pa.array([f"D{doc:09d}" for doc in keys["did"][rows]], type=pa.string()),
            "ObjectId": pa.array(keys["object_id"][rows], mask=keys["object_id"][rows] == 0, type=pa.int32()),
            "Label": pa.array(keys["label"][rows], mask=keys["label"][rows] < 0, type=pa.int8()),
            **features,
        }
        temporary = path.with_suffix(".tmp")
        pq.write_table(pa.table(values), temporary, compression="zstd", row_group_size=32768)
        temporary.replace(path)
        print(f"{split_name}: {len(rows):,} rows, {len(feature_names)} features, {path.stat().st_size / MIB:.1f} MiB",
              flush=True)
    atomic_json(output_dir / "schema.json", {"statistics_scope": scope, "bm25": DEFAULT_BM25,
                "bm25f": bm25f_parameters, "features": feature_names, "keys": ["QueryId", "DocumentId", "ObjectId"],
                "target": "Label"})
