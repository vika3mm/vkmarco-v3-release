import gc
import hashlib
import json
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from .data_io import SPLITS, atomic_json
from .extended_features import (FAMILIES, SCOPED_NAMES, _norm_word_forms, document_norm, position_common,
                                position_passage, postings, query_context, sim_common, similarities, stemmer,
                                url_features, url_parts, words)


_STATE = None
MIB = 2**20


def versioned_cache(base, root):
    source = Path(__file__).parent
    names = ("extended_cache.py", "extended_features.py", "passages.py")
    signature = {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in names}
    signature["base_index"] = str(base.resolve())
    signature["statistics_dimensions"] = ["fit", "full_train"]
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    path = root / f"extended_{key}"
    path.mkdir(parents=True, exist_ok=True)
    atomic_json(path / "inputs.json", signature)
    return path


def _queries(base, stem):
    words_by_query = json.loads((base / "queries.json").read_text(encoding="utf-8"))
    contexts = {int(q): query_context(words, stem) for q, words in words_by_query.items()}
    raw_vocab = sorted({word for tokens in words_by_query.values() for word in tokens})
    vocabularies = [sorted({word for ctx in contexts.values() for word in ctx["morph"][variant]})
                    for variant in (0, 1)]
    return contexts, raw_vocab, vocabularies


def _init_worker(base):
    global _STATE
    stem = stemmer()
    contexts, raw_vocab, variants = _queries(base, stem)
    with np.load(base / "index.npz") as raw:
        keys = {name: raw[name] for name in ("qid", "flags", "doc_offsets", "doc_rows")}
    with np.load(base / "raw_stats.npz") as arrays:
        docs = arrays["doc_counts"]
        df = arrays["df"]
        idf = np.log1p((docs[:, None, None] - df + 0.5) / (df + 0.5))
    weights = [(dict(zip(raw_vocab, idf[i, 1])), dict(zip(raw_vocab, idf[i, 2]))) for i in (0, 1)]
    _STATE = stem, contexts, keys, weights, [{word: i for i, word in enumerate(vocab)} for vocab in variants]


def _shard(source, output=None, limit=None):
    stem, contexts, keys, weights, vocab = _STATE
    counters = [[[Counter() for _ in range(3)] for _ in range(2)] for _ in range(2)]
    rows, scoped, url_fields, extras = [], ([], []), [], []
    title_tf, body_tf = ([], []), ([], [])
    docs_done = 0
    started = perf_counter()
    proc = psutil.Process()
    peak = proc.memory_info().rss
    with source.open("rb", buffering=2 * MIB) as docs:
        for line in docs:
            id_, address, title, body = line.decode("utf-8").rstrip("\r\n").split("\t", 3)
            did = int(id_[1:])
            start, end = keys["doc_offsets"][did:did + 2]
            row_ids = keys["doc_rows"][start:end]
            doc_queries = [contexts[int(keys["qid"][row])] for row in row_ids]
            query_terms = set().union(*(c["unique"] for c in doc_queries))
            title_tokens, body_tokens = words(title), words(body)
            title_counts, body_counts = Counter(title_tokens), Counter(body_tokens)
            title_words, body_words = set(title_counts), set(body_counts)
            title_norm, body_norm = _norm_word_forms(title_counts, stem), _norm_word_forms(body_counts, stem)
            flag = int(keys["flags"][did])
            if flag & 2:
                scopes = (0, 1) if flag & 4 else (1,)
                for variant in (0, 1):
                    voc = vocab[variant].keys()
                    title_hits, body_hits = voc & title_norm[variant].keys(), voc & body_norm[variant].keys()
                    union = title_hits | body_hits
                    for scope in scopes:
                        for counter, selected in zip(counters[variant][scope], (title_hits, body_hits, union)):
                            counter.update(selected)
            title_positions, body_positions = postings(title_tokens, query_terms), postings(body_tokens, query_terms)
            parsed_url = url_parts(address)
            norms = [(document_norm(title_counts, cosine), document_norm(body_counts, cosine)) for _, cosine in weights]
            for row, ctx in zip(row_ids, doc_queries):
                rows.append(row)
                url_fields.append(url_features(ctx, parsed_url))
                pl_title = {t: title_positions[t] for t in ctx["unique"] if t in title_positions}
                pl_body = {t: body_positions[t] for t in ctx["unique"] if t in body_positions}
                present = pl_title.keys() | pl_body.keys()
                raw_yo = {word.replace("ё", "е") for word in present}
                raw_stems = set(map(stem, present))
                extras.append((
                    sum(t in title_norm[0] or t in body_norm[0] for t in ctx["morph"][0] if t not in raw_yo),
                    sum(t in title_norm[1] or t in body_norm[1] for t in ctx["morph"][1] if t not in raw_stems),
                ))
                for variant, terms in enumerate(ctx["morph"]):
                    title_tf[variant].extend(title_norm[variant][token] for token in terms)
                    body_tf[variant].extend(body_norm[variant][token] for token in terms)
                common = position_common(ctx, title_tokens, body_tokens, pl_title, pl_body)
                previous = None
                similarity = None
                for scope, (body_idf, cosine_idf) in enumerate(weights):
                    passage_features, passage = position_passage(ctx, body_tokens, pl_body, body_idf)
                    if previous != passage:
                        similarity = sim_common(ctx, title_tokens, title_words, passage)
                    sim = similarities(ctx, title_counts, body_counts, title_words, body_words, passage,
                                       cosine_idf, norms[scope], similarity)
                    scoped[scope].append(common + passage_features + sim)
                    previous = passage
            docs_done += 1
            if docs_done % 512 == 0:
                peak = max(peak, proc.memory_info().rss)
            if limit is not None and docs_done >= limit:
                break
    if output is not None:
        arrays = {}
        for variant in (0, 1):
            hist = np.zeros((2, 3, len(vocab[variant])), dtype=np.int32)
            for scope in (0, 1):
                for field, counts in enumerate(counters[variant][scope]):
                    for word, count in counts.items():
                        hist[scope, field, vocab[variant][word]] = count
            arrays[f"df{variant}"] = hist
            arrays[f"tf{variant}"] = np.asarray((title_tf[variant], body_tf[variant]), dtype=np.int32)
        temp = output.with_suffix(".tmp")
        with temp.open("wb") as file:
            np.savez(file, rows=np.asarray(rows, dtype=np.int32), scoped=np.asarray(scoped, dtype=np.float32),
                     url=np.asarray(url_fields, dtype=np.float32), extras=np.asarray(extras, dtype=np.float32), **arrays)
        temp.replace(output)
    return {"documents": docs_done, "seconds": perf_counter() - started,
            "peak_rss_mib": max(peak, proc.memory_info().rss) / MIB}


def _pilot(sources, base, cache):
    path = cache / "pilot.json"
    memory_mib = psutil.virtual_memory().available / MIB
    cap = min(4, psutil.cpu_count(logical=False) or 1, max(1, int((memory_mib - 900) / 420)))
    if path.exists():
        return min(cap, json.loads(path.read_text(encoding="utf-8"))["workers"])
    sample = [sources[i] for i in np.linspace(0, len(sources) - 1, min(4, len(sources)), dtype=int)]
    trials = []
    for workers in sorted({1, min(cap, len(sample))}):
        begin = perf_counter()
        if workers == 1:
            _init_worker(base)
            data = [_shard(source, limit=320) for source in sample]
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(base,)) as pool:
                tasks = [pool.submit(_shard, source, None, 320) for source in sample]
                data = [task.result() for task in tasks]
        seconds = perf_counter() - begin
        count = sum(stats["documents"] for stats in data)
        if workers == 1:
            steady = sum(stats["seconds"] for stats in data)
        else:
            steady = max(stats["seconds"] for stats in data)
        report = {"workers": workers, "seconds": seconds, "documents": count, "docs_per_second": count / seconds,
                  "steady_docs_per_second": count / steady,
                  "peak_rss_mib": max(stats["peak_rss_mib"] for stats in data)}
        trials.append(report)
        print(f"Extended pilot: {workers} processes {seconds:.2f}s {count / steady:.0f} steady docs/s", flush=True)
    best = max(trials, key=lambda report: report["steady_docs_per_second"])
    workers = next(r["workers"] for r in trials if r["steady_docs_per_second"] >= .95 * best["steady_docs_per_second"])
    atomic_json(path, {"workers": workers, "available_mib": memory_mib, "trials": trials})
    print(f"Extended extraction selected {workers} processes", flush=True)
    return workers


def compute(base, cache):
    sources = sorted((base / "documents").glob("*.tsv"))
    if not sources:
        raise FileNotFoundError("The lexical candidate cache is empty")
    folder = cache / "parts"
    folder.mkdir(exist_ok=True)
    jobs = [(source, folder / f"{source.stem}.npz") for source in sources]
    pending = [(source, path) for source, path in jobs if not path.exists()]
    print(f"Extended candidate shards: {len(jobs) - len(pending)}/{len(jobs)} cached", flush=True)
    if not pending:
        return [path for _, path in jobs]
    workers = _pilot(sources, base, cache)
    started = perf_counter()
    nn = 0
    peak = 0.0
    for shard_idx, row in enumerate(_compute_pending(base, pending, workers), start=1):
        nn += row["documents"]
        peak = max(peak, row["peak_rss_mib"])
        if shard_idx % 5 == 0 or shard_idx == len(pending):
            print(f"Extended {shard_idx}/{len(pending)} new shards, {nn:,} docs, "
                  f"{perf_counter() - started:.1f}s, worker RSS {peak:.0f} MiB, "
                  f"RAM available {psutil.virtual_memory().available / MIB:.0f} MiB", flush=True)
    atomic_json(cache / "compute.json", {"seconds": perf_counter() - started, "new_documents": nn,
                "peak_worker_rss_mib": peak, "workers": workers, "shards": len(jobs)})
    return [path for _, path in jobs]


def _compute_pending(base, pending, workers):
    if workers == 1:
        _init_worker(base)
        for job in pending:
            yield _shard(*job)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init_worker, initargs=(base,)) as pool:
            tasks = [pool.submit(_shard, *job) for job in pending]
            for task in as_completed(tasks):
                yield task.result()


def _expand_morph(tf, ids, starts, lengths, sizes, df, average, n, extra, bm25f):
    norm_title, norm_body = lengths[:, 0], lengths[:, 1]
    idf = np.log1p((n - df + .5) / (df + .5)).astype(np.float32)
    title, body = tf.astype(np.float32)

    def norm(field, avg, b):
        return np.repeat(1 - b + b * field.astype(np.float32) / avg, sizes)

    def add(data):
        return np.add.reduceat(data, starts)

    combined = bm25f["weight_title"] * title / norm(norm_title, average[0], bm25f["b_title"])
    combined += body / norm(norm_body, average[1], bm25f["b_body"])
    k1 = bm25f["k1"]
    hit = (title > 0) | (body > 0)
    term_idf = idf[2, ids]
    return np.column_stack((
        add(idf[1, ids] * 2.5 * body / (body + 1.5 * norm(norm_body, average[1], .75))),
        add(idf[0, ids] * 2.5 * title / (title + 1.5 * norm(norm_title, average[0], .75))),
        add(term_idf * (k1 + 1) * combined / (k1 + combined)),
        add(hit) / sizes, add(title > 0) / sizes, add(body > 0) / sizes,
        add(term_idf * hit) / add(term_idf),
        extra, add(title), add(body),
    )).astype(np.float32)


def materialize(base, cache, paths, output, bm25f):
    import pyarrow as pa
    import pyarrow.parquet as pq

    roots = [output / f"features_extended_{scope}" for scope in ("fit", "full_train")]
    for path in roots:
        path.mkdir(parents=True, exist_ok=True)
        schema = path / "schema.json"
        if schema.exists() and json.loads(schema.read_text(encoding="utf-8"))["cache"] != cache.name:
            raise FileExistsError(f"Different features already exist in {path}")
    if all((path / "schema.json").exists() and
           json.loads((path / "schema.json").read_text(encoding="utf-8"))["cache"] == cache.name and
           all((path / f"{part}.parquet").exists() for part in SPLITS) for path in roots):
        return
    started = perf_counter()
    with np.load(base / "index.npz") as arrays:
        keys = {name: arrays[name] for name in ("qid", "did", "split", "label", "object_id")}
    with np.load(base / "raw_stats.npz") as arrays:
        lengths, doc_counts, lengths_sum = (arrays[name] for name in ("lengths", "doc_counts", "lengths_sum"))
    contexts, _, vocab = _queries(base, stemmer())
    scopes = np.empty((2, len(keys["qid"]), len(SCOPED_NAMES)), dtype=np.float32)
    url = np.empty((len(keys["qid"]), len(FAMILIES["E14"])), dtype=np.float32)
    extras = np.empty((len(keys["qid"]), 2), dtype=np.float32)
    offsets, term_ids, tf, df = [], [], [], []
    for variant in (0, 1):
        vocabulary = {word: i for i, word in enumerate(vocab[variant])}
        words_by_query = {q: tuple(vocabulary[t] for t in context["morph"][variant]) for q, context in contexts.items()}
        widths = np.fromiter((len(words_by_query[q]) for q in keys["qid"]), dtype=np.int32, count=len(keys["qid"]))
        offset = np.r_[0, np.cumsum(widths, dtype=np.int32)]
        offsets.append(offset)
        term_ids.append(np.fromiter((term for q in keys["qid"] for term in words_by_query[q]),
                                    dtype=np.int32, count=int(offset[-1])))
        tf.append(np.empty((2, offset[-1]), dtype=np.int32))
        df.append(np.zeros((2, 3, len(vocab[variant])), dtype=np.int32))
    seen = np.zeros(len(keys["qid"]), dtype=bool)
    for path in paths:
        with np.load(path) as arrays:
            rows = arrays["rows"]
            if seen[rows].any() or len(np.unique(rows)) != len(rows):
                raise ValueError(f"Duplicated feature rows at {path}")
            seen[rows] = True
            scopes[:, rows] = arrays["scoped"]
            url[rows], extras[rows] = arrays["url"], arrays["extras"]
            for j in (0, 1):
                offset = offsets[j]
                widths = offset[rows + 1] - offset[rows]
                source_offsets = np.r_[0, np.cumsum(widths, dtype=np.int32)]
                target = np.repeat(offset[rows] - source_offsets[:-1], widths) + np.arange(source_offsets[-1])
                tf[j][:, target] = arrays[f"tf{j}"]
                df[j] += arrays[f"df{j}"]
    if not seen.all() or any((hist > doc_counts[:, None, None]).any() for hist in df):
        raise ValueError("Incomplete feature cache or invalid normalized document frequencies")
    for scope, path in enumerate(roots):
        n = doc_counts[scope]
        average = np.maximum(1, lengths_sum[scope] / n).astype(np.float32)
        morph = [_expand_morph(tf[j], term_ids[j], offsets[j][:-1], lengths, np.diff(offsets[j]), df[j][scope],
                               average, n, extras[:, j], bm25f) for j in (0, 1)]
        arrays = {**dict(zip(FAMILIES["E12"], np.column_stack(morph).T)),
                  **dict(zip(SCOPED_NAMES, scopes[scope].T)), **dict(zip(FAMILIES["E14"], url.T))}
        del morph
        columns = [name for names in FAMILIES.values() for name in names]
        for code, part in enumerate(SPLITS):
            selected = np.flatnonzero(keys["split"] == code)
            rows = selected[np.lexsort((keys["did"][selected], keys["qid"][selected]))]
            values = {"QueryId": pa.array(keys["qid"][rows], type=pa.int32()),
                      "DocumentId": pa.array([f"D{id_:09d}" for id_ in keys["did"][rows]], type=pa.string()),
                      "ObjectId": pa.array(keys["object_id"][rows], mask=keys["object_id"][rows] == 0, type=pa.int32()),
                      "Label": pa.array(keys["label"][rows], mask=keys["label"][rows] < 0, type=pa.int8())}
            values.update({name: arrays[name][rows] for name in columns})
            if not all(np.isfinite(values[name]).all() for name in columns):
                raise ValueError(f"Invalid numerical values in {part}")
            temporary = path / f"{part}.tmp"
            pq.write_table(pa.table(values), temporary, compression="zstd", row_group_size=32768)
            temporary.replace(path / f"{part}.parquet")
        atomic_json(path / "schema.json", {"features": columns, "families": FAMILIES, "cache": cache.name,
                                          "bm25f": bm25f, "documents_in_idf": int(n),
                                          "statistics_scope": ("fit", "full_train")[scope]})
        del arrays
        gc.collect()
    atomic_json(cache / "materialize.json", {"seconds": perf_counter() - started,
                                           "rows": int(seen.sum()), "features": len(columns)})
    print(f"Both extended feature scopes ready ({perf_counter() - started:.1f}s)", flush=True)
