import argparse
import shutil
from pathlib import Path
from time import perf_counter

from .data_io import atomic_json, extract, make_index, versioned_cache
from .features import merge, pilot, tokenize


def main():
    parser = argparse.ArgumentParser(description="VK MARCO lexical reranking")
    parser.add_argument("stage", choices=("prepare", "run", "verify", "features"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--submission", type=Path)
    parser.add_argument("--statistics", choices=("fit", "full_train"), default="fit")
    args = parser.parse_args()
    if args.stage == "verify":
        from .submission import validate

        if args.submission is None:
            parser.error("--submission is required for verify")
        print(f"Verified {validate(args.submission, args.data)} rows")
        return
    cache = versioned_cache(args.data, args.cache)
    print(f"Cache directory: {cache}", flush=True)
    if args.stage == "prepare":
        started = perf_counter()
        index = make_index(args.data, cache)
        args.output.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cache / "query_split.csv", args.output / "query_split.csv")
        step = perf_counter()
        shards = extract(args.data, cache, index)
        extraction = perf_counter() - step
        workers = pilot(shards, cache, index)
        step = perf_counter()
        stats = tokenize(shards, cache, index, workers)
        tokenize_seconds = perf_counter() - step
        step = perf_counter()
        raw = merge(cache, index, stats)
        if not (cache / "prepare_run.json").exists():
            atomic_json(cache / "prepare_run.json", {"seconds": perf_counter() - started,
                        "extraction_seconds": extraction, "tokenize_seconds": tokenize_seconds,
                        "merge_seconds": perf_counter() - step, "shards": len(shards)})
        print(f"Raw stats ready: {raw} ({perf_counter() - started:.1f} s)", flush=True)
    else:
        from .experiments import run, write_features

        if args.stage == "run":
            run(args.data, cache, args.output, args.submission)
        else:
            write_features(cache, args.output, args.statistics)


if __name__ == "__main__":
    main()
