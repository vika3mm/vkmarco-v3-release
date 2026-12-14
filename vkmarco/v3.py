"""Prepare features, replay the frozen V3 submission, or refit its five rankers."""
import argparse
from pathlib import Path

from . import domain_prior, extended_cache, features, submission
from .data_io import FILES, extract, make_index, versioned_cache
from .deadline_models import fit_model, load_features, persist_model, read_json
from .deadline_stage import _test_scores, sha
from .ltr_data import combine
from .ltr_search import save_submission


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "artifacts/v3.json"


def required_files(root, names):
    missing = [str(root / name) for name in names if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing input files:\n" + "\n".join(missing))


def prepare(data, cache_root, feature_root, bm25f):
    required_files(data, FILES)
    base = versioned_cache(data, cache_root)
    index = make_index(data, base)
    shards = extract(data, base, index)
    workers = features.pilot(shards, base, index)
    stats = features.merge(base, index, features.tokenize(shards, base, index, workers))
    features.export_features(index, stats, feature_root / "features_full_train", bm25f, "full_train")
    extended = extended_cache.versioned_cache(base, cache_root)
    parts = extended_cache.compute(base, extended)
    extended_cache.materialize(base, extended, parts, feature_root, bm25f)
    domain_prior.build_tables(base, feature_root, extended / "domains", shards)


def feature_names(manifest):
    return next(component["names"] for component in manifest["components"] if component["id"] == "E23")


def require_features(root, parts):
    required_files(root, [f"features{kind}_full_train/{name}"
                          for kind in ("", "_extended", "_domain")
                          for name in ("schema.json", *(f"{part}.parquet" for part in parts))])


def export(manifest, components, features_root, data, path, model_root, expected=None):
    required_files(data, ["sample_submission.csv"])
    require_features(features_root, ("test",))
    required_files(model_root, [component["model"] for component in components])
    test, scores = _test_scores(manifest["candidate"], components, features_root=features_root,
                                feature_names=feature_names(manifest), model_root=model_root)
    save_submission(path, data, test, scores)
    digest = sha(path)
    print(f"SHA-256 {digest}  {path}", flush=True)
    if expected is not None and digest != expected:
        raise ValueError(f"Submission SHA-256 differs from V3 ({expected})")


def refit(manifest, features_root, model_dir, device):
    parts = ("fit", "dev", "holdout")
    require_features(features_root, parts)
    model_dir.mkdir(parents=True, exist_ok=False)
    matrix = combine([load_features(part, scope="full_train", output=features_root,
                                    names=feature_names(manifest)) for part in parts])
    components = []
    for component in manifest["components"]:
        if (len(matrix.groups()), len(matrix.label)) != (component["training_queries"], component["training_pairs"]):
            raise ValueError("Full Train size differs from V3")
        selected = matrix.columns(component["names"])
        task_type = device or component["device"]
        identifier = component["id"]
        print(f"Refitting {identifier} on {task_type} with {component['trees']} trees", flush=True)
        model, _, trees = fit_model(component["algorithm"], selected, None, component["params"], task_type)
        if trees != component["trees"]:
            raise ValueError(f"Unexpected tree count for {identifier}: {trees}")
        path = model_dir / f"{identifier}.cbm"
        persist_model(model, path)
        components.append({**component, "model": path.name, "sha256": sha(path), "device": task_type})
    return components


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="run", choices=("run", "prepare", "replay", "train"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--features", type=Path, default=Path("work/features"))
    parser.add_argument("--submission", type=Path)
    parser.add_argument("--refit-dir", type=Path, default=Path("work/refit"))
    parser.add_argument("--device", choices=("GPU", "CPU"), help="Override the retraining device")
    args = parser.parse_args()
    manifest = read_json(MANIFEST)
    if args.stage in ("run", "prepare"):
        prepare(args.data, args.cache, args.features, manifest["feature_bm25f"])
    if args.stage in ("run", "replay"):
        output = args.submission or Path(manifest["submission"])
        export(manifest, manifest["components"], args.features, args.data, output, ROOT, manifest["sha256"])
    elif args.stage == "train":
        output = args.submission or Path("results/submission_refit_v3.csv")
        if output.exists():
            raise FileExistsError(output)
        required_files(args.data, ["sample_submission.csv"])
        require_features(args.features, ("test",))
        components = refit(manifest, args.features, args.refit_dir, args.device)
        export(manifest, components, args.features, args.data, output, args.refit_dir)


if __name__ == "__main__":
    main()
