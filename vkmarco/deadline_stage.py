"""Search inexpensive score mixtures and export independently reproducible finalists."""
import argparse
import hashlib
import itertools
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import rankdata

from . import submission
from .data_io import atomic_json
from .deadline_models import (ARTIFACTS, MODELS, OUTPUT, fit_model, load_features,
                              persist_model, read_json, restore_model, score_model)
from .final_stage import _dev_predictions, verify_baseline
from .ltr_artifacts import evaluate, get_report, log_record, prediction_scores, report_path, write_predictions
from .ltr_data import combine, load_part
from .ltr_search import paired_bootstrap, save_submission
from .metrics import normalize_by_query


OBSERVED = {"id": "E27", "public_ndcg_at_10": .62510, "submitted": 3, "remaining": 2, "source": "user_reported"}
PREVIOUS = ("E23", "E27.seed")
SEEDS = ("E34.seed101", "E34.depth6", "E34.depth7", "E34.depth9", "E34.depth10", "E34.seed211")
DIVERSE = ("E19.all", "E35.nodomain", "E20", "E26", "E29", "E29.cpu", "E29.deep", "E30.label",
           "E30.gain", "E30.class", "E31.soft", "E31.soft2", "E31.lambda", "E31.ndcg", "E32", "E33")
RANK_MODES = ("percentile", "rrf12", "rrf30", "rrf60", "softz")
LEXICAL = ("E19.all", "E35.nodomain")
DATA = Path("data")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def transforms(qid, scores, modes):
    scaled = normalize_by_query(scores, qid)
    values = {"z": scaled}
    if "softz" in modes:
        values["softz"] = np.tanh(scaled / 1.8)
    if any(mode.startswith("rrf") or mode == "percentile" for mode in modes):
        starts = np.r_[0, np.flatnonzero(qid[1:] != qid[:-1]) + 1, len(qid)]
        ranks = np.concatenate([rankdata(-scores[a:b], method="average") for a, b in zip(starts[:-1], starts[1:])])
        if "percentile" in modes:
            sizes = np.diff(starts)
            values["percentile"] = 1 - (ranks - 1) / np.repeat(np.maximum(sizes - 1, 1), sizes)
        for mode in modes:
            if mode.startswith("rrf"):
                values[mode] = 1 / (int(mode[3:]) + ranks)
    return values


def mixture(transformed, weights, mode, gate=None, query_length=None):
    total = sum(weight * transformed[name][mode] for name, weight in weights.items())
    if gate is None:
        return total
    share = sum(weight for name, weight in weights.items() if name in LEXICAL)
    lexical_sum = sum(weight * transformed[name][mode] for name, weight in weights.items() if name in LEXICAL)
    regions = np.searchsorted(gate["length_regions"], query_length, side="left")
    delta = np.clip(np.asarray(gate["shifts"])[regions], .01 - share, .99 - share)
    return total + delta * (lexical_sum / share - (total - lexical_sum) / (1 - share))


def search(tag):
    path = ARTIFACTS / f"search_{tag}.json"
    if path.exists():
        raise FileExistsError(path)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    dev = load_part(OUTPUT / "features_fit", "dev", ["query_length"])
    query_length = dev.x[:, 0]
    e27 = _dev_predictions(OUTPUT, "E27", dev)
    reference = evaluate(dev, e27)
    modes = ("z", *RANK_MODES)
    names = [name for name in (*PREVIOUS, *SEEDS, *DIVERSE)
             if report_path(OUTPUT, name).exists() and get_report(OUTPUT, name)["status"] == "completed"]
    raw = {name: _dev_predictions(OUTPUT, name, dev) for name in names}
    transformed = {name: transforms(dev.qid, scores, modes) for name, scores in raw.items()}
    trials = {}
    best = {}

    def try_mix(family, mode, weights, gate=None):
        weights = {name: float(round(weight, 10)) for name, weight in sorted(weights.items()) if weight > 1e-8}
        key = (mode, tuple(weights.items()), None if gate is None else tuple(gate["shifts"]))
        if key in trials:
            return trials[key]["dev_ndcg_at_10"]
        scores = raw[next(iter(weights))] if len(weights) == 1 else mixture(transformed, weights, mode, gate, query_length)
        metric = evaluate(dev, scores)
        result = {"family": family, "mode": mode, "weights": weights, "dev_ndcg_at_10": metric}
        if gate is not None:
            result["gate"] = gate
        trials[key] = result
        if family not in best or metric > best[family]["dev_ndcg_at_10"]:
            best[family] = result
        return metric

    anchor = {name: .5 for name in PREVIOUS}
    try_mix("E34", "z", anchor)
    for candidate in PREVIOUS:
        for share in (.35, .65):
            try_mix("E34", "z", {name: share if name == candidate else 1 - share for name in PREVIOUS})
    for name in SEEDS:
        if name in raw:
            for weight in (.12, .23, .36):
                try_mix("E34", "z", {**{k: (1 - weight) * w for k, w in anchor.items()}, name: weight})
            try_mix("E34", "z", {name: 1.0})
    others = [name for name in SEEDS if name in raw]
    for count in (2, 3):
        for subset in itertools.combinations(others, count):
            group = (*PREVIOUS, *subset)
            try_mix("E34", "z", dict.fromkeys(group, 1 / len(group)))
            try_mix("E34", "z", {**dict.fromkeys(PREVIOUS, .30), **dict.fromkeys(subset, .40 / count)})
    early = ARTIFACTS / "search_early.json"
    if early.exists():
        for item in read_json(early)["best_by_family"].values():
            try_mix(item["family"], item["mode"], item["weights"])
    cat = best["E34"]["weights"]
    diversity = [name for name in DIVERSE if name in raw]
    for name in diversity:
        try_mix("E35", "z", {name: 1.0})
        for pivot in (anchor, cat):
            for weight in (.08, .16, .26):
                try_mix("E35", "z", {**{k: (1 - weight) * w for k, w in pivot.items()}, name: weight})
    for xgb in ("E29", "E29.deep", "E29.cpu"):
        for point in ("E30.label", "E30.gain", "E30.class"):
            if xgb in raw and point in raw:
                try_mix("E35", "z", {**{name: .80 * weight for name, weight in cat.items()}, xgb: .10, point: .10})
    eligible = sorted((item for item in trials.values() if item["family"] == "E35" and len(item["weights"]) > 1),
                      key=lambda item: item["dev_ndcg_at_10"], reverse=True)
    if eligible:
        touched = []
        for item in eligible:
            extra = next(name for name in item["weights"] if name in diversity)
            if extra not in touched:
                touched.append(extra)
            if len(touched) >= 5:
                break
        for left, right in itertools.combinations(touched, 2):
            for weight in (.08, .16):
                try_mix("E35", "z", {**{k: (1 - 2 * weight) * w for k, w in cat.items()}, left: weight, right: weight})
    pivots = [anchor, cat] + [item["weights"] for item in eligible[:12]]
    if "E35" in best:
        pivots.append(best["E35"]["weights"])
    for weights in pivots:
        if len(weights) > 1:
            for mode in RANK_MODES:
                try_mix("E36", mode, weights)
    if tag != "early":
        starting = sorted((item for item in best.values() if len(item["weights"]) > 1),
                          key=lambda item: item["dev_ndcg_at_10"], reverse=True)
        pivot = best.get("E35", best["E34"])["weights"]
        for name in (*others, *diversity):
            if name not in pivot and len(pivot) > 1:
                for weight in (.06, .12):
                    try_mix("E35", "z", {**{key: (1 - weight) * w for key, w in pivot.items()}, name: weight})
        for item in starting:
            family, mode = item["family"], item["mode"]
            weights = item["weights"]
            for name in weights:
                others = {key: value for key, value in weights.items() if key != name}
                remainder = sum(others.values())
                for shift in (-.06, .06):
                    weight = weights[name] + shift
                    if 0 < weight < 1:
                        try_mix(family, mode, {**{k: (1 - weight) * w / remainder for k, w in others.items()}, name: weight})
    gate_path = ARTIFACTS / "adaptive_oof.json"
    if gate_path.exists():
        learned = read_json(gate_path)
        if learned["allow_dev_trial"]:
            gate = {name: learned[name] for name in ("shifts", "length_regions")}
            best_static = sorted(trials.values(), key=lambda item: item["dev_ndcg_at_10"], reverse=True)
            suitable = [item for item in best_static if .07 < sum(item["weights"].get(name, 0) for name in LEXICAL) < .75]
            for item in suitable[:3]:
                try_mix("E36", item["mode"], item["weights"], gate)
    ordered = sorted(trials.values(), key=lambda item: item["dev_ndcg_at_10"], reverse=True)
    for family, result in best.items():
        weights, mode = result["weights"], result["mode"]
        scores = raw[next(iter(weights))] if len(weights) == 1 else mixture(transformed, weights, mode,
                                                                            result.get("gate"), query_length)
        target = ARTIFACTS / f"{tag}_{family}_dev.parquet"
        write_predictions(target, dev, scores)
        result.update(bootstrap_vs_E27=paired_bootstrap(dev, e27, scores), dev_predictions=str(target))
    result = {"id": tag, "reference": reference, "available": names, "winner": ordered[0], "best_by_family": best,
              "trials": ordered, "seconds": perf_counter() - start}
    atomic_json(path, result)
    print(f"{tag}: {len(trials)} mixtures. Winner {ordered[0]}; {path}", flush=True)
    return result


def _full_train(feature_set):
    result = combine([load_features(part, feature_set, "full_train") for part in ("fit", "dev", "holdout")])
    if len(result.groups()) != 14543 or len(result.label) != 460030:
        raise ValueError("Full training dataset is incomplete")
    return result


def refit(identifier, cache):
    previous = read_json(OUTPUT / "final/selection.json")
    if identifier in PREVIOUS:
        component = next(record for record in previous["components"] if record["id"] == identifier)
        return {**component, "sha256": sha(component["model"]), "feature_set": "base"}
    report = get_report(OUTPUT, identifier)
    path = ARTIFACTS / f"refit_{identifier}.json"
    if path.exists():
        component = read_json(path)
        if sha(component["model"]) != component["sha256"]:
            raise ValueError(f"Saved refit changed: {identifier}")
        return component
    algorithm = report["algorithm"]
    feature_set = report.get("feature_set", "base")
    if feature_set not in cache:
        cache.clear()
        cache[feature_set] = _full_train(feature_set)
    data = cache[feature_set].columns(report["names"])
    key = "n_estimators" if algorithm in ("xgboost", "lightgbm") else "iterations"
    params = {**report["params"], key: report["best_iteration"]}
    start = perf_counter()
    print(f"Refitting {identifier} with {params[key]} trees on full Train", flush=True)
    model, _, trees = fit_model(algorithm, data, None, params, report["device"])
    suffix = ".ubj" if algorithm == "xgboost" else ".txt" if algorithm == "lightgbm" else ".cbm"
    target = MODELS / f"full_{identifier}{suffix}"
    if algorithm == "lightgbm":
        model = model.booster_
    persist_model(model, target)
    result = {"id": identifier, "model": str(target), "algorithm": algorithm, "names": report["names"],
              "trees": int(trees), "params": params, "sha256": sha(target), "feature_set": feature_set,
              "fit_seconds": perf_counter() - start, "training_queries": len(data.groups()),
              "training_pairs": len(data.label)}
    atomic_json(path, result)
    return result


def _test_scores(candidate, components, *, features_root=OUTPUT, feature_names=None, model_root=Path(".")):
    matrices, predictions = {}, {}
    for component in components:
        feature_set = component["feature_set"]
        if feature_set not in matrices:
            matrices[feature_set] = load_features("test", feature_set, "full_train", output=features_root,
                                                  names=feature_names)
        test = matrices[feature_set]
        path = model_root / component["model"]
        if sha(path) != component["sha256"]:
            raise ValueError(f"Hash mismatch in {path}")
        model = restore_model(path, component["algorithm"])
        predictions[component["id"]] = score_model(model, test.columns(component["names"]),
                                                    component["algorithm"], component["trees"])
    if len(predictions) == 1:
        return test, next(iter(predictions.values()))
    mode = candidate["mode"]
    normalized = {name: transforms(test.qid, scores, (mode,)) for name, scores in predictions.items()}
    query_length = test.x[:, test.names.index("query_length")]
    return test, mixture(normalized, candidate["weights"], mode, candidate.get("gate"), query_length)


def export(tag, version):
    started = perf_counter()
    verify_baseline(OUTPUT)
    if sha(OUTPUT / "submission_final.csv") != read_json(OUTPUT / "final/selection.json")["sha256"]:
        raise ValueError("The E27 submission changed")
    manifest = ARTIFACTS / f"submission_final_v{version}.json"
    if manifest.exists():
        return replay(version)
    result = read_json(ARTIFACTS / f"search_{tag}.json")
    candidate = result["winner"]
    previous = result["reference"]
    comparisons = {}
    if version == 3:
        prior = read_json(ARTIFACTS / "submission_final_v2.json")["candidate"]
        previous = prior["dev_ndcg_at_10"]
    if candidate["dev_ndcg_at_10"] <= previous + 1e-10:
        print(f"No improvement over {previous:.8f} in {tag}", flush=True)
        return
    if version == 3:
        dev = load_part(OUTPUT / "features_fit", "dev", ["query_length"])
        old_scores = prediction_scores(Path(prior["dev_predictions"]), dev)
        new_scores = prediction_scores(Path(candidate["dev_predictions"]), dev)
        comparisons["bootstrap_vs_v2"] = paired_bootstrap(dev, old_scores, new_scores)
    cache = {}
    components = [refit(name, cache) for name in candidate["weights"]]
    cache.clear()
    test, scores = _test_scores(candidate, components)
    path = OUTPUT / f"submission_final_v{version}.csv"
    save_submission(path, DATA, test, scores)
    atomic_json(manifest, {"submission": str(path), "sha256": sha(path), "rows": submission.validate(path, DATA),
                           "candidate": candidate, "components": components, "dev_search": tag,
                           "baseline_comparison": result["reference"], "selection_split": "dev",
                           "export_seconds": perf_counter() - started, **comparisons})
    print(f"{path} Dev={candidate['dev_ndcg_at_10']:.8f} SHA256={sha(path)}", flush=True)


def replay(version):
    manifest = read_json(ARTIFACTS / f"submission_final_v{version}.json")
    path = Path(manifest["submission"])
    test, scores = _test_scores(manifest["candidate"], manifest["components"])
    save_submission(path, DATA, test, scores)
    if sha(path) != manifest["sha256"]:
        raise ValueError("Submission hash changed")
    print(f"Replayed {path} SHA256={manifest['sha256']}", flush=True)


def journal(tag):
    if not report_path(OUTPUT, "E27.public").exists():
        log_record(OUTPUT, {"id": "E27.public", "approach": "E27 на Kaggle", "hypothesis": "Отправка пользователя",
                            "status": "completed_kaggle_reported", "evaluation_scope": "kaggle_public",
                            "kaggle_public_ndcg_at_10": OBSERVED["public_ndcg_at_10"],
                            "conclusion": "Пользователь подтвердил 3 из 5 отправок."})
    result = read_json(ARTIFACTS / f"search_{tag}.json")
    for family, item in result["best_by_family"].items():
        if not report_path(OUTPUT, family).exists():
            log_record(OUTPUT, {"id": family, "approach": "Смешивание сохранённых Dev-скоров", "status": "completed",
                                "hypothesis": "Разнообразие моделей и преобразований улучшает ансамбль E27.",
                                "params": {key: item[key] for key in ("weights", "mode", "gate") if key in item},
                                "dev_ndcg_at_10": item["dev_ndcg_at_10"], "seconds": result["seconds"],
                                "dev_predictions": item["dev_predictions"], "bootstrap_vs_E27": item["bootstrap_vs_E27"]})
    for version in (2, 3):
        manifest = ARTIFACTS / f"submission_final_v{version}.json"
        if manifest.exists():
            saved = read_json(manifest)
            candidate = saved["candidate"]
            identifier = f"{candidate['family']}.v{version}"
            if not report_path(OUTPUT, identifier).exists():
                log_record(OUTPUT, {"id": identifier, "approach": "Экспорт финального ансамбля", "status": "completed",
                                    "hypothesis": "Воспроизвести найденную на Dev смесь на полном Train.",
                                    "params": {key: candidate[key] for key in ("weights", "mode", "gate") if key in candidate},
                                    "dev_ndcg_at_10": candidate["dev_ndcg_at_10"],
                                    "seconds": saved.get("export_seconds", read_json(ARTIFACTS / f"search_{saved['dev_search']}.json")["seconds"]),
                                    "conclusion": saved["submission"], "manifest": str(manifest)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("search", "export", "replay", "journal"))
    parser.add_argument("--tag", default="complete")
    parser.add_argument("--version", type=int, choices=(2, 3), default=2)
    args = parser.parse_args()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    if not (ARTIFACTS / "kaggle_observed_E27.json").exists():
        atomic_json(ARTIFACTS / "kaggle_observed_E27.json", OBSERVED)
    if args.stage == "search":
        search(args.tag)
    elif args.stage == "export":
        export(args.tag, args.version)
    elif args.stage == "replay":
        replay(args.version)
    else:
        journal(args.tag)


if __name__ == "__main__":
    main()
