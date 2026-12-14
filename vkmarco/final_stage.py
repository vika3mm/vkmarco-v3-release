import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import submission
from .data_io import atomic_json
from .extended_train import _dataset
from .ltr_artifacts import compare, evaluate, get_report, log_record, prediction_scores, report_path, write_predictions
from .ltr_data import PARTS, combine, load_part
from .ltr_search import paired_bootstrap, save_submission
from .ltr_train import experiment, predict, read_model, save_model, train
from .metrics import normalize_by_query


BASELINE = "E23"
BASELINE_SUBMISSION = "submission_ltr_extended.csv"
BASELINE_SHA256 = "c5257722b76e02e8ceb7b618c2ea0f5f1aac63f72e58a26a0e58efa36539ff2a"
BASELINE_MODEL = "models/ltr/final_extended_E23.cbm"
BASELINE_MODEL_SHA256 = "de2d52fee9d44000aa566e8424fa6d7f87b2009a241abcc4e4359aad4415b089"


def verify_baseline(output):
    for path, digest in ((output / BASELINE_SUBMISSION, BASELINE_SHA256), (Path(BASELINE_MODEL), BASELINE_MODEL_SHA256)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"The submitted E23 artifact changed: {path}")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _features(output, part, names, scope="fit"):
    text = output / f"features_extended_{scope}/schema.json"
    domain = output / f"features_domain_{scope}/schema.json"
    available = set(_read(text)["features"] + _read(domain)["features"])
    return _dataset(output, part, [name for name in names if name in available], scope).columns(names)


def _dev_predictions(output, id_, dev):
    path = report_path(output, id_).with_name("dev_predictions.parquet")
    return prediction_scores(path, dev)


def blend(data, scores_by_id, weights):
    if len(weights) == 1:
        return scores_by_id[next(iter(weights))]
    return sum(weight * normalize_by_query(scores_by_id[id_], data.qid) for id_, weight in weights.items())


def _blend_experiment(output, id_, approach, dev, components, baseline_score, weights):
    path = report_path(output, id_)
    if path.exists():
        return get_report(output, id_)
    started = perf_counter()
    scores = blend(dev, components, weights)
    quality = evaluate(dev, scores)
    report = {"id": id_, "algorithm": "ensemble", "approach": approach, "params": {"weights": weights, "normalization": "query_z_score"},
              "hypothesis": "Независимые ранкеры могут давать дополняющие прогнозы на одном Dev.",
              "status": "completed", "device": "CPU", "names": list(dev.names), "dev_ndcg_at_10": quality,
              "seconds": perf_counter() - started, "feature_groups": "165 признаков, z-score скоров внутри запроса",
              "conclusion": f"Разница с E23 на Dev {quality - baseline_score:+.6f}."}
    path.parent.mkdir(parents=True, exist_ok=True)
    write_predictions(path.with_name("dev_predictions.parquet"), dev, scores)
    log_record(output, report)
    return report


def _series(output, stem, approach, dev, predictions, trials, baseline):
    reports = [_blend_experiment(output, f"{stem}.{i:02d}", approach, dev, predictions,
                                baseline["dev_ndcg_at_10"], weights) for i, weights in enumerate(trials, 1)]
    best = max(reports, key=lambda report: report["dev_ndcg_at_10"])
    summary = {**best, "id": stem, "trials": [report["id"] for report in reports], "best_trial": best["id"],
               "seconds": sum(report["seconds"] for report in reports)}
    path = report_path(output, stem)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        write_predictions(path.with_name("dev_predictions.parquet"), dev, _dev_predictions(output, best["id"], dev))
        log_record(output, summary)
    return get_report(output, stem)


def quick(args):
    verify_baseline(args.output)
    root = args.output / "final"
    root.mkdir(parents=True, exist_ok=True)
    base = get_report(args.output, BASELINE)
    light = get_report(args.output, "E20")
    if base["names"] != light["names"] or len(base["names"]) != 165:
        raise ValueError("The reference models must use the same 165 features")
    fit, dev = (_features(args.output, part, base["names"]) for part in ("fit", "dev"))
    if len(fit.groups()) != 10_179 or len(dev.groups()) != 2_182:
        raise ValueError("Unexpected Fit/Dev split")
    params = {**base["params"], "loss_function": "PairLogit:max_pairs=100"}
    pair = experiment("E26", "CatBoost PairLogit · расширенные признаки",
                      "Парная логистическая функция может улучшить скор на расширенных 165 признаках.",
                      "catboost", fit, dev, params, base["device"], args.output, args.models,
                      feature_groups="те же 165 признаков, что у E23")
    compare(args.output, pair, base)
    alternate = experiment("E27.seed", "CatBoost YetiRank · seed 73",
                           "Смена seed может дать полезное разнообразие при одинаковых признаках и параметрах.",
                           "catboost", fit, dev, {**base["params"], "random_seed": 73}, base["device"],
                           args.output, args.models, feature_groups="те же 165 признаков, что у E23")
    compare(args.output, alternate, base)
    predictions = {model["id"]: _dev_predictions(args.output, model["id"], dev) for model in (base, pair, alternate, light)}
    cat_trials = [
        {"E23": .75, "E27.seed": .25}, {"E23": .5, "E27.seed": .5}, {"E23": .25, "E27.seed": .75},
        {"E23": .75, "E26": .25}, {"E23": .5, "E26": .5}, {"E23": .5, "E27.seed": .25, "E26": .25},
    ]
    cat = _series(args.output, "E27", "Ансамбль CatBoost", dev, predictions, cat_trials, base)
    light_trials = [{"E23": weight, "E20": 1 - weight} for weight in (.75, .5, .25)]
    hybrid = _series(args.output, "E28", "CatBoost E23 + LightGBM E20", dev, predictions, light_trials, base)
    contenders = [base, pair, alternate, cat, hybrid]
    intervals = {}
    for item in contenders[1:]:
        interval = paired_bootstrap(dev, predictions[BASELINE], _dev_predictions(args.output, item["id"], dev))
        intervals[item["id"]] = interval
    result = {"experiments": [item["id"] for item in contenders], "bootstrap_vs_E23": intervals,
              "best_quick": max(contenders, key=lambda item: item["dev_ndcg_at_10"])["id"]}
    atomic_json(root / "quick.json", result)


def _components(report):
    return report["params"]["weights"] if report["algorithm"] == "ensemble" else {report["id"]: 1.0}


def _predictions_for(output, report, data):
    result = {}
    for id_ in _components(report):
        source = get_report(output, id_)
        model = read_model(Path(source["model"]), source["algorithm"])
        result[id_] = predict(model, data.columns(source["names"]), source["algorithm"])
    return blend(data, result, _components(report))


def _refit(args, id_, fit):
    report = get_report(args.output, id_)
    if id_ == BASELINE:
        original = _read(args.output / "extended/final.json")
        return {"id": id_, "model": original["model"], "algorithm": "catboost",
                "params": original["params"], "trees": original["trees"], "fit_seconds": original["fit_seconds"],
                "reused": True, "names": original["features"], "training_queries": original["training_queries"],
                "training_pairs": original["training_pairs"]}
    params = dict(report["params"])
    key = "iterations" if report["algorithm"] == "catboost" else "n_estimators"
    params[key] = report["best_iteration"]
    directory = args.output / "final" / "refits"
    directory.mkdir(exist_ok=True)
    record = directory / f"{id_}.json"
    if record.exists():
        cached = _read(record)
        if (cached["params"] != params or cached["training_queries"] != len(fit.groups())
                or cached["training_pairs"] != len(fit.qid)
                or hashlib.sha256(Path(cached["model"]).read_bytes()).hexdigest() != cached["sha256"]):
            raise ValueError(f"Cached refit does not match the final training configuration: {id_}")
        return cached
    model, _, trees, seconds = train(report["algorithm"], fit.columns(report["names"]), None,
                                    params, report["device"], fixed=True)
    path = save_model(model, f"final_stage_{id_}", report["algorithm"], args.models)
    info = {"id": id_, "model": str(path), "algorithm": report["algorithm"], "params": params, "trees": trees,
            "fit_seconds": seconds, "reused": False, "names": report["names"], "training_queries": len(fit.groups()),
            "training_pairs": len(fit.qid), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    atomic_json(record, info)
    return info


def replay(args, target=None):
    root = args.output / "final"
    final = _read(root / "selection.json")
    test = _features(Path(final["feature_root"]), "test", final["names"], "full_train")
    scores = {}
    for component in final["components"]:
        model = read_model(Path(component["model"]), component["algorithm"])
        scores[component["id"]] = predict(model, test.columns(component["names"]), component["algorithm"])
    predictions = blend(test, scores, final["weights"])
    stored = Path(final["submission"])
    with stored.open(newline="", encoding="utf-8") as file:
        import csv

        old = {int(row["ObjectId"]): float(row["Score"]) for row in csv.DictReader(file)}
    if not np.array_equal(predictions, np.fromiter((old[int(key)] for key in test.object_id), np.float64)):
        raise ValueError("The saved components do not reproduce the submission")
    count = submission.validate(stored, args.data)
    if target is not None:
        submission.write(target, args.data, test.object_id, predictions)
    return count, hashlib.sha256(stored.read_bytes()).hexdigest()


def provisional(args):
    """Preserve a quick winner before the augmented HW2 features finish."""
    verify_baseline(args.output)
    root = args.output / "final"
    winner = get_report(args.output, _read(root / "quick.json")["best_quick"])
    if winner["id"] == BASELINE:
        return
    ready = root / "quick_candidate.json"
    path = root / "quick_candidate.csv"
    if ready.exists():
        submission.validate(path, args.data)
        return
    weights = _components(winner)
    fit = combine([_features(args.output, part, winner["names"], "full_train") for part in PARTS[:3]])
    if len(fit.groups()) != 14_543:
        raise ValueError("Unexpected project train query count")
    components = [_refit(args, id_, fit) for id_ in weights]
    del fit
    test = _features(args.output, "test", winner["names"], "full_train")
    scores = {}
    for component in components:
        model = read_model(Path(component["model"]), component["algorithm"])
        scores[component["id"]] = predict(model, test.columns(component["names"]), component["algorithm"])
    save_submission(path, args.data, test, blend(test, scores, weights))
    count = submission.validate(path, args.data)
    atomic_json(ready, {"winner": winner["id"], "weights": weights, "dev_ndcg_at_10": winner["dev_ndcg_at_10"],
                        "components": components, "submission": str(path), "rows": count,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    print(f"Preserved provisional {winner['id']} with {count:,} rows", flush=True)


def finish(args):
    verify_baseline(args.output)
    root = args.output / "final"
    frozen_path = root / "frozen.json"
    final_path = root / "selection.json"
    if final_path.exists():
        count, digest = replay(args)
        print(f"Previously frozen solution verified: {count:,} rows, {digest}")
        return
    quick_result = _read(root / "quick.json")
    contestants = [get_report(args.output, id_) for id_ in quick_result["experiments"]]
    if report_path(args.output, "E25").exists():
        homework_candidate = get_report(args.output, "E25")
        if homework_candidate["status"] == "completed":
            contestants.append(homework_candidate)
            comparison_path = root / "e25_comparison.json"
            if not comparison_path.exists():
                feature_dir = args.output / "features_fit"
                dev = load_part(feature_dir, "dev", ["bm25f"])
                baseline_scores = _dev_predictions(args.output, BASELINE, dev)
                new_scores = _dev_predictions(args.output, "E25", dev)
                atomic_json(comparison_path, paired_bootstrap(dev, baseline_scores, new_scores))
    winner = max(contestants, key=lambda model: model["dev_ndcg_at_10"])
    augmented = _read(root / "e25_prepare.json") if winner["id"] == "E25" else None
    feature_root = Path(augmented["feature_root"]) if augmented else args.output
    if frozen_path.exists():
        if _read(frozen_path)["winner"] != winner["id"]:
            raise ValueError("This output directory already locked a different finalist")
    else:
        atomic_json(frozen_path, {"winner": winner["id"], "dev_ndcg_at_10": winner["dev_ndcg_at_10"],
                                  "weights": _components(winner), "selection_split": "dev"})
    holdout_path = root / "holdout.json"
    if not holdout_path.exists():
        holdout = _features(feature_root, "holdout", winner["names"])
        scores = _predictions_for(args.output, winner, holdout)
        write_predictions(root / "holdout_predictions.parquet", holdout, scores)
        atomic_json(holdout_path, {"model": winner["id"], "ndcg_at_10": evaluate(holdout, scores),
                                   "queries": len(holdout.groups()), "scope": "fit",
                                   "previously_used_for_other_frozen_models": True})
    weights = _components(winner)
    if winner["id"] == BASELINE:
        components = [_refit(args, BASELINE, None)]
        path = args.output / BASELINE_SUBMISSION
    else:
        fit = combine([_features(feature_root, part, winner["names"], "full_train") for part in PARTS[:3]])
        expected = (14_543 + augmented["fit_queries_added"], 460_030 + augmented["fit_pairs_added"]) if augmented else (14_543, 460_030)
        if (len(fit.groups()), len(fit.qid)) != expected:
            raise ValueError("Missing full training queries or pairs")
        components = [_refit(args, id_, fit) for id_ in weights]
        del fit
        test = _features(feature_root, "test", winner["names"], "full_train")
        scores = {}
        for component in components:
            model = read_model(Path(component["model"]), component["algorithm"])
            scores[component["id"]] = predict(model, test.columns(component["names"]), component["algorithm"])
        path = args.output / "submission_final.csv"
        predictions = blend(test, scores, weights)
        save_submission(path, args.data, test, predictions)
        write_predictions(root / "test_predictions.parquet", test, predictions)
    count = submission.validate(path, args.data)
    final = {"winner": winner["id"], "dev_ndcg_at_10": winner["dev_ndcg_at_10"], "holdout": _read(holdout_path),
             "names": winner["names"], "weights": weights, "components": components, "submission": str(path),
             "rows": count, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
             "observed_kaggle_public_E23": .62338, "feature_root": str(feature_root)}
    atomic_json(final_path, final)
    _, digest = replay(args)
    print(f"Final {winner['id']} Dev={winner['dev_ndcg_at_10']:.8f} "
          f"Holdout={final['holdout']['ndcg_at_10']:.8f}: {path}, SHA256 {digest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Final VK MARCO experiments and model-based replay")
    parser.add_argument("stage", choices=("quick", "provisional", "finish", "replay", "analyze"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--models", type=Path, default=Path("models/final"))
    parser.add_argument("--submission", type=Path)
    args = parser.parse_args()
    if args.stage == "replay":
        print(replay(args, args.submission))
    elif args.stage == "analyze":
        from .final_analysis import analyze

        analyze(args.output, args.data)
    else:
        {"quick": quick, "provisional": provisional, "finish": finish}[args.stage](args)


if __name__ == "__main__":
    main()
