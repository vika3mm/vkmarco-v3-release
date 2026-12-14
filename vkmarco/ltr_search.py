import csv
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from catboost import CatBoostError

from . import submission
from .data_io import atomic_json, versioned_cache
from .experiments import write_features
from .ltr_artifacts import compare, evaluate, get_report, log_record, prediction_scores, report_path, write_predictions
from .ltr_data import PARTS, RELATIVE_SUFFIXES, combine, load_part, verify_tables
from .ltr_train import (CAT_PARAMS, LIGHT_PARAMS, experiment, exported_scores, lightgbm,
                        predict, read_model, save_model, train)
from .metrics import ndcg_by_query, normalize_by_query


def paired_bootstrap(data, base, candidate, samples=3000):
    baseline = ndcg_by_query(data.qid, data.label, base, data.did)
    test = ndcg_by_query(data.qid, data.label, candidate, data.did)
    differences = test - baseline
    random = np.random.default_rng(42)
    draws = []
    for start in range(0, samples, 128):
        indexes = random.integers(len(differences), size=(min(128, samples - start), len(differences)))
        draws.extend(differences[indexes].mean(axis=1))
    low, high = np.quantile(draws, (0.025, 0.975))
    return {"delta": float(differences.mean()), "low": float(low), "high": float(high), "samples": samples}


def _dev_scores(args, report, dev):
    return prediction_scores(report_path(args.output, report["id"]).with_name("dev_predictions.parquet"), dev)


def _fixed_params(report):
    key = "iterations" if report["algorithm"] == "catboost" else "n_estimators"
    return {**report["params"], key: report["best_iteration"]}


def _ensemble(data, cat_scores, light_scores, weight):
    return weight * normalize_by_query(cat_scores, data.qid) + (1 - weight) * normalize_by_query(light_scores, data.qid)


def _score_trials(args, dev, cat, light):
    started = perf_counter()
    cat_scores, light_scores = (_dev_scores(args, model, dev) for model in (cat, light))
    trials = []
    for weight in (0.25, 0.5, 0.75):
        step = perf_counter()
        identifier = f"E10.{int(weight * 100):02d}"
        scores = _ensemble(dev, cat_scores, light_scores, weight)
        path = report_path(args.output, identifier)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_predictions(path.with_name("dev_predictions.parquet"), dev, scores)
        score = evaluate(dev, scores)
        report = {"id": identifier, "approach": "CatBoost + LightGBM", "algorithm": "ensemble",
                  "hypothesis": "Нормированное смешивание дополняет сигналы двух моделей.",
                  "params": {"cat_weight": weight, "cat": cat["id"], "light": light["id"]},
                  "device": "CPU", "names": cat["names"], "dev_ndcg_at_10": score, "status": "completed",
                  "feature_groups": "query z-score of both predictions",
                  "seconds": perf_counter() - step, "conclusion": "Вес проверен на Dev."}
        log_record(args.output, report)
        trials.append(report)
    best = max(trials, key=_quality)
    best_scores = _dev_scores(args, best, dev)
    comparator = max((cat, light), key=_quality)
    interval = paired_bootstrap(dev, _dev_scores(args, comparator, dev), best_scores)
    report = {**best, "id": "E10", "seconds": perf_counter() - started, "bootstrap_vs_best_single": interval,
              "conclusion": f'Сравнение с {comparator["id"]}: дельта {interval["delta"]:+.6f}.'}
    path = report_path(args.output, "E10")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_predictions(path.with_name("dev_predictions.parquet"), dev, best_scores)
    log_record(args.output, report)
    return report


def _quality(report):
    return report["dev_ndcg_at_10"]


def search(args, names):
    start = perf_counter()
    first = get_report(args.output, "E05")
    hardware = args.output / "ltr" / "hardware_full.json"
    chosen_hardware = json.loads(hardware.read_text(encoding="utf-8"))["device"] if hardware.exists() else first["device"]
    fit_plain = load_part(args.features, "fit", names)
    dev_plain = load_part(args.features, "dev", names)
    from .ltr_data import add_relative

    fit = add_relative(fit_plain)
    dev = add_relative(dev_plain)
    del fit_plain, dev_plain

    def cat(identifier, params, names_subset, hypothesis, reference):
        report = experiment(identifier, "CatBoostRanker", hypothesis, "catboost", fit.columns(names_subset),
                            dev.columns(names_subset), params, chosen_hardware, args.output, args.models)
        compare(args.output, report, reference)
        return report

    base = first
    if first["device"] != chosen_hardware:
        base = cat("E05.gpu", CAT_PARAMS, names, "Контроль E05 на выбранном устройстве для сравнения с E06.", first)
    extended = cat("E06", CAT_PARAMS, fit.names, "Относительные признаки внутри запроса улучшают E05.", base)
    base_compare = paired_bootstrap(dev, _dev_scores(args, base, dev), _dev_scores(args, extended, dev))
    base_compare["reference"] = base["id"]
    atomic_json(args.output / "ltr" / "e06_vs_e05_bootstrap.json", base_compare)
    anchor = max((base, extended), key=_quality)
    chosen_names = anchor["names"]
    depth_models = [anchor]
    for depth in (4, 8):
        depth_models.append(cat(f"E07.d{depth}", {**anchor["params"], "depth": depth}, chosen_names,
                                "Глубина деревьев меняет качество при неизменных признаках и остальных параметрах.",
                                anchor))
    depth_winner = max(depth_models, key=_quality)
    rate_models = [depth_winner]
    for rate in (0.1, 0.03):
        identifier = f"E08.lr{int(rate * 100):02d}"
        rate_models.append(cat(identifier, {**depth_winner["params"], "learning_rate": rate}, chosen_names,
                               "Шаг обучения влияет на максимум Dev при прежней глубине.", depth_winner))
    rate_winner = max(rate_models, key=_quality)
    regularized = cat("E08.l2", {**rate_winner["params"], "l2_leaf_reg": 10}, chosen_names,
                      "Усиление регуляризации меняет качество при фиксированных глубине и шаге.", rate_winner)
    cat_candidates = [first, base, extended, *depth_models[1:], *rate_models[1:], regularized]
    best_cat = max(cat_candidates, key=_quality)
    comparisons = [(base, extended)]
    if chosen_hardware == "GPU" and extended["fit_seconds"] <= 120:
        params = {**best_cat["params"], "loss_function": "PairLogit:max_pairs=100"}
        try:
            alternate = cat("E08.loss", params, best_cat["names"],
                            "Парная логистическая функция может улучшить Dev по сравнению с YetiRank.", best_cat)
            winner = max((best_cat, alternate), key=_quality)
            comparisons.append((alternate if winner is best_cat else best_cat, winner))
            best_cat = winner
        except CatBoostError:
            print("Optional PairLogit trial failed. See its recorded experiment report.", flush=True)
    else:
        log_record(args.output, {"id": "E08.loss", "approach": "CatBoost PairLogit",
                   "hypothesis": "Другая функция потерь может улучшить качество на Dev.",
                   "status": "skipped", "conclusion": "Время зарезервировано для E09, E11 и финального обучения."})
    best_light, blend = None, None
    try:
        version = lightgbm().__version__
        print(f"LightGBM {version}", flush=True)
        best_light = experiment("E09", "LightGBM LambdaRank",
                                "LambdaRank улучшает качество при том же наборе признаков.",
                                "lightgbm", fit.columns(best_cat["names"]), dev.columns(best_cat["names"]),
                                LIGHT_PARAMS, "CPU", args.output, args.models)
        compare(args.output, best_light, best_cat)
    except (ImportError, OSError) as error:
        log_record(args.output, {"id": "E09", "approach": "LightGBM LambdaRank", "params": LIGHT_PARAMS,
                   "hypothesis": "Альтернативный LTR-алгоритм на том же наборе признаков.",
                   "status": "skipped", "conclusion": f"{type(error).__name__}: {error}"})
    if best_light is not None:
        blend = _score_trials(args, dev, best_cat, best_light)
        comparisons.extend(((best_light, best_cat), (best_cat, blend)))
    else:
        log_record(args.output, {"id": "E10", "approach": "CatBoost + LightGBM",
                   "hypothesis": "Смешивание дополняет сигналы двух моделей.",
                   "status": "skipped", "conclusion": "Для ансамбля нужны предсказания E09."})
    contenders = [report for report in (best_cat, best_light, blend) if report is not None]
    best = max(contenders, key=_quality)
    if first["id"] != best_cat["id"]:
        comparisons.append((first, best_cat))
    intervals = {}
    for reference, candidate in comparisons:
        key = f'{candidate["id"]}_minus_{reference["id"]}'
        intervals[key] = paired_bootstrap(dev, _dev_scores(args, reference, dev), _dev_scores(args, candidate, dev))
    atomic_json(args.output / "ltr" / "pairwise_bootstrap.json", intervals)
    summary = {"selected": best["id"], "catboost": best_cat["id"],
               "lightgbm": best_light["id"] if best_light else None, "ensemble": blend["id"] if blend else None,
               "dev_ndcg_at_10": _quality(best), "seconds_before_ablation": perf_counter() - start}
    atomic_json(args.output / "ltr" / "selection.json", summary)
    print(f"Frozen Dev winner: {best['id']}, {_quality(best):.8f}", flush=True)
    run_ablation(args, best, fit, dev)


def _base_name(name):
    for suffix in RELATIVE_SUFFIXES:
        if name.endswith(suffix):
            return name[:-len(suffix)]
    return name


def _ablation_groups(names):
    return {
        "bm25": [name for name in names if _base_name(name) in ("bm25_title", "bm25_body", "bm25f")],
        "title": [name for name in names if _base_name(name).startswith("title_")],
        "coverage": [name for name in names if _base_name(name).endswith(("_coverage", "_matches"))],
        "url": [name for name in names if _base_name(name).startswith("url_")],
        "relative": [name for name in names if _base_name(name) != name],
    }


def _components(args, report):
    if report["algorithm"] != "ensemble":
        return [report]
    return [get_report(args.output, report["params"][name]) for name in ("cat", "light")]


def _predict_components(args, report, part):
    models = _components(args, report)
    scores = [exported_scores(model, part) for model in models]
    if len(scores) == 1:
        return scores[0]
    return _ensemble(part, *scores, report["params"]["cat_weight"])


def run_ablation(args, best, fit, dev):
    selected_names = best["names"]
    groups = _ablation_groups(selected_names)
    components = _components(args, best)
    baseline = _dev_scores(args, best, dev)
    rows = []
    for group, removed in groups.items():
        if not removed:
            continue
        started = perf_counter()
        kept = tuple(name for name in selected_names if name not in removed)
        reports = []
        for component in components:
            algorithm = component["algorithm"]
            suffix = "" if len(components) == 1 else f".{algorithm}"
            report = experiment(f"E11.{group}{suffix}", f"Ablation {group} ({algorithm})",
                                "Повторное обучение измеряет вклад удалённой группы.",
                                algorithm, fit.columns(kept), dev.columns(kept), _fixed_params(component),
                                component["device"], args.output, args.models, fixed=True,
                                feature_groups=f"drop:{group}", conclusion="Бюджет деревьев зафиксирован как у опорной модели.")
            compare(args.output, report, component)
            reports.append(report)
        predicted = [_dev_scores(args, report, dev) for report in reports]
        scores = predicted[0] if len(predicted) == 1 else _ensemble(dev, *predicted, best["params"]["cat_weight"])
        quality = evaluate(dev, scores)
        interval = paired_bootstrap(dev, baseline, scores)
        if len(reports) > 1:
            record = {"id": f"E11.{group}", "approach": f"Ablation {group} (ensemble)", "algorithm": "ensemble",
                      "hypothesis": "Вклад группы признаков в готовый ансамбль.",
                      "params": {"cat": reports[0]["id"], "light": reports[1]["id"], "cat_weight": best["params"]["cat_weight"]},
                      "status": "completed", "feature_groups": f"drop:{group}", "names": list(kept),
                      "dev_ndcg_at_10": quality, "seconds": perf_counter() - started,
                      "conclusion": f'Дельта к исходному ансамблю на Dev {interval["delta"]:+.6f}.'}
            dest = report_path(args.output, record["id"])
            dest.parent.mkdir(parents=True, exist_ok=True)
            write_predictions(dest.with_name("dev_predictions.parquet"), dev, scores)
            log_record(args.output, record)
        rows.append({"group": group, "removed": removed, "dev_ndcg_at_10": quality,
                     "seconds": perf_counter() - started, **interval})
        atomic_json(args.output / "ltr" / "ablation.json",
                    {"reference": best["id"], "reference_dev_ndcg_at_10": _quality(best), "rows": rows})
    save_importance(args, components)


def save_importance(args, reports):
    path = args.output / "ltr" / "feature_importance.csv"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("model", "algorithm", "method", "feature", "importance"))
        for report in reports:
            algorithm = report["algorithm"]
            model = read_model(Path(report["model"]), algorithm)
            if algorithm == "catboost":
                method = "PredictionValuesChange"
                importance = model.get_feature_importance(type=method)
            else:
                method = "gain"
                importance = model.feature_importance(importance_type=method)
            for idx in np.argsort(-importance):
                writer.writerow((report["id"], algorithm, method, report["names"][idx], float(importance[idx])))
    temporary.replace(path)


def save_submission(path, data, test, scores):
    if not path.exists():
        submission.write(path, data, test.object_id, scores)
    size = submission.validate(path, data)
    saved = {}
    with path.open(newline="", encoding="utf-8") as file:
        saved = {int(row["ObjectId"]): float(row["Score"]) for row in csv.DictReader(file)}
    if not np.array_equal(np.fromiter((saved[key] for key in test.object_id), np.float64), scores):
        raise ValueError(f"Existing scores differ from the frozen model: {path}")
    print(f"{path}: {size:,} verified rows", flush=True)


def _refit(args, report, fit, test):
    identifier = f'final_{report["id"]}'
    report_file = args.output / "ltr" / f"{identifier}.json"
    algorithm = report["algorithm"]
    selected_fit, selected_test = (data.columns(report["names"]) for data in (fit, test))
    if report_file.exists():
        final = json.loads(report_file.read_text(encoding="utf-8"))
        resumed = read_model(Path(final["model"]), algorithm)
        return predict(resumed, selected_test, algorithm), final
    params = _fixed_params(report)
    model, _, trees, seconds = train(algorithm, selected_fit, None, params, report["device"], fixed=True)
    dest = save_model(model, identifier, algorithm, args.models)
    scores = predict(model, selected_test, algorithm)
    final = {"id": identifier, "source": report["id"], "names": report["names"], "device": report["device"],
             "model": str(dest), "algorithm": algorithm, "params": params, "trees": trees,
             "fit_seconds": seconds, "statistics_scope": "full_train", "queries": len(fit.groups())}
    atomic_json(report_file, final)
    del model
    gc.collect()
    return scores, final


def finalize(args, names):
    start = perf_counter()
    root = args.output / "ltr"
    selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    best = get_report(args.output, selection["selected"])
    holdout_path = root / "holdout.json"
    if not holdout_path.exists():
        holdout = load_part(args.features, "holdout", names, relative=any(name.endswith("_q_z") for name in best["names"]))
        score = _predict_components(args, best, holdout)
        holdout_result = {"experiment_id": best["id"], "queries": len(holdout.groups()),
                          "ndcg_at_10": evaluate(holdout, score), "statistics_scope": "fit"}
        write_predictions(root / "holdout_predictions.parquet", holdout, score)
        atomic_json(holdout_path, holdout_result)
        print(f"Independent Holdout {best['id']}: {holdout_result['ndcg_at_10']:.8f}", flush=True)
        del holdout
    holdout_result = json.loads(holdout_path.read_text(encoding="utf-8"))
    if holdout_result["experiment_id"] != best["id"]:
        raise ValueError("This output directory already contains a Holdout result for a different configuration")
    full_path = args.output / "features_full_train"
    if not all((full_path / f"{part}.parquet").exists() for part in PARTS) or not (full_path / "schema.json").exists():
        write_features(versioned_cache(args.data, args.cache), args.output, "full_train")
    full_schema = json.loads((full_path / "schema.json").read_text(encoding="utf-8"))
    if full_schema["statistics_scope"] != "full_train" or verify_tables(full_path, args.output / "query_split.csv") != names:
        raise ValueError("Full-train schema or statistics scope mismatch")
    candidates = [get_report(args.output, selection[key]) for key in ("catboost", "lightgbm") if selection[key]]
    need_relative = any(name.endswith("_q_z") for model in candidates for name in model["names"])
    all_fit = combine([load_part(full_path, part, names, relative=need_relative) for part in PARTS[:3]])
    test = load_part(full_path, "test", names, relative=need_relative)
    if len(all_fit.groups()) != 14543:
        raise ValueError("Final training must include all 14,543 labeled queries")
    finals = {}
    scores_by_algorithm = {}
    files = []
    for report in candidates:
        algorithm = report["algorithm"]
        score, final = _refit(args, report, all_fit, test)
        scores_by_algorithm[algorithm], finals[algorithm] = score, final
        path = args.output / f"submission_{algorithm}_best.csv"
        save_submission(path, args.data, test, score)
        files.append(str(path))
    if selection["ensemble"]:
        ensemble = get_report(args.output, selection["ensemble"])
        score = _ensemble(test, scores_by_algorithm["catboost"], scores_by_algorithm["lightgbm"],
                          ensemble["params"]["cat_weight"])
        scores_by_algorithm["ensemble"] = score
        path = args.output / "submission_ensemble.csv"
        save_submission(path, args.data, test, score)
        files.append(str(path))
    path = args.output / "submission_ltr_best.csv"
    save_submission(path, args.data, test, scores_by_algorithm[best["algorithm"]])
    files.append(str(path))
    final_report = root / "final.json"
    if not final_report.exists():
        atomic_json(final_report, {"selected": best["id"], "dev_ndcg_at_10": _quality(best),
                    "holdout": holdout_result, "models": finals, "submissions": files,
                    "seconds": perf_counter() - start})
