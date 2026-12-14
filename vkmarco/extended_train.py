import csv
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from . import submission
from .data_io import atomic_json
from .ltr_artifacts import compare, evaluate, get_report, prediction_scores, report_path, write_predictions
from .ltr_data import PARTS, RankingData, combine, load_part, verify_tables
from .ltr_search import paired_bootstrap
from .ltr_train import LIGHT_PARAMS, experiment, lightgbm, predict, read_model, save_model, train


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _dev_scores(args, report, dev):
    return prediction_scores(report_path(args.output, report["id"]).with_name("dev_predictions.parquet"), dev)


def _attach(data, path, names):
    table = pq.read_table(path, columns=["QueryId", "DocumentId", *names])
    if len(table) != len(data.qid) or not np.array_equal(data.qid, table["QueryId"].to_numpy()):
        raise ValueError(f"Query candidate alignment mismatch in {path}")
    did = np.fromiter((int(key[1:]) for key in table["DocumentId"].to_pylist()), np.int32, count=len(table))
    if not np.array_equal(data.did, did) or set(data.names) & set(names):
        raise ValueError(f"Document candidate alignment or feature name mismatch in {path}")
    x = np.empty((len(data.qid), len(data.names) + len(names)), dtype=np.float32)
    x[:, :len(data.names)] = data.x
    for position, name in enumerate(names, len(data.names)):
        x[:, position] = table[name].to_numpy()
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite extended features in {path}")
    return RankingData(x, data.names + tuple(names), data.qid, data.did, data.object_id, data.label)


def _dataset(output, part, features, scope):
    base = output / f"features_{scope}"
    names = _read(base / "schema.json")["features"]
    dataset = load_part(base, part, names, relative=True)
    extended = output / f"features_extended_{scope}"
    lexical_extra = [name for name in features if name in _read(extended / "schema.json")["features"]]
    if lexical_extra:
        dataset = _attach(dataset, extended / f"{part}.parquet", lexical_extra)
    domain_extra = tuple(name for name in features if name.startswith("domain_"))
    if domain_extra:
        dataset = _attach(dataset, output / f"features_domain_{scope}/{part}.parquet", domain_extra)
    return dataset


def _score(report):
    return report["dev_ndcg_at_10"]


def _cached_predictions(args, reference, candidate, dev, comparisons):
    base, scores = (_dev_scores(args, model, dev) for model in (reference, candidate))
    key = candidate["id"]
    if key in comparisons and comparisons[key]["reference"] != reference["id"]:
        key = f'{key}_vs_{reference["id"]}'
    comparisons[key] = {"reference": reference["id"], **paired_bootstrap(dev, base, scores)}
    atomic_json(args.output / "extended" / "bootstrap.json", comparisons)


def _passage_slices(args, dev, baseline, passage):
    """Keep whole query candidate sets intact when measuring long-document effects."""
    starts = np.r_[0, np.cumsum(dev.groups())]
    lengths = dev.x[:, dev.names.index("body_length")]
    median_by_query = np.array([np.median(lengths[left:right]) for left, right in zip(starts[:-1], starts[1:])])
    qid = dev.qid[starts[:-1]]
    base, candidate = (_dev_scores(args, report, dev) for report in (baseline, passage))
    out = {}
    for label, queries in (("median_body_le_512", qid[median_by_query <= 512]),
                           ("median_body_gt_512", qid[median_by_query > 512])):
        if not len(queries):
            continue
        rows = np.isin(dev.qid, queries)
        subset = dev.take(rows)
        out[label] = {"queries": len(queries), "baseline": evaluate(subset, base[rows]),
                      "passage": evaluate(subset, candidate[rows]),
                      **paired_bootstrap(subset, base[rows], candidate[rows])}
    atomic_json(args.output / "extended" / "passage_slices.json",
                {"reference": baseline["id"], "candidate": passage["id"], "rows": out})


def _refit(args, selected, new_features, suffix=""):
    root = args.output / "extended"
    output_path = args.output / f"submission_ltr_extended{suffix}.csv"
    manifest_path = root / f"final{suffix}.json"
    model_id = f'final_extended_{selected["id"]}'
    algorithm = selected["algorithm"]
    started = perf_counter()
    test = _dataset(args.output, "test", new_features, "full_train").columns(selected["names"])
    if manifest_path.exists():
        report = _read(manifest_path)
        if report["selected"] != selected["id"]:
            raise ValueError("An existing submission was produced by a different extended model")
        if output_path.exists():
            return report
        model = read_model(Path(report["model"]), algorithm)
    else:
        parts = [_dataset(args.output, part, new_features, "full_train").columns(selected["names"]) for part in PARTS[:3]]
        fit = combine(parts)
        del parts
        if len(fit.groups()) != 14543 or len(fit.qid) != 460030:
            raise ValueError("Final fit did not receive all permitted project training rows")
        count_key = "iterations" if algorithm == "catboost" else "n_estimators"
        params = {**selected["params"], count_key: selected["best_iteration"]}
        model, _, trees, seconds = train(algorithm, fit, None, params, selected["device"], fixed=True)
        model_path = save_model(model, model_id, algorithm, args.models)
        report = {"selected": selected["id"], "algorithm": algorithm, "model": str(model_path),
                  "training_queries": len(fit.groups()), "training_pairs": len(fit.qid),
                  "params": params, "trees": trees, "fit_seconds": seconds, "statistics_scope": "full_train",
                  "features": list(test.names), "submission": str(output_path)}
        del fit
        atomic_json(manifest_path, report)
    scores = predict(model, test, algorithm)
    if not output_path.exists():
        submission.write(output_path, args.data, test.object_id, scores)
    rows = submission.validate(output_path, args.data)
    write_predictions(root / f"test_predictions{suffix}.parquet", test, scores)
    atomic_json(root / f"export{suffix}.json", {"submission": str(output_path), "rows": rows, "seconds": perf_counter() - started})
    print(f"Extended submission ready: {output_path}, {rows:,} rows", flush=True)
    return report


def refine(args):
    """Increase only the tree budget of the best competitive run that hit its cap."""
    root = args.output / "extended"
    selection = _read(root / "selection.json")
    selected = selection["selected"]
    reference = get_report(args.output, selected)
    base = get_report(args.output, "E08.l2")
    eligible = []
    for identifier in selection["hypotheses"]:
        report = get_report(args.output, identifier)
        key = "iterations" if report["algorithm"] == "catboost" else "n_estimators"
        if (report["best_iteration"] >= .9 * report["params"][key] and report["fit_seconds"] <= 120
                and _score(report) >= _score(reference) - .003):
            eligible.append((report, key))
    if not eligible:
        print("E24 not needed: competitive models peaked well before the cap or were already slow", flush=True)
        return
    source, key = max(eligible, key=lambda pair: _score(pair[0]))
    names = [name for name in source["names"] if name not in base["names"]]
    fit, dev = (_dataset(args.output, part, names, "fit").columns(source["names"]) for part in ("fit", "dev"))
    params = {**source["params"], key: 1400}
    candidate = experiment("E24", "Extended ranker with higher tree cap",
                           "Dev достиг максимума у лимита деревьев. Меняется только предел итераций.",
                           source["algorithm"], fit, dev, params, source["device"], args.output, args.models,
                           feature_groups=f"same as {source['id']}")
    compare(args.output, candidate, reference)
    candidate_scores = _dev_scores(args, candidate, dev)
    comparisons = paired_bootstrap(dev, _dev_scores(args, reference, dev), candidate_scores)
    won = _score(candidate) > _score(reference)
    outcome = {"candidate": "E24", "source": source["id"], "initial": selected, "selected": "E24" if won else selected,
               "candidate_dev_ndcg_at_10": _score(candidate), "initial_dev_ndcg_at_10": _score(reference),
               "bootstrap": comparisons, "bootstrap_vs_source": paired_bootstrap(dev, _dev_scores(args, source, dev), candidate_scores)}
    if won:
        outcome["submission"] = _refit(args, candidate, names, suffix="_v2")["submission"]
        write_predictions(root / "dev_predictions_v2.parquet", dev, candidate_scores)
        _importance(root / "feature_importance_v2.csv", candidate)
    atomic_json(root / "refinement.json", outcome)


def domain_submission(args):
    """Export the domain-only improvement while the slower lexical pass is running."""
    root = args.output / "extended"
    base = get_report(args.output, "E08.l2")
    domain = get_report(args.output, "E22")
    if _score(domain) <= _score(base):
        raise ValueError("Domain-only approach did not improve Dev")
    path = args.output / "submission_ltr_domain.csv"
    if path.exists():
        submission.validate(path, args.data)
        return
    name = "final_domain_E22"
    new_features = [name for name in domain["names"] if name.startswith("domain_")]
    lexical = args.output / "features_full_train"
    original = _read(lexical / "schema.json")["features"]

    def dataset(part):
        return _attach(load_part(lexical, part, original, relative=True),
                       args.output / f"features_domain_full_train/{part}.parquet",
                       new_features).columns(domain["names"])

    fit = combine([dataset(part) for part in PARTS[:3]])
    test = dataset("test")
    if len(fit.groups()) != 14543 or len(fit.qid) != 460030:
        raise ValueError("Unexpected corpus size for domain-only refit")
    params = {**domain["params"], "iterations": domain["best_iteration"]}
    model, _, trees, seconds = train("catboost", fit, None, params, domain["device"], fixed=True)
    file = save_model(model, name, "catboost", args.models)
    submission.write(path, args.data, test.object_id, predict(model, test, "catboost"))
    dev = load_part(args.output / "features_fit", "dev", original)
    baseline = _dev_scores(args, base, dev)
    result = _dev_scores(args, domain, dev)
    atomic_json(root / "domain_final.json", {"reference": base["id"], "experiment": domain["id"],
                "dev_ndcg_at_10": _score(domain), "bootstrap": paired_bootstrap(dev, baseline, result),
                "queries": len(fit.groups()), "fit_seconds": seconds, "trees": trees,
                "submission": str(path), "model": str(file)})
    print(f"Domain submission ready: {path}, {submission.validate(path, args.data):,} rows", flush=True)


def _importance(path, report):
    model = read_model(Path(report["model"]), report["algorithm"])
    if report["algorithm"] == "catboost":
        method = "PredictionValuesChange"
        scores = model.get_feature_importance(type=method)
    else:
        method = "gain"
        scores = model.feature_importance(importance_type=method)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("model", "method", "feature", "importance"))
        for index in np.argsort(-scores):
            writer.writerow((report["id"], method, report["names"][index], float(scores[index])))
    temporary.replace(path)


def run(args):
    root = args.output / "extended"
    started = perf_counter()
    base = get_report(args.output, "E08.l2")
    manifest = _read(args.output / "features_extended_fit/schema.json")
    families = {name: tuple(columns) for name, columns in manifest["families"].items()}
    extra = tuple(manifest["features"])
    verify_tables(args.output / "features_fit", args.output / "query_split.csv")
    domain_path = args.output / "features_domain_fit/schema.json"
    domain = tuple(_read(domain_path)["features"]) if domain_path.exists() else ()
    fit, dev = (_dataset(args.output, part, extra + domain, "fit") for part in ("fit", "dev"))
    initial = tuple(base["names"])
    comparisons = {}

    def cat(exp_id, features, hypothesis, reference=base, *, fixed=False):
        names = initial + tuple(features)
        groups = []
        for key, columns in families.items():
            subset = set(columns) & set(features)
            if subset:
                groups.append(key if len(subset) == len(columns) else f"{key}.subset")
        if domain and set(domain).issubset(features):
            groups.append("domain_LOQO")
        params = dict(base["params"])
        if fixed:
            params["iterations"] = int(reference["best_iteration"])
        report = experiment(exp_id, "CatBoost extended", hypothesis, "catboost", fit.columns(names), dev.columns(names),
                            params, base["device"], args.output, args.models, fixed=fixed,
                            feature_groups="baseline + " + ",".join(groups))
        compare(args.output, report, reference)
        _cached_predictions(args, reference, report, dev, comparisons)
        return report

    hypotheses = {
        "E12": "Нормализация ё/е и Snowball повышает полноту совпадений при разных словоформах.",
        "E13": "Лучшие фрагменты и близость характеризуют релевантность длинного Body.",
        "E14": "Декодированные домен, путь и транслитерация URL добавляют сигнал.",
        "E15": "Косинусы и приблизительные совпадения добавляют сигнал к точным совпадениям.",
    }
    individual = {key: cat(key, columns, hypotheses[key]) for key, columns in families.items()}
    yo_only = cat("E12.yo", tuple(name for name in families["E12"] if name.startswith("yo_")),
                  "Нормализация ё/е сама по себе помогает точным совпадениям.")
    stem_only = cat("E12.stem", tuple(name for name in families["E12"] if name.startswith("stem_")),
                    "Русский Snowball помогает после нормализации ё/е.")
    fragment_only = cat("E13.fragment", tuple(name for name in families["E13"] if name.startswith("pos_passage_")),
                        "Скор лучшего окна добавляет сигнал к BM25 всей страницы, особенно для длинного Body.")
    _passage_slices(args, dev, base, fragment_only)
    all_features = cat("E19.all", extra, "Позиции, морфология, URL и сходство взаимно дополняют друг друга.")
    leaders = sorted(individual, key=lambda group: _score(individual[group]), reverse=True)[:2]
    top_two = tuple(name for group in leaders for name in families[group])
    reduced = cat("E19.top2", top_two, "Две лучшие одиночные группы могут обобщаться лучше полного набора.")
    candidates = [*individual.values(), yo_only, stem_only, fragment_only, all_features, reduced]
    if domain:
        domain_alone = cat("E22", domain, "Доменная статистика с исключением целого запроса даёт дополнительный сигнал.")
        anchor = max(candidates, key=_score)
        domain_combined = cat("E23", tuple(name for name in anchor["names"] if name in extra) + domain,
                              "Доменный prior дополняет лучшие новые лексические признаки.", anchor)
        _cached_predictions(args, domain_alone, domain_combined, dev, comparisons)
        candidates.extend([domain_alone, domain_combined])
    anchor = max(candidates, key=_score)
    try:
        print(f"Extended LightGBM {lightgbm().__version__}", flush=True)
        light = experiment("E20", "LightGBM extended", "LambdaRank сравнивается с CatBoost на тех же расширенных колонках.",
                           "lightgbm", fit.columns(anchor["names"]), dev.columns(anchor["names"]), LIGHT_PARAMS,
                           "CPU", args.output, args.models, feature_groups=f"same as {anchor['id']}")
        compare(args.output, light, anchor)
        _cached_predictions(args, anchor, light, dev, comparisons)
        candidates.append(light)
    except (ImportError, OSError) as exc:
        from .ltr_artifacts import log_record

        log_record(args.output, {"id": "E20", "approach": "LightGBM extended", "status": "skipped",
                                  "hypothesis": "Альтернативный LTR на расширенных признаках.", "conclusion": str(exc)})
    winner = max([base, *candidates], key=_score)
    selection = root / "selection.json"
    result = {"selected": winner["id"], "dev_ndcg_at_10": _score(winner),
              "improvement": _score(winner) - _score(base), "reference": base["id"],
              "hypotheses": {report["id"]: _score(report) for report in candidates},
              "seconds_until_selection": perf_counter() - started}
    if selection.exists() and _read(selection)["selected"] != winner["id"]:
        raise FileExistsError("Different extended winner already recorded")
    if not selection.exists():
        atomic_json(selection, result)
    print(f"Extended winner {winner['id']} Dev={_score(winner):.8f}", flush=True)
    if winner["id"] != base["id"]:
        selected_features = [name for name in winner["names"] if name not in initial]
        _refit(args, winner, selected_features)
        _cached_predictions(args, base, winner, dev, comparisons)
        write_predictions(root / "dev_predictions.parquet", dev, _dev_scores(args, winner, dev))
    _importance(root / "feature_importance.csv", winner)
    gc.collect()
    ablation = []
    for group, names in families.items():
        removed = set(names)
        result = cat(f"E21.{group.lower()}", tuple(name for name in extra if name not in removed),
                     "Исключение новой группы из полного набора измеряет её вклад при фиксированном бюджете.",
                     all_features, fixed=True)
        ablation.append({"family": group, "removed": len(removed), "ndcg_at_10": _score(result),
                         "seconds": result["fit_seconds"], **comparisons[result["id"]]})
        atomic_json(root / "ablation.json", {"reference": all_features["id"],
                                            "reference_ndcg_at_10": _score(all_features), "rows": ablation})
