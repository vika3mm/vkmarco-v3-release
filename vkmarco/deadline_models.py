"""Fit complementary ranking and pointwise models on the existing feature tables."""
import argparse
import gc
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor, Pool

from .data_io import atomic_json
from .final_stage import _features
from .ltr_artifacts import evaluate, get_report, log_record, report_path, write_predictions
from .ltr_data import sample_queries
from .ltr_train import predict, read_model, train


OUTPUT = Path("results")
ARTIFACTS = OUTPUT / "deadline"
MODELS = Path("models/deadline")
DEADLINE = datetime(2026, 12, 6, 23, 50, tzinfo=timezone(timedelta(hours=3)))
GAINS = np.array([0, 1, 3, 7], dtype=np.float64)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def seconds_left():
    return (DEADLINE - datetime.now(DEADLINE.tzinfo)).total_seconds()


def load_features(part, feature_set="base", scope="fit", *, output=OUTPUT, names=None):
    if names is None:
        names = get_report(output, "E23")["names"]
    data = _features(output, part, names, scope)
    if feature_set != "base":
        from .deadline_features import augment

        return augment(data, feature_set, scope)
    return data


def fit_model(algorithm, fit, dev, params, device, patience=60):
    if dev is not None and fit.names != dev.names:
        raise ValueError("Training and validation feature orders disagree")
    if algorithm in ("catboost", "lightgbm"):
        return train(algorithm, fit, dev, params, device)[:3]
    if algorithm == "xgboost":
        from xgboost import XGBRanker

        early = {} if dev is None else {"early_stopping_rounds": patience}
        model = XGBRanker(**params, **early, device=device.lower())
        validation = {} if dev is None else {"eval_set": [(dev.x, dev.label)], "eval_qid": [dev.qid]}
        model.fit(fit.x, fit.label, qid=fit.qid, verbose=False, **validation)
        trees = params["n_estimators"] if dev is None else model.best_iteration + 1
        return model, {} if dev is None else model.evals_result(), trees
    classifier = algorithm == "classifier"
    estimator = CatBoostClassifier if classifier else CatBoostRegressor
    model = estimator(**params, task_type=device, allow_writing_files=False, verbose=False)

    def pool(data):
        label = GAINS[data.label] if algorithm == "reg_gain" else data.label
        return Pool(data.x, label=label, feature_names=list(data.names))

    validation = {} if dev is None else {"eval_set": pool(dev), "early_stopping_rounds": patience,
                                         "use_best_model": True}
    model.fit(pool(fit), **validation)
    return model, model.get_evals_result(), model.tree_count_


def score_model(model, data, algorithm, trees):
    if algorithm in ("catboost", "lightgbm"):
        return predict(model, data, algorithm)
    if algorithm == "xgboost":
        model.get_booster().set_param({"device": "cpu"})
        return model.predict(data.x, iteration_range=(0, trees))
    if algorithm == "classifier":
        return model.predict_proba(data.x, thread_count=6) @ GAINS[np.asarray(model.classes_, dtype=int)]
    return model.predict(data.x, thread_count=6)


def restore_model(path, algorithm):
    if algorithm in ("catboost", "lightgbm"):
        return read_model(path, algorithm)
    if algorithm == "xgboost":
        from xgboost import XGBRanker

        model = XGBRanker(n_jobs=6, device="cpu")
    else:
        model = CatBoostClassifier() if algorithm == "classifier" else CatBoostRegressor()
    model.load_model(str(path))
    return model


def persist_model(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_name(path.stem + ".tmp" + path.suffix)
    model.save_model(str(temp))
    temp.rename(path)


def run_model(identifier, algorithm, fit, dev, params, device, feature_set="base", pilot=None):
    report_file = report_path(OUTPUT, identifier)
    if report_file.exists():
        return get_report(OUTPUT, identifier)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report = {"id": identifier, "approach": f"{algorithm} · {params.get('loss_function', feature_set)}",
              "hypothesis": "Дополняющий обучаемый скор на фиксированном Dev.", "algorithm": algorithm,
              "status": "failed", "names": list(fit.names), "params": params, "device": device,
              "feature_set": feature_set, "feature_groups": feature_set}
    started = perf_counter()
    try:
        if pilot is not None:
            key = "n_estimators" if algorithm == "xgboost" else "iterations"
            sampled_fit, sampled_dev = pilot
            probe = perf_counter()
            model, _, trees = fit_model(algorithm, sampled_fit, sampled_dev, {**params, key: 12}, device)
            report["pilot"] = {"seconds": perf_counter() - probe, "trees": trees, "fit_queries": len(sampled_fit.groups()),
                               "dev_queries": len(sampled_dev.groups())}
            del model
            if report["pilot"]["seconds"] > 11 or seconds_left() < 130:
                report.update(status="deferred", conclusion="Остановка после пилота по доступному времени.")
                report["seconds"] = perf_counter() - started
                log_record(OUTPUT, report)
                return report
        print(f"Starting {identifier} {device} {params}", flush=True)
        moment = perf_counter()
        model, history, trees = fit_model(algorithm, fit, dev, params, device)
        fit_seconds = perf_counter() - moment
        scores = score_model(model, dev, algorithm, trees)
        suffix = ".ubj" if algorithm == "xgboost" else ".cbm"
        dest = MODELS / f"{identifier}{suffix}"
        persist_model(model, dest)
        write_predictions(report_file.with_name("dev_predictions.parquet"), dev, scores)
        atomic_json(report_file.with_name("history.json"), history)
        report.update(status="completed", dev_ndcg_at_10=evaluate(dev, scores), best_iteration=int(trees),
                      fit_seconds=fit_seconds, model=str(dest), conclusion="Общий nDCG@10 на полном Dev.")
        del model
    except Exception as error:
        report["conclusion"] = f"{type(error).__name__}: {error}"
    report["seconds"] = perf_counter() - started
    log_record(OUTPUT, report)
    gc.collect()
    return report


def run_models():
    base = get_report(OUTPUT, "E23")["params"]
    fit, dev = (load_features(part) for part in ("fit", "dev"))
    if (len(fit.groups()), len(dev.groups()), len(fit.names)) != (10179, 2182, 165):
        raise ValueError("Unexpected split or feature count")
    pilot = sample_queries(fit, 550, 42), sample_queries(dev, 150, 42)
    xgb = dict(objective="rank:ndcg", eval_metric="ndcg@10-", tree_method="hist", n_estimators=650,
               learning_rate=.055, max_depth=6, min_child_weight=5, reg_lambda=8, random_state=42, n_jobs=6,
               lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=13, max_bin=128)
    point = {key: value for key, value in base.items() if key != "loss_function"}
    point.update(iterations=650, depth=7, learning_rate=.08)
    trials = [
        ("E34.seed101", "catboost", {**base, "random_seed": 101}, "GPU", False, 70),
        ("E34.depth6", "catboost", {**base, "random_seed": 17, "depth": 6, "iterations": 1100}, "GPU", False, 70),
        ("E29", "xgboost", xgb, "CUDA", True, 130),
        ("E30.label", "reg_label", {**point, "loss_function": "RMSE"}, "GPU", False, 80),
        ("E30.gain", "reg_gain", {**point, "loss_function": "RMSE"}, "GPU", False, 80),
        ("E31.soft", "catboost", {**base, "loss_function": "QuerySoftMax"}, "GPU", True, 125),
        ("E30.class", "classifier", {**point, "loss_function": "MultiClass"}, "GPU", False, 95),
        ("E34.depth7", "catboost", {**base, "random_seed": 2026, "depth": 7, "iterations": 1000}, "GPU", False, 70),
        ("E31.lambda", "catboost", {**base, "depth": 5, "iterations": 260,
                                    "loss_function": "LambdaMart:metric=NDCG;top=10;type=Exp"}, "CPU", True, 230),
        ("E31.ndcg", "catboost", {**base, "depth": 5, "iterations": 260,
                                   "loss_function": "YetiRank:mode=NDCG;top=10"}, "CPU", True, 230),
    ]
    for identifier, algorithm, params, device, probe, reserve in trials:
        if seconds_left() < reserve:
            continue
        result = run_model(identifier, algorithm, fit, dev, params, device, pilot=pilot if probe else None)
        if identifier == "E29" and result["status"] == "failed" and seconds_left() > 250:
            run_model("E29.cpu", algorithm, fit, dev, {**params, "n_estimators": 350}, "CPU", pilot=pilot)
    if seconds_left() > 180:
        del fit, dev
        for identifier, feature_set in (("E32", "domain"), ("E33", "relative")):
            if seconds_left() < 135:
                break
            fit, dev = (load_features(part, feature_set) for part in ("fit", "dev"))
            run_model(identifier, "catboost", fit, dev, base, "GPU", feature_set=feature_set)
            del fit, dev


def refine_models():
    base = get_report(OUTPUT, "E23")["params"]
    fit, dev = (load_features(part) for part in ("fit", "dev"))
    for identifier, params, names in (
        ("E34.depth9", {**base, "random_seed": 113, "depth": 9, "learning_rate": .065,
                        "l2_leaf_reg": 12, "iterations": 1100}, fit.names),
        ("E35.nodomain", {**base, "random_seed": 107, "learning_rate": .075, "iterations": 1100},
         get_report(OUTPUT, "E19.all")["names"]),
        ("E34.seed211", {**base, "random_seed": 211, "learning_rate": .065, "iterations": 1100}, fit.names),
        ("E31.soft2", {**base, "loss_function": "QuerySoftMax", "random_seed": 131, "depth": 9,
                        "learning_rate": .06, "iterations": 950}, fit.names),
        ("E34.depth10", {**base, "random_seed": 173, "depth": 10, "learning_rate": .065,
                         "l2_leaf_reg": 16, "iterations": 800}, fit.names),
    ):
        if seconds_left() < (180 if params["depth"] >= 9 else 100):
            break
        run_model(identifier, "catboost", fit.columns(names), dev.columns(names), params, "GPU")
    if report_path(OUTPUT, "E29").exists() and get_report(OUTPUT, "E29")["status"] == "completed" and seconds_left() > 130:
        xgb = get_report(OUTPUT, "E29")["params"]
        run_model("E29.deep", "xgboost", fit, dev, {**xgb, "max_depth": 8, "learning_rate": .04,
                   "n_estimators": 950, "min_child_weight": 9}, "CUDA")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=("run", "refine"), default="run")
    (run_models if parser.parse_args().stage == "run" else refine_models)()
