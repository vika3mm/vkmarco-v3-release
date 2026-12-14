import gc
import sys
from time import perf_counter

import numpy as np
from catboost import CatBoostRanker, Pool

from . import submission
from .data_io import atomic_json
from .ltr_artifacts import evaluate, get_report, log_record, report_path, write_predictions
from .ltr_data import load_part


THREADS = 6
SEED = 42
CAT_PARAMS = {"loss_function": "YetiRank", "depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 3,
              "iterations": 800, "random_seed": SEED, "border_count": 64,
              "boosting_type": "Plain", "thread_count": THREADS}
LIGHT_PARAMS = {"objective": "lambdarank", "label_gain": [0, 1, 3, 7], "learning_rate": 0.05,
                "num_leaves": 31, "n_estimators": 800, "lambdarank_truncation_level": 13,
                "random_state": SEED, "n_jobs": THREADS, "verbosity": -1, "force_col_wise": True}
CAT_METRIC = "NDCG:top=10;type=Exp"
PATIENCE = 75


def lightgbm():
    from pathlib import Path

    dependencies = Path(".deps/lightgbm_local").resolve()
    if dependencies.is_dir() and str(dependencies) not in sys.path:
        sys.path.insert(0, str(dependencies))
    import lightgbm as module

    if not getattr(module, "__version__", None):
        raise ImportError("LightGBM package files are unavailable to this Python process")
    return module


def train(algorithm, fit, dev, parameters, device="CPU", fixed=False):
    if dev is not None and fit.names != dev.names:
        raise ValueError("Fit and Dev have different feature schemas")
    started = perf_counter()
    if algorithm == "catboost":
        model = CatBoostRanker(**parameters, task_type=device, eval_metric=CAT_METRIC,
                              allow_writing_files=False, verbose=50)
        fit_pool = Pool(fit.x, label=fit.label, group_id=fit.qid, feature_names=list(fit.names))
        dev_pool = None if dev is None else Pool(dev.x, label=dev.label, group_id=dev.qid, feature_names=list(dev.names))
        if dev is None:
            model.fit(fit_pool)
        elif fixed:
            model.fit(fit_pool, eval_set=dev_pool, use_best_model=False)
        else:
            model.fit(fit_pool, eval_set=dev_pool, use_best_model=True, early_stopping_rounds=PATIENCE)
        history = model.get_evals_result()
        trees = int(model.tree_count_)
    elif algorithm == "lightgbm":
        lgb = lightgbm()
        model = lgb.LGBMRanker(**parameters)
        history = {}
        callbacks = [lgb.record_evaluation(history), lgb.log_evaluation(50)]
        if dev is not None and not fixed:
            callbacks.append(lgb.early_stopping(PATIENCE, first_metric_only=True, verbose=False))
        kwargs = {} if dev is None else {
            "eval_set": [(dev.x, dev.label)], "eval_group": [dev.groups()], "eval_at": (10,),
        }
        model.fit(fit.x, fit.label, group=fit.groups(), feature_name=list(fit.names), callbacks=callbacks, **kwargs)
        trees = int(model.booster_.current_iteration())
    else:
        raise ValueError(f"Unknown algorithm {algorithm}")
    return model, history, trees, perf_counter() - started


def predict(model, data, algorithm):
    if algorithm == "catboost":
        return model.predict(data.x, thread_count=THREADS)
    if hasattr(model, "booster_"):
        model = model.booster_
    return model.predict(data.x, num_threads=THREADS)


def save_model(model, identifier, algorithm, models):
    models.mkdir(parents=True, exist_ok=True)
    suffix = "cbm" if algorithm == "catboost" else "txt"
    path = models / f"{identifier}.{suffix}"
    temp = path.with_suffix(".tmp")
    if algorithm == "catboost":
        model.save_model(str(temp), format="cbm")
    else:
        model.booster_.save_model(str(temp))
    temp.replace(path)
    return path


def read_model(path, algorithm):
    if algorithm == "catboost":
        model = CatBoostRanker()
        model.load_model(str(path))
        return model
    return lightgbm().Booster(model_file=str(path))


def experiment(identifier, approach, hypothesis, algorithm, fit, dev, params, device, output, models,
               *, fixed=False, conclusion="", feature_groups=None):
    path = report_path(output, identifier)
    if path.exists():
        cached = get_report(output, identifier)
        if cached["status"] == "completed":
            if (cached["params"] != params or tuple(cached["names"]) != fit.names
                    or cached["device"] != device or cached["algorithm"] != algorithm
                    or cached["fixed_iterations"] != fixed):
                raise ValueError(f"Configuration changed for completed experiment {identifier}")
            return cached
    directory = path.parent
    directory.mkdir(parents=True, exist_ok=True)
    report = {"id": identifier, "approach": approach, "hypothesis": hypothesis,
              "algorithm": algorithm, "params": params, "device": device, "names": list(fit.names),
              "feature_groups": feature_groups or ("base+relative" if any(name.endswith("_q_z") for name in fit.names) else "base"),
              "fixed_iterations": fixed, "status": "failed"}
    started = perf_counter()
    try:
        print(f"Starting {identifier} {algorithm} on {device}, {len(fit.names)} features, {params}", flush=True)
        model, history, trees, fit_seconds = train(algorithm, fit, dev, params, device, fixed)
        scores = predict(model, dev, algorithm)
        quality = evaluate(dev, scores)
        dest = save_model(model, identifier, algorithm, models)
        write_predictions(directory / "dev_predictions.parquet", dev, scores)
        atomic_json(directory / "history.json", history)
        report.update(status="completed", dev_ndcg_at_10=quality, best_iteration=trees,
                      fit_seconds=fit_seconds, model=str(dest), conclusion=conclusion or
                      "Модель проверена общей метрикой на Dev.")
        del model
        gc.collect()
    except Exception as error:
        report["conclusion"] = f"{type(error).__name__}: {error}"
        report["seconds"] = perf_counter() - started
        log_record(output, report)
        raise
    report["seconds"] = perf_counter() - started
    log_record(output, report)
    return report


def exported_scores(report, data):
    selected = data.columns(report["names"])
    from pathlib import Path

    return predict(read_model(Path(report["model"]), report["algorithm"]), selected, report["algorithm"])


def baseline_submit(report, features, names, data, output):
    path = output / "submission_ltr_e05.csv"
    if not path.exists():
        test = load_part(features, "test", names)
        scores = exported_scores(report, test)
        submission.write(path, data, test.object_id, scores)
    print(f"E05 submission verified: {submission.validate(path, data):,} rows at {path}", flush=True)
