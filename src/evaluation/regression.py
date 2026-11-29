"""Сравнение трёх наборов признаков на фиксированных выборках корпуса v2."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.analysis.extended_corpus import coverage
from src.db.build_extended_workload import SPLITS
from src.evaluation.baselines import errors, run as run_baselines, score_order
from src.evaluation.splits import MODES, eligible_rows, validate_splits
from src.features.columns import FEATURE_GROUPS, get_feature_columns


DATASET = Path("data/processed/v2/query_dataset.csv")
OUTPUT = Path("reports/stage6")
TARGET = "execution_time_ms"
ALPHAS = (0.1, 1.0, 10.0, 100.0)
CV_FOLDS = 5
TIME_RANGES = (
    ("under_1_ms", 0, 1),
    ("1_to_10_ms", 1, 10),
    ("10_to_100_ms", 10, 100),
    ("at_least_100_ms", 100, np.inf),
)
PREDICTION_COLUMNS = [
    "query_id", "template_id", TARGET, "exec_time_min_ms", "exec_time_max_ms", "total_cost",
]


def to_milliseconds(prediction):
    return np.expm1(np.maximum(0.0, prediction))


def fit_regressor(train, features):
    pipeline = make_pipeline(FunctionTransformer(np.log1p), StandardScaler(), Ridge(solver="svd"))
    model = TransformedTargetRegressor(
        regressor=pipeline, func=np.log1p, inverse_func=to_milliseconds
    )
    folds = min(CV_FOLDS, train.template_id.nunique())
    if folds < 2:
        raise ValueError("Для групповой кросс-валидации нужны хотя бы два обучающих шаблона")
    search = GridSearchCV(
        model,
        {"regressor__ridge__alpha": ALPHAS},
        scoring="neg_mean_absolute_error",
        cv=GroupKFold(n_splits=folds),
        error_score="raise",
    )
    search.fit(train[features], train[TARGET], groups=train.template_id)
    return search


def error_summary(part):
    return {
        "queries": len(part),
        "templates": int(part.template_id.nunique()),
        **errors(part.predicted_ms, part[TARGET]),
    }


def evaluate(predictions):
    actual = predictions[TARGET]
    by_template = {
        template: error_summary(part) for template, part in predictions.groupby("template_id")
    }
    by_time = {}
    for label, lower, upper in TIME_RANGES:
        part = predictions.loc[actual.ge(lower) & actual.lt(upper)]
        by_time[label] = error_summary(part) if len(part) else {"queries": 0, "templates": 0}
    at_least_1_ms = predictions.loc[actual.ge(1)]
    return {
        "overall": error_summary(predictions),
        "ranking": score_order(predictions.predicted_ms, predictions),
        "macro_mae_ms": float(np.mean([part["mae"] for part in by_template.values()])),
        "by_template": by_template,
        "by_time": by_time,
        "at_least_1_ms": (
            {
                **error_summary(at_least_1_ms),
                "ranking": score_order(at_least_1_ms.predicted_ms, at_least_1_ms),
            }
            if len(at_least_1_ms) else {"queries": 0, "templates": 0}
        ),
    }


def explain_random_baseline_error(predictions, train, coefficients):
    # Остаток линейной модели этапа 5 разбирается на её исходной тестовой выборке.
    absolute_error = (predictions.predicted_ms - predictions[TARGET]).abs()
    row = predictions.loc[absolute_error.idxmax()]
    peers = train.loc[train.template_id.eq(row.template_id) & train.total_cost.eq(row.total_cost)]
    log_prediction = coefficients["intercept"] + coefficients["coefficient"] * row.total_cost
    return {
        "query_id": row.query_id,
        "template_id": row.template_id,
        "actual_ms": float(row[TARGET]),
        "predicted_ms": float(row.predicted_ms),
        "absolute_error_ms": float(absolute_error.max()),
        "total_cost": float(row.total_cost),
        "intercept": coefficients["intercept"],
        "coefficient": coefficients["coefficient"],
        "predicted_log1p": float(log_prediction),
        "actual_log1p": float(np.log1p(row[TARGET])),
        "same_cost_training_queries": peers[["query_id", TARGET]].to_dict("records"),
    }


def run(data, manifest):
    all_features = get_feature_columns(data.columns)
    plan_groups = [group for group in FEATURE_GROUPS if group != "sql"]
    variants = {
        "total_cost": ["total_cost"],
        "plan": get_feature_columns(data.columns, plan_groups),
        "plan_sql": all_features,
    }
    manifest = validate_splits(data, manifest)
    rows = eligible_rows(data).merge(manifest, on=["query_id", "template_id"], validate="one_to_one")
    values = rows[[*all_features, TARGET]]
    if not np.isfinite(values).all().all() or values.lt(0).any().any():
        raise ValueError("Признаки и время выполнения должны быть конечными и неотрицательными")

    baseline_metrics, baseline_predictions = run_baselines(data, manifest)
    metrics, predictions = {}, []
    for split in MODES:
        train = rows.loc[rows[split].eq("train")]
        test = rows.loc[rows[split].eq("test")]
        baseline = baseline_predictions.loc[baseline_predictions.split.eq(split)]
        result = {
            "train": coverage(train),
            "test": coverage(test),
            "shared_templates": len(set(train.template_id) & set(test.template_id)),
            "baseline_stage5": evaluate(baseline),
            "variants": {},
        }
        for name, features in variants.items():
            search = fit_regressor(train, features)
            part = test[PREDICTION_COLUMNS].assign(
                predicted_ms=search.predict(test[features]), split=split, variant=name
            )
            result["variants"][name] = {
                "features": features,
                "alpha": float(search.best_params_["regressor__ridge__alpha"]),
                "cv_folds": search.cv.n_splits,
                "cv_mae_ms": float(-search.best_score_),
                **evaluate(part),
            }
            predictions.append(part)
        if split == "random":
            result["largest_stage5_error"] = explain_random_baseline_error(
                baseline, train, baseline_metrics[split]["regression"]
            )
        metrics[split] = result
        predictions.append(baseline.assign(variant="baseline_stage5"))
    return metrics, pd.concat(predictions, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--splits", type=Path, default=SPLITS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    metrics, predictions = run(pd.read_csv(args.dataset), pd.read_csv(args.splits))
    report = json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(report + "\n", encoding="utf-8")
    predictions.to_csv(args.output_dir / "predictions.csv", index=False, lineterminator="\n")
    for split, result in metrics.items():
        for variant, scores in result["variants"].items():
            print(f"{split} / {variant}: MAE {scores['overall']['mae']:.2f} мс, "
                  f"RMSE {scores['overall']['rmse']:.2f} мс")


if __name__ == "__main__":
    main()
