"""Подготовка фиксированных моделей и оценка переноса с TPC-H SF=1 на SF=2."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.db.build_extended_workload import CORPUS, SPLITS
from src.db.workload import load_queries
from src.evaluation.baselines import errors, score_order
from src.evaluation.regression import DATASET, OUTPUT as STAGE6, fit_regressor, to_milliseconds
from src.evaluation.splits import eligible_rows, validate_splits
from src.features.columns import get_feature_columns


OUTPUT = Path("reports/stage8")
SCALES = ("sf1", "sf2")
TARGET = "execution_time_ms"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def predict(model, data):
    ridge = model["ridge"]
    features = data[model["features"]].to_numpy(dtype=float)
    if not np.isfinite(features).all() or (features < 0).any():
        raise ValueError("Для прогноза нужны конечные неотрицательные признаки")
    scaled = (np.log1p(features) - ridge["mean"]) / ridge["scale"]
    baseline = model["total_cost"]
    with np.errstate(over="raise"):
        return (
            to_milliseconds(scaled @ ridge["coefficients"] + ridge["intercept"]),
            to_milliseconds(baseline["intercept"] + baseline["coefficient"] * data.total_cost),
        )


def prepare(output):
    data = pd.read_csv(DATASET)
    features = get_feature_columns(data.columns)
    assignments = validate_splits(data, pd.read_csv(SPLITS)).set_index("query_id")
    rows = eligible_rows(data).set_index("query_id")
    train = rows.loc[assignments.template.eq("train")]
    test = rows.loc[assignments.template.eq("test")]
    published_ridge = read_json(STAGE6 / "metrics.json")["template"]["variants"]["plan_sql"]
    published_baseline = read_json(SPLITS.parent / "metrics.json")["template"]["regression"]
    search = fit_regressor(train, features)
    fitted = search.best_estimator_.regressor_.named_steps
    ridge, scaler = fitted["ridge"], fitted["standardscaler"]
    if published_ridge["features"] != features or published_ridge["alpha"] != ridge.alpha:
        raise ValueError("Параметры Ridge отличаются от опубликованных на этапе 6")

    model = {
        "training_dataset": DATASET.as_posix(),
        "training_dataset_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
        "split_manifest": SPLITS.as_posix(),
        "split_manifest_sha256": hashlib.sha256(SPLITS.read_bytes()).hexdigest(),
        "training_queries": len(train),
        "training_templates": int(train.template_id.nunique()),
        "features": features,
        "ridge": {
            "alpha": float(ridge.alpha),
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "coefficients": ridge.coef_.tolist(),
            "intercept": float(ridge.intercept_),
        },
        "total_cost": {key: published_baseline[key] for key in ("intercept", "coefficient")},
    }

    published = pd.read_csv(STAGE6 / "predictions.csv")
    for variant, values in zip(("plan_sql", "baseline_stage5"), predict(model, test), strict=True):
        part = published.loc[published.split.eq("template") & published.variant.eq(variant)]
        expected = part.set_index("query_id").loc[test.index, "predicted_ms"]
        np.testing.assert_allclose(values, expected, rtol=1e-10, atol=1e-10)

    queries = [q for q in load_queries(CORPUS) if q["id"] in test.index]
    query_ids = [q["id"] for q in queries]
    if len(query_ids) != len(test) or set(query_ids) != set(test.index):
        raise ValueError("Корпус не совпадает с фиксированной тестовой выборкой")
    for query in queries:
        row = test.loc[query["id"]]
        if query["template_id"] != row.template_id or query["sql"] != row.sql_text:
            raise ValueError(f"Изменились шаблон или текст запроса: {query['id']}")

    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "model.json", model)
    write_json(output / "queries.json", queries)
    print(f"Модели этапов 5 и 6 воспроизведены. Зафиксировано тестовых запросов: {len(queries)}")


def read_series(folder, query_index):
    data = pd.read_csv(folder / "query_dataset.csv").set_index("query_id")
    if not data.index.is_unique or set(data.index) != set(query_index.index):
        raise ValueError(f"Запросы серии {folder.name} отличаются от фиксированного списка")
    data = data.loc[query_index.index]
    if not data[["template_id", "sql_text"]].equals(query_index):
        raise ValueError(f"Изменились шаблоны или SQL в серии {folder.name}")
    before = read_json(folder / "environment_before.json")
    after = read_json(folder / "environment_after.json")
    if before["statistics"]["sha256"] != after["statistics"]["sha256"]:
        raise ValueError(f"Статистика изменилась во время серии {folder.name}")
    return data, before


def plan_for(folder, query_id, field="explain"):
    with (folder / "plans.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            if row["query_id"] == query_id:
                return row[field][0]["Plan"]
    raise ValueError(f"План запроса {query_id} отсутствует в серии {folder.name}")


def describe_plan(node):
    keys = ("Node Type", "Join Type", "Relation Name", "Index Name", "Plan Rows", "Total Cost")
    summary = {key: node[key] for key in keys if key in node}
    if node.get("Plans"):
        summary["Plans"] = [describe_plan(child) for child in node["Plans"]]
    return summary


def plan_structure(plan):
    keys = ("Node Type", "Join Type", "Relation Name", "Index Name")
    return tuple(plan.get(key) for key in keys), [plan_structure(child) for child in plan.get("Plans", [])]


def index_scan_loops(node):
    if "Index Name" in node:
        yield {
            "relation": node.get("Relation Name"),
            "index": node["Index Name"],
            "loops": node["Actual Loops"],
        }
    for child in node.get("Plans", []):
        yield from index_scan_loops(child)


def evaluate(output):
    model_path = output / "model.json"
    model = read_json(model_path)
    queries = read_json(output / "queries.json")
    query_index = pd.DataFrame(queries).rename(columns={"id": "query_id", "sql": "sql_text"})
    query_index = query_index.set_index("query_id")[["template_id", "sql_text"]]
    series = {scale: read_series(output / scale, query_index) for scale in SCALES}
    before1, before2 = (series[scale][1] for scale in SCALES)
    for key in ("server_version", "settings", "indexes", "protocol", "corpus"):
        if before1[key] != before2[key]:
            raise ValueError(f"Окружения двух серий различаются по полю {key}")
    orders1, orders2 = (before["tables"]["orders"]["row_count"] for before in (before1, before2))
    if orders1 != 1_500_000 or orders2 != 2 * orders1:
        raise ValueError("Объёмы таблицы orders не соответствуют TPC-H SF=1 и SF=2")

    common = query_index.index
    for data, _ in series.values():
        common = common.intersection(data.index[data.status.eq("ok")], sort=False)
    if len(common) == 0:
        raise ValueError("Нет запросов с полными замерами на обоих объёмах")

    model_bytes = model_path.read_bytes().replace(b"\r\n", b"\n")
    metrics = {"model_sha256": hashlib.sha256(model_bytes).hexdigest(),
               "planned_queries": len(query_index), "paired_queries": len(common), "scales": {}}
    predictions = {}
    for scale, (data, before) in series.items():
        part = data.loc[common]
        actual = part[TARGET]
        ridge, baseline = predict(model, part)
        metrics["scales"][scale] = {
            "lineitem_rows": before["tables"]["lineitem"]["row_count"],
            "orders_rows": before["tables"]["orders"]["row_count"],
            "failed": data.loc[~data.status.eq("ok"), ["status", "error"]].reset_index().to_dict("records"),
            "ridge": {**errors(ridge, actual), "ranking": score_order(ridge, part)},
            "total_cost": {**errors(baseline, actual), "ranking": score_order(part.total_cost, part)},
        }
        predictions[scale] = part[["template_id", TARGET, "total_cost"]].assign(
            ridge_predicted_ms=ridge, baseline_predicted_ms=baseline,
            ridge_absolute_error_ms=np.abs(ridge - actual),
        )

    delta = predictions["sf2"].ridge_absolute_error_ms - predictions["sf1"].ridge_absolute_error_ms
    query = delta.idxmax()
    plans = {scale: plan_for(output / scale, query) for scale in SCALES}
    metrics["case"] = {
        "query_id": query,
        "error_change_ms": float(delta.loc[query]),
        "plan_structure_changed": plan_structure(plans["sf1"]) != plan_structure(plans["sf2"]),
        **{scale: {
               **part.loc[query].to_dict(),
               "plan": describe_plan(plans[scale]),
               "index_scan_loops": list(index_scan_loops(plan_for(output / scale, query, "explain_analyze"))),
           }
           for scale, part in predictions.items()},
    }
    write_json(output / "metrics.json", metrics)
    pd.concat([part.assign(scale=scale) for scale, part in predictions.items()]).to_csv(
        output / "predictions.csv", lineterminator="\n"
    )
    print(f"Запросов с замерами на обоих объёмах: {len(common)}. Запрос для разбора: {query}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("prepare", "evaluate"))
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.operation == "prepare":
        prepare(args.output_dir)
    else:
        evaluate(args.output_dir)


if __name__ == "__main__":
    main()
