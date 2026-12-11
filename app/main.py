from os import environ
from pathlib import Path
from typing import Literal

import pandas as pd
import uvicorn
from catboost import CatBoostClassifier
from fastapi import FastAPI, Response
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Gauge, generate_latest
from sklearn.datasets import fetch_openml
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from reports import create_reports


SEED = 42
AGE_SHIFT_YEARS = int(environ.get("AGE_SHIFT_YEARS", "-10"))
REPORT_DIR = Path(__file__).resolve().parents[1] / "reports"


def train_model():
    credit = fetch_openml(data_id=31, as_frame=True)
    target = credit.target.eq("good").astype(int)
    sex = credit.data["personal_status"].str.split().str[0]
    features = credit.data.drop(columns="personal_status")
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.3, stratify=target, random_state=SEED
    )

    model = CatBoostClassifier(
        iterations=300,
        depth=5,
        learning_rate=0.05,
        auto_class_weights="Balanced",
        cat_features=features.select_dtypes(exclude="number").columns.tolist(),
        random_seed=SEED,
        thread_count=4,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(x_train, y_train)

    reference = credit.data.loc[x_test.index].assign(
        sex=sex.loc[x_test.index], target=y_test, prediction=model.predict(x_test)
    )
    return model, reference


def shift_age(model, reference):
    older = reference.assign(age=reference["age"] + AGE_SHIFT_YEARS)
    older["prediction"] = model.predict(older[model.feature_names_])
    return older


def shift_target(reference):
    # Keep every good case and sample bad cases to reach a 5% share of bad.
    good = reference[reference["target"] == 1]
    bad = reference[reference["target"] == 0]
    bad_share = 0.05
    n_bad = round(len(good) * bad_share / (1 - bad_share))
    return pd.concat([good, bad.sample(n=n_bad, random_state=SEED)])


def create_app(scores):
    app = FastAPI(
        title="Сценарии дрифта credit-g",
        description=(
            "`reference` — исходная выборка. "
            f"`age` — сдвиг возраста ({AGE_SHIFT_YEARS:+d} лет). "
            "`target` — сдвиг доли целевых классов.\n\n"
            "[Дрифт возраста](/age_drift.html) · [Сдвиг классов](/target_drift.html) · "
            "[Fairness](/fairness.html) · "
            "[Алерты Prometheus](http://127.0.0.1:9091/alerts)"
        ),
    )
    active_scenario = "reference"
    registry = CollectorRegistry()
    gauge = Gauge(
        "credit_model_f1", "Macro-F1 on the current credit-g sample", registry=registry
    )
    gauge.set_function(lambda: scores[active_scenario])

    @app.get("/", include_in_schema=False)
    def docs():
        return RedirectResponse("/docs")

    @app.post("/scenario/{scenario}", summary="Переключить сценарий")
    def select_scenario(scenario: Literal["reference", "age", "target"]):
        nonlocal active_scenario
        active_scenario = scenario
        return {"scenario": scenario, "macro_f1": scores[scenario]}

    @app.get("/metrics", response_class=Response, summary="Прочитать текущий F1 для Prometheus")
    def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    app.mount("/", StaticFiles(directory=REPORT_DIR), name="reports")
    return app


def main():
    model, reference = train_model()
    samples = {
        "reference": reference,
        "age": shift_age(model, reference),
        "target": shift_target(reference),
    }
    scores = {
        name: f1_score(sample["target"], sample["prediction"], average="macro")
        for name, sample in samples.items()
    }
    create_reports(
        reference, samples["age"], samples["target"], REPORT_DIR, AGE_SHIFT_YEARS
    )
    uvicorn.run(create_app(scores), host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
