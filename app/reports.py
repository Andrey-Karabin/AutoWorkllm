from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.core.metric_types import ByLabelCalculation, ByLabelMetric
from evidently.legacy.renderers.html_widgets import table_data, text_widget
from evidently.presets import DataDriftPreset


class FairnessBySex(ByLabelMetric):
    """TPR и FPR для каждой группы и каждого сценария."""


class FairnessBySexCalculation(ByLabelCalculation[FairnessBySex]):
    def calculate(self, context, current_data, reference_data):
        values = {}
        columns = ["Метрика"]
        rows = {}
        for scenario, sample in current_data.as_dataframe().groupby("scenario", sort=False):
            columns.append(scenario)
            for metric, actual in [("TPR", 1), ("FPR", 0)]:
                # prediction=1 означает good. Для TPR берём actual good, для FPR — actual bad.
                predictions = sample.loc[sample["target"] == actual].groupby("sex")["prediction"]
                counts = predictions.agg(["sum", "size"]).reindex(["female", "male"])
                rates = counts["sum"] / counts["size"]
                for sex, rate in rates.items():
                    label = f"{metric} · {sex}"
                    cell = "—"
                    if pd.notna(rate):
                        count, total = counts.loc[sex]
                        values[f"{scenario} / {label}"] = rate
                        cell = f"{rate:.2%} ({count:.0f}/{total:.0f})"
                    rows.setdefault(label, [label]).append(cell)

        result = self.result(values)
        result.widget = [
            text_widget(
                title="Класс good считается положительным",
                text="TPR — доля прогнозов good среди фактически good. "
                "FPR — доля прогнозов good среди фактически bad. ",
            ),
            table_data(title=self.display_name(), column_names=columns, data=rows.values()),
        ]
        return result

    def display_name(self):
        return "Fairness по sex до и после дрифта"


def create_reports(
    reference: pd.DataFrame,
    age_shift: pd.DataFrame,
    prior_shift: pd.DataFrame,
    output_dir: Path,
    age_shift_years: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = reference.columns.tolist()
    numeric = reference.drop(columns=["target", "prediction"]).select_dtypes("number").columns.tolist()
    definition = DataDefinition(
        numerical_columns=numeric,
        categorical_columns=[column for column in columns if column not in numeric],
    )
    baseline = Dataset.from_pandas(reference, data_definition=definition)
    for name, current in [("age", age_shift), ("target", prior_shift)]:
        drift = DataDriftPreset(
            columns=columns,
            num_method="wasserstein",
            cat_method="jensenshannon",
            threshold=0.05,
            drift_share=1 / len(columns),
            include_tests=False,
        )
        report = Report([drift]).run(
            current_data=Dataset.from_pandas(current, data_definition=definition),
            reference_data=baseline,
        )
        report.save_html(str(output_dir / f"{name}_drift.html"))

    fairness_columns = ["sex", "target", "prediction"]
    samples = [
        ("До дрифта", reference),
        (f"После сдвига возраста ({age_shift_years:+d})", age_shift),
        ("После сдвига классов", prior_shift),
    ]
    comparison = pd.concat(
        [sample[fairness_columns].assign(scenario=scenario) for scenario, sample in samples],
        ignore_index=True,
    )
    fairness = Report([FairnessBySex()]).run(
        Dataset.from_pandas(
            comparison,
            data_definition=DataDefinition(categorical_columns=["scenario", *fairness_columns]),
        )
    )
    fairness.save_html(str(output_dir / "fairness.html"))
