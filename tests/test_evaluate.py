import numpy as np
import pandas as pd
import pytest

from volforecast.dm import diebold_mariano
from volforecast.evaluate import (
    MODELS,
    PERIODS,
    RESULT_COLUMNS,
    compare,
    main,
    simulated_histories,
    to_markdown,
    turbulent_days,
)
from volforecast.losses import qlike
from volforecast.splits import WalkForward
from volforecast.walkforward import check_no_look_ahead, walk_forward

N_DAYS = 600


@pytest.fixture(scope="module")
def forecasts() -> pd.DataFrame:
    """Two models: ``good`` is 5% off the truth and ``har`` is 60% off."""
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2020-01-01", periods=N_DAYS)
    truth = 1e-4 * np.exp(rng.normal(size=N_DAYS))
    tables = []
    for horizon in (1, 5):
        realised = truth * rng.chisquare(20, size=N_DAYS) / 20
        for model, error in (("good", 0.05), ("har", 0.60)):
            forecast = truth * np.exp(rng.normal(scale=error, size=N_DAYS))
            tables.append(
                pd.DataFrame(
                    {
                        "asset": "A",
                        "date": dates,
                        "horizon": horizon,
                        "model": model,
                        "forecast": forecast,
                        "realised": realised,
                    }
                )
            )
    return pd.concat(tables, ignore_index=True)


@pytest.fixture(scope="module")
def turbulent(forecasts) -> dict[str, pd.Series]:
    dates = pd.DatetimeIndex(forecasts["date"].unique())
    return {"A": pd.Series(np.arange(N_DAYS) % 200 < 50, index=dates)}


@pytest.fixture(scope="module")
def results(forecasts, turbulent) -> pd.DataFrame:
    return compare(forecasts, turbulent, data="simulated")


def one_row(results: pd.DataFrame, **values) -> pd.Series:
    match = np.logical_and.reduce([results[k] == v for k, v in values.items()])
    (position,) = np.flatnonzero(match)
    return results.iloc[position]


def test_table_has_a_labelled_row_for_every_case(results):
    assert tuple(results.columns) == RESULT_COLUMNS
    # 2 horizons, 3 periods, 2 losses and 2 models.
    assert len(results) == 24
    assert (results["data"] == "simulated").all()
    days = results.groupby("period")["days"].unique()
    assert [int(days[period].item()) for period in PERIODS] == [600, 450, 150]


def test_the_better_model_wins_in_every_period(results):
    for (_, _, loss), table in results.groupby(["horizon", "period", "loss"]):
        good = table.set_index("model").loc["good"]
        assert good["difference"] < 0
        assert good["mcs_p_value"] == 1
        if loss == "qlike":
            assert good["dm_p_value"] < 0.01
            assert table.set_index("model").loc["har", "mcs_p_value"] < 0.05


def test_the_baseline_has_no_difference_and_no_p_value(results):
    baseline = results[results["model"] == "har"]
    assert (baseline["difference"] == 0).all()
    assert baseline["dm_p_value"].isna().all()


@pytest.mark.parametrize("period", ["calm", "turbulent"])
def test_period_results_match_a_calculation_by_hand(
    results, forecasts, turbulent, period
):
    table = forecasts[forecasts["horizon"] == 5].set_index("date")
    good, har = (
        qlike(rows["realised"].to_numpy(), rows["forecast"].to_numpy())
        for rows in (table[table["model"] == name] for name in ("good", "har"))
    )
    inside = turbulent["A"].to_numpy() == (period == "turbulent")
    row = one_row(results, horizon=5, period=period, loss="qlike", model="good")
    assert row["difference"] == pytest.approx((good - har)[inside].mean())
    test = diebold_mariano(good * inside, har * inside, horizon=5)
    assert row["dm_p_value"] == pytest.approx(test.p_value)


def test_models_must_forecast_on_the_same_days(forecasts, turbulent):
    with pytest.raises(ValueError, match="same days"):
        compare(forecasts.iloc[1:], turbulent, "simulated")


def test_the_baseline_must_be_there(forecasts, turbulent):
    with pytest.raises(ValueError, match="baseline"):
        compare(forecasts, turbulent, "simulated", baseline="other")


def test_turbulent_days_are_judged_by_the_past():
    history = simulated_histories(1, 500, seed=3)["simulated-3"]
    dates = history.index[100:400]
    labels = turbulent_days(history, dates)
    assert labels.index.equals(dates)
    assert labels.mean() == pytest.approx(0.25, abs=0.01)

    # A burst of variance marks the days that follow it, never those before.
    burst = history.copy()
    burst.iloc[300, burst.columns.get_loc("variance")] = 1.0
    trailing = turbulent_days(burst, dates)
    assert trailing.loc[history.index[300:322]].all()
    without = turbulent_days(history, dates[:200])
    assert turbulent_days(burst, dates[:200]).equals(without)


def test_no_model_looks_ahead():
    """Checked on every forecast day that has a later one, because a rare leak
    only shows on the days it touches."""
    history = simulated_histories(1, 340, seed=4)["simulated-4"]
    splits = WalkForward("expanding", train_days=300, refit_every=10)

    def run(table: pd.DataFrame) -> pd.DataFrame:
        return walk_forward("simulated-4", table, MODELS, splits)

    made_on = run(history)["date"].unique()
    assert len(made_on) == 19
    check_no_look_ahead(run, history, dates=made_on[:-1])


def test_command_runs_end_to_end_and_labels_the_data(tmp_path, capsys):
    # 1,000 days to train on, 22 for the last target and 678 forecast days. The
    # model confidence set refuses fewer than 660 for the longest horizon.
    options = ["--models", "ewma", "har", "--assets", "1", "--days", "1700"]
    main([*options, "--out", str(tmp_path / "run")])
    forecasts = pd.read_csv(tmp_path / "run" / "forecasts.csv")
    results = pd.read_csv(tmp_path / "run" / "results.csv")
    report = (tmp_path / "run" / "results.md").read_text(encoding="utf-8")

    assert set(forecasts["model"]) == set(results["model"]) == {"ewma", "har"}
    assert set(results["horizon"]) == {1, 5, 22}
    assert (forecasts["data"] == "simulated").all()
    assert (results["data"] == "simulated").all()
    assert not results.drop(columns="dm_p_value").isna().any(axis=None)
    headings = [line for line in report.splitlines() if line.startswith("#")]
    assert len(headings) == 3
    assert all("simulated" in heading for heading in headings)
    assert "say nothing about markets" in report
    assert "--models ewma har --assets 1 --days 1700" in report
    assert "simulated data" in capsys.readouterr().out


def test_command_needs_the_baseline_among_the_models(capsys):
    with pytest.raises(SystemExit):
        main(["--models", "ewma"])
    assert "add the baseline har" in capsys.readouterr().err


def test_mse_is_shown_relative_to_the_baseline(results):
    report = to_markdown(results, "har", "command")
    row = one_row(results, horizon=1, period="all", loss="mse", model="good")
    baseline = one_row(results, horizon=1, period="all", loss="mse", model="har")
    percentage = row["mean_loss"] / baseline["mean_loss"] - 1
    assert row["dm_p_value"] < 0.001
    assert f"| 1 | good | {percentage:+.1%} (<0.001) |" in report
