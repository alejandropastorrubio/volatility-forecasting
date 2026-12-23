import numpy as np
import pandas as pd
import pytest

from volforecast.dm import diebold_mariano
from volforecast.evaluate import (
    CLASSIC_MODELS,
    MODELS,
    NETWORKS,
    PERIODS,
    RESULT_COLUMNS,
    compare,
    main,
    simulated_histories,
    to_markdown,
    turbulent_days,
)
from volforecast.losses import qlike
from volforecast.mcs import model_confidence_set
from volforecast.splits import WalkForward
from volforecast.walkforward import check_no_look_ahead, walk_forward

N_DAYS = 800
HORIZONS = (1, 22)
ERRORS = {"good": 0.05, "fair": 0.15, "har": 0.60}


@pytest.fixture(scope="module")
def forecasts() -> pd.DataFrame:
    """Three models: ``good`` is 5% off the truth, ``fair`` 15% and ``har`` 60%."""
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2020-01-01", periods=N_DAYS)
    truth = 1e-4 * np.exp(rng.normal(size=N_DAYS))
    tables = []
    for horizon in HORIZONS:
        realised = truth * rng.chisquare(20, size=N_DAYS) / 20
        for model, error in ERRORS.items():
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
    return {"A": pd.Series(np.arange(N_DAYS) % 160 < 40, index=dates)}


@pytest.fixture(scope="module")
def results(forecasts, turbulent) -> pd.DataFrame:
    return compare(forecasts, turbulent, data="simulated")


def one_row(results: pd.DataFrame, **values) -> pd.Series:
    match = np.logical_and.reduce([results[k] == v for k, v in values.items()])
    (position,) = np.flatnonzero(match)
    return results.iloc[position]


def test_table_has_a_labelled_row_for_every_case(results):
    assert tuple(results.columns) == RESULT_COLUMNS
    # 2 horizons, 3 periods, 2 losses and 3 models.
    assert len(results) == 36
    assert (results["data"] == "simulated").all()
    days = results.groupby("period")["days"].unique()
    assert [int(days[period].item()) for period in PERIODS] == [800, 600, 200]


def test_the_better_model_wins_in_every_period(results):
    for (_, _, loss), table in results.groupby(["horizon", "period", "loss"]):
        good = table.set_index("model").loc["good"]
        assert good["difference"] < 0
        assert good["mcs_p_value"] == 1
        if loss == "qlike":
            assert good["dm_p_value"] < 0.05
            assert table.set_index("model").loc["har", "mcs_p_value"] < 0.05


def test_the_baseline_has_no_difference_and_no_p_value(results):
    baseline = results[results["model"] == "har"]
    assert (baseline["difference"] == 0).all()
    assert baseline["dm_p_value"].isna().all()


@pytest.mark.parametrize("period", ["calm", "turbulent"])
def test_period_results_match_a_calculation_by_hand(
    results, forecasts, turbulent, period
):
    """At 22 days, where both tests treat the overlap differently than at 1."""
    table = forecasts[forecasts["horizon"] == 22].set_index("date")
    losses = pd.DataFrame(
        {
            name: qlike(rows["realised"].to_numpy(), rows["forecast"].to_numpy())
            for name, rows in table.groupby("model")
        },
        index=turbulent["A"].index,
    )
    inside = turbulent["A"].to_numpy() == (period == "turbulent")
    masked = losses.mul(inside, axis=0)
    in_set = model_confidence_set(masked, horizon=22)
    # Otherwise tests that ignore the period or the horizon would pass too.
    assert in_set["fair"] != model_confidence_set(losses, horizon=22)["fair"]
    assert in_set["fair"] != model_confidence_set(masked, horizon=1)["fair"]
    for name in ("good", "fair"):
        row = one_row(results, horizon=22, period=period, loss="qlike", model=name)
        difference = losses[name] - losses["har"]
        assert row["difference"] == pytest.approx(difference[inside].mean())
        test = diebold_mariano(masked[name], masked["har"], horizon=22)
        assert test.p_value != diebold_mariano(masked[name], masked["har"], 1).p_value
        assert row["dm_p_value"] == pytest.approx(test.p_value, rel=1e-6)
        assert row["mcs_p_value"] == in_set[name]


def test_models_must_forecast_on_the_same_days(forecasts, turbulent):
    with pytest.raises(ValueError, match="same days"):
        compare(forecasts.iloc[1:], turbulent, "simulated")
    # A model with nothing at all for one horizon must not vanish quietly.
    for name in ERRORS:
        gone = (forecasts["model"] == name) & (forecasts["horizon"] == 22)
        with pytest.raises(ValueError, match="same days"):
            compare(forecasts[~gone], turbulent, "simulated")


def test_a_period_without_days_is_refused(forecasts, turbulent):
    never = {"A": turbulent["A"] & False}
    with pytest.raises(ValueError, match="no turbulent days"):
        compare(forecasts, never, "simulated")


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

    with pytest.raises(ValueError, match="22 days"):
        turbulent_days(history, history.index[20:])


def test_no_model_looks_ahead():
    """Checked on every forecast day that has a later one, because a rare leak
    only shows on the days it touches."""
    history = simulated_histories(1, 340, seed=4)["simulated-4"]
    splits = WalkForward("expanding", train_days=300, refit_every=10)

    def run(table: pd.DataFrame) -> pd.DataFrame:
        return walk_forward("simulated-4", table, CLASSIC_MODELS, splits)

    made_on = run(history)["date"].unique()
    assert len(made_on) == 19
    check_no_look_ahead(run, history, dates=made_on[:-1])


@pytest.mark.parametrize("name", NETWORKS)
def test_neural_models_run_in_the_walk_forward(name):
    """Their own tests check that they do not look ahead."""
    pytest.importorskip("torch", reason="needs the neural group")
    history = simulated_histories(1, 325, seed=5)["simulated-5"]
    splits = WalkForward("expanding", train_days=300, refit_every=10)
    forecasts = walk_forward("simulated-5", history, {name: MODELS[name]}, splits)
    assert len(forecasts) == 4 * 3


def test_each_name_builds_its_own_network():
    """A swapped name would change the answer of the project without an error."""
    pytest.importorskip("torch", reason="needs the neural group")
    built = {name: MODELS[name]().network.__name__ for name in NETWORKS}
    assert built == {
        "linear": "LinearNetwork",
        "lstm": "LSTMNetwork",
        "transformer": "TransformerNetwork",
    }


def test_neural_models_ask_for_pytorch(monkeypatch, capsys):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    with pytest.raises(SystemExit):
        main(["--models", "har", "lstm"])
    assert "--group neural" in capsys.readouterr().err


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
    assert (
        "volforecast.evaluate --models ewma har --baseline har --data simulated "
        "--window expanding --assets 1 --days 1700 --seed 0`" in report
    )
    assert str(tmp_path) not in report
    assert "simulated data" in capsys.readouterr().out


def test_command_needs_the_baseline_among_the_models(capsys):
    with pytest.raises(SystemExit):
        main(["--models", "ewma"])
    assert "add the baseline har" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["--assets", "0"])
    assert "--assets" in capsys.readouterr().err


def test_forecasts_are_saved_even_if_the_sample_is_too_short_to_test(tmp_path):
    options = ["--models", "ewma", "har", "--assets", "1", "--days", "1060"]
    (tmp_path / "results.md").write_text("from an earlier run", encoding="utf-8")
    with pytest.raises(ValueError, match="too few"):
        main([*options, "--out", str(tmp_path)])
    assert len(pd.read_csv(tmp_path / "forecasts.csv")) == 39 * 3 * 2
    assert not (tmp_path / "results.md").exists()


def test_the_set_column_uses_the_90_percent_level(results):
    for p_value, answer in ((0.0999, "no"), (0.10, "yes"), (0.0, "no")):
        report = to_markdown(results.assign(mcs_p_value=p_value), "har", "command")
        last = {
            line.split("|")[-2].strip() for line in report.splitlines() if "|" in line
        }
        assert last == {"In the 90% set", "---", answer}


@pytest.mark.parametrize(("p_value", "shown"), [(0.0004, "<0.001"), (0.0312, "0.031")])
def test_mse_is_shown_relative_to_the_baseline(results, p_value, shown):
    report = to_markdown(results.assign(dm_p_value=p_value), "har", "command")
    row = one_row(results, horizon=1, period="all", loss="mse", model="good")
    baseline = one_row(results, horizon=1, period="all", loss="mse", model="har")
    percentage = row["mean_loss"] / baseline["mean_loss"] - 1
    assert f"| 1 | good | {percentage:+.1%} ({shown}) |" in report
