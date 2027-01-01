import shutil
import subprocess
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from volforecast import evaluate
from volforecast.dm import diebold_mariano
from volforecast.evaluate import (
    CLASSIC_MODELS,
    FEWER_INPUTS,
    MODELS,
    NETWORKS,
    PAIR_COLUMNS,
    PERIODS,
    RESULT_COLUMNS,
    bitcoin_histories,
    build_model,
    compare,
    main,
    model_builders,
    simulated_histories,
    to_markdown,
    turbulent_days,
    with_averages,
)
from volforecast.losses import qlike
from volforecast.mcs import model_confidence_set
from volforecast.runs import RUN_COLUMNS
from volforecast.splits import WalkForward
from volforecast.walkforward import check_no_look_ahead, walk_forward

N_DAYS = 800
HORIZONS = (1, 22)
ERRORS = {("fair", 0): 0.10, ("good", 0): 0.04, ("good", 1): 0.06, ("har", 0): 0.60}
"""How far each model and seed is from the truth. ``good`` has two seeds."""


@pytest.fixture(scope="module")
def forecasts() -> pd.DataFrame:
    """A run of three models with known errors at two horizons."""
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2020-01-01", periods=N_DAYS)
    truth = 1e-4 * np.exp(rng.normal(size=N_DAYS))
    tables = []
    for horizon in HORIZONS:
        realised = truth * rng.chisquare(20, size=N_DAYS) / 20
        for (model, seed), error in ERRORS.items():
            forecast = truth * np.exp(rng.normal(scale=error, size=N_DAYS))
            tables.append(
                pd.DataFrame(
                    {
                        "data": "simulated",
                        "window": "expanding",
                        "asset": "A",
                        "date": dates,
                        "horizon": horizon,
                        "model": model,
                        "seed": seed,
                        "warnings": 2 if model == "good" else 0,
                        "forecast": forecast,
                        "realised": realised,
                    }
                )
            )
    return pd.concat(tables, ignore_index=True)[list(RUN_COLUMNS)]


@pytest.fixture(scope="module")
def turbulent(forecasts) -> dict[str, pd.Series]:
    dates = pd.DatetimeIndex(forecasts["date"].unique())
    return {"A": pd.Series(np.arange(N_DAYS) % 160 < 40, index=dates)}


@pytest.fixture(scope="module")
def tables(forecasts, turbulent) -> tuple[pd.DataFrame, pd.DataFrame]:
    return compare(forecasts, turbulent)


@pytest.fixture(scope="module")
def results(tables) -> pd.DataFrame:
    return tables[0]


@pytest.fixture(scope="module")
def pairs(tables) -> pd.DataFrame:
    return tables[1]


def losses_by_hand(forecasts: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """QLIKE of every model and seed, one column each, without ``compare``."""
    table = forecasts[forecasts["horizon"] == horizon].set_index("date")
    return pd.DataFrame(
        {
            key: qlike(rows["realised"].to_numpy(), rows["forecast"].to_numpy())
            for key, rows in table.groupby(["model", "seed"])
        },
        index=table.index.unique(),
    )


def one_row(results: pd.DataFrame, **values) -> pd.Series:
    match = np.logical_and.reduce([results[k] == v for k, v in values.items()])
    (position,) = np.flatnonzero(match)
    return results.iloc[position]


def test_table_has_a_labelled_row_for_every_case(results):
    assert tuple(results.columns) == RESULT_COLUMNS
    # 2 horizons, 3 periods, 2 losses and 3 models.
    assert len(results) == 36
    assert (results["data"] == "simulated").all()
    assert (results["window"] == "expanding").all()
    days = results.groupby("period")["days"].unique()
    assert [int(days[period].item()) for period in PERIODS] == [800, 600, 200]


def test_the_better_model_wins_in_every_period(results):
    for (_, _, loss), table in results.groupby(["horizon", "period", "loss"]):
        good = table.set_index("model").loc["good"]
        assert good["difference"] < 0
        assert good["mcs_max_p_value"] == good["mcs_range_p_value"] == 1
        if loss == "qlike":
            assert good["dm_p_value"] < 0.05
            assert table.set_index("model").loc["har", "mcs_max_p_value"] < 0.05
            assert table.set_index("model").loc["har", "mcs_range_p_value"] < 0.05


def test_the_baseline_has_no_difference_and_no_p_value(results):
    baseline = results[results["model"] == "har"]
    assert (baseline["difference"] == 0).all()
    assert baseline[["ci_low", "ci_high", "dm_p_value"]].isna().all(axis=None)


@pytest.mark.parametrize("period", ["calm", "turbulent"])
def test_period_results_match_a_calculation_by_hand(
    results, forecasts, turbulent, period
):
    """At 22 days, where the confidence set uses longer blocks than at 1."""
    seeds = losses_by_hand(forecasts, horizon=22)
    losses = pd.DataFrame(
        {
            "fair": seeds["fair", 0],
            "good": (seeds["good", 0] + seeds["good", 1]) / 2,
            "har": seeds["har", 0],
        }
    )
    inside = turbulent["A"].to_numpy() == (period == "turbulent")
    masked = losses.mul(inside, axis=0)
    in_set = {
        statistic: model_confidence_set(masked, 22, statistic=statistic)
        for statistic in ("max", "range")
    }
    # Otherwise tests that ignore the period or the horizon would pass too.
    assert in_set["max"]["fair"] != model_confidence_set(losses, horizon=22)["fair"]
    assert in_set["max"]["fair"] != model_confidence_set(masked, horizon=1)["fair"]
    if period == "turbulent":
        assert in_set["max"]["har"] != in_set["range"]["har"]
    for name in ("good", "fair"):
        row = one_row(results, horizon=22, period=period, loss="qlike", model=name)
        difference = losses[name] - losses["har"]
        assert row["difference"] == pytest.approx(difference[inside].mean())
        test = diebold_mariano(masked[name], masked["har"], horizon=22)
        assert row["dm_p_value"] == pytest.approx(test.p_value, rel=1e-6)
    for statistic, p_values in in_set.items():
        for name, p_value in p_values.items():
            row = one_row(results, horizon=22, period=period, loss="qlike", model=name)
            assert row[f"mcs_{statistic}_p_value"] == p_value


def test_the_loss_of_a_network_is_the_mean_loss_of_its_seeds(results, forecasts):
    seeds = losses_by_hand(forecasts, horizon=1)["good"]
    row = one_row(results, horizon=1, period="all", loss="qlike", model="good")
    assert row["seeds"] == 2
    assert row["warnings"] == 4
    assert row["mean_loss"] == pytest.approx(seeds.mean(axis=None))
    assert row["best_seed_loss"] == pytest.approx(seeds[0].mean())
    assert row["worst_seed_loss"] == pytest.approx(seeds[1].mean())
    assert row["best_seed_loss"] < row["mean_loss"] < row["worst_seed_loss"]

    # The mean of the forecasts has another loss: it would be another model.
    both = forecasts.query("model == 'good' and horizon == 1").groupby("date")
    together = qlike(both["realised"].first(), both["forecast"].mean()).mean()
    assert together != pytest.approx(row["mean_loss"], rel=1e-6)

    alone = one_row(results, horizon=1, period="all", loss="qlike", model="fair")
    assert alone["seeds"] == 1
    assert alone["best_seed_loss"] == alone["worst_seed_loss"] == alone["mean_loss"]


def test_every_pair_is_there_once_and_agrees_with_the_results(results, pairs):
    assert tuple(pairs.columns) == PAIR_COLUMNS
    assert not pairs.isna().any(axis=None)
    keys = ["asset", "horizon", "period", "loss"]
    for case, table in pairs.groupby(keys):
        found = list(zip(table["model_a"], table["model_b"], strict=True))
        assert found == [("fair", "good"), ("fair", "har"), ("good", "har")]
        rows = results.set_index(keys).loc[case].set_index("model")
        for pair in table.itertuples():
            gap = rows["mean_loss"][pair.model_a] - rows["mean_loss"][pair.model_b]
            assert pair.difference == pytest.approx(gap)
            assert pair.days == rows["days"].iloc[0]
            if pair.model_b == "har":
                same = ["difference", "ci_low", "ci_high", "dm_p_value"]
                expected = rows.loc[pair.model_a, same].astype(float)
                assert [getattr(pair, name) for name in same] == expected.to_list()


def test_the_interval_leaves_out_zero_when_the_test_rejects(pairs):
    rejected = pairs["dm_p_value"] < 0.05
    assert 0 < rejected.sum() < len(pairs)
    leaves_out = (pairs["ci_low"] > 0) | (pairs["ci_high"] < 0)
    assert (leaves_out == rejected).all()
    middle = (pairs["ci_low"] + pairs["ci_high"]) / 2
    np.testing.assert_allclose(middle, pairs["difference"])


def test_the_interval_over_all_days_by_hand(pairs, forecasts):
    seeds = losses_by_hand(forecasts, horizon=1)
    test = diebold_mariano(seeds["fair", 0], seeds["har", 0], horizon=1)
    margin = stats.t.ppf(0.975, test.degrees_of_freedom) * test.standard_error
    row = one_row(
        pairs, horizon=1, period="all", loss="qlike", model_a="fair", model_b="har"
    )
    assert row["ci_low"] == pytest.approx(test.mean_difference - margin)
    assert row["ci_high"] == pytest.approx(test.mean_difference + margin)


@pytest.mark.parametrize("period", PERIODS)
def test_the_interval_holds_the_true_difference_95_percent_of_the_time(period):
    """Two models, one worse by 0.2 on turbulent days and by 0.1 on calm ones."""
    rng = np.random.default_rng(12)
    held, samples, n = 0, 1000, 600
    inside = {"all": np.full(n, True), "turbulent": np.arange(n) % 120 < 30}
    inside["calm"] = ~inside["turbulent"]
    truth = np.where(inside["turbulent"], 0.2, 0.1)
    for noise in rng.normal(size=(samples, 2, n)):
        loss_a, loss_b = (pd.Series(x * inside[period]) for x in (noise + [[0], [1]]))
        loss_a += truth * inside[period] + inside[period]
        row = evaluate._test_pair(loss_a, loss_b, inside[period], horizon=1)
        held += row["ci_low"] < truth[inside[period]].mean() < row["ci_high"]
    assert 0.93 < held / samples < 0.98


def test_models_must_forecast_on_the_same_days(forecasts, turbulent):
    with pytest.raises(ValueError, match="same days"):
        compare(forecasts.iloc[1:], turbulent)
    # A model with nothing at all for one horizon must not vanish quietly.
    # Neither must one of its seeds.
    for name, seed in ERRORS:
        rows = forecasts[["model", "seed", "horizon"]]
        gone = (rows == [name, seed, 22]).all(axis=1)
        assert gone.sum() == N_DAYS
        with pytest.raises(ValueError, match="same days"):
            compare(forecasts[~gone], turbulent)


def test_a_period_without_days_is_refused(forecasts, turbulent):
    never = {"A": turbulent["A"] & False}
    with pytest.raises(ValueError, match="no turbulent days"):
        compare(forecasts, never)


def test_the_baseline_must_be_there(forecasts, turbulent):
    with pytest.raises(ValueError, match="baseline"):
        compare(forecasts, turbulent, baseline="other")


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
    build = {name: partial(build_model, name)}
    forecasts = walk_forward("simulated-5", history, build, splits)
    assert len(forecasts) == 4 * 3


def test_each_name_builds_its_own_network():
    """A swapped name would change the answer of the project without an error."""
    pytest.importorskip("torch", reason="needs the neural group")
    networks = {name: build_model(name).network for name in NETWORKS}
    tuned = networks.pop("transformer-tuned")
    assert tuned.func.__name__ == "TransformerNetwork"
    assert tuned.keywords == evaluate.TUNED_SIZE
    built = {name: network.__name__ for name, network in networks.items()}
    assert built == {
        "linear": "LinearNetwork",
        "lstm": "LSTMNetwork",
        "transformer": "TransformerNetwork",
        "transformer-no-return": "TransformerNetwork",
        "transformer-no-variance": "TransformerNetwork",
    }


def test_each_ablation_is_blind_to_the_input_it_lacks():
    """The recent days change in one input at a time, after the fit."""
    pytest.importorskip("torch", reason="needs the neural group")
    history = simulated_histories(1, 300, seed=6)["simulated-6"]
    move = np.log(history["close"] / history["open"])
    # The returns change sign and the variance does not move.
    fallen = history.assign(
        open=1.0, high=np.exp(move.abs()), low=np.exp(-move.abs()), close=np.exp(-move)
    )
    # The variance is four times higher and the scaled return does not move.
    wilder = fallen.assign(
        high=np.exp(2 * move.abs()),
        low=np.exp(-2 * move.abs()),
        close=np.exp(2 * move),
        variance=4 * history["variance"],
    )
    blind = {}
    for name in ("transformer", *FEWER_INPUTS):
        model = build_model(name)
        model.fit(history)
        before = model.predict(history, 1)
        after = [model.predict(table, 1) for table in (fallen, wilder)]
        blind[name] = [value == pytest.approx(before, rel=1e-5) for value in after]
    assert blind == {
        "transformer": [False, False],
        "transformer-no-return": [True, False],
        "transformer-no-variance": [False, True],
    }


def test_each_network_seed_has_its_own_builder():
    pytest.importorskip("torch", reason="needs the neural group")
    builders = model_builders(["lstm", "ewma"], network_seeds=3)
    # The slowest last, whatever the order asked for.
    assert list(builders) == [("ewma", 0), ("lstm", 0), ("lstm", 1), ("lstm", 2)]
    assert isinstance(builders["ewma", 0](), CLASSIC_MODELS["ewma"])
    assert [builders["lstm", seed]().seed for seed in range(3)] == [0, 1, 2]
    # An average has nothing to build.
    trained = set(MODELS) - {"transformer+har-log"}
    assert set(model_builders(MODELS, 1)) == {(name, 0) for name in trained}


def test_an_average_is_the_mean_of_its_two_parts_seed_by_seed():
    dates = pd.bdate_range("2020-01-01", periods=4)
    rng = np.random.default_rng(0)
    keys = [("transformer", 0), ("transformer", 1), ("har-log", 0), ("har", 0)]
    tables = [
        pd.DataFrame(
            {
                "data": "simulated",
                "window": "expanding",
                "asset": asset,
                "date": dates,
                "horizon": horizon,
                "model": model,
                "seed": seed,
                "warnings": 3,
                "forecast": rng.uniform(1, 2, size=len(dates)),
                "realised": np.arange(1.0, len(dates) + 1),
            }
        )
        for asset in ("a", "b")
        for horizon in (1, 5)
        for model, seed in keys
    ]
    run = pd.concat(tables, ignore_index=True)
    both = with_averages(run, ["har", "transformer+har-log", "transformer"])
    pd.testing.assert_frame_equal(both.iloc[: len(run)], run)
    assert set(both["model"]) - set(run["model"]) == {"transformer+har-log"}
    by_key = both.set_index(["model", "seed", "asset", "horizon", "date"]).sort_index()
    assert (by_key.loc["transformer+har-log", "warnings"] == 0).all()
    forecasts = by_key["forecast"]
    for seed in (0, 1):
        mean = (forecasts["transformer", seed] + forecasts["har-log", 0]) / 2
        pd.testing.assert_series_equal(forecasts["transformer+har-log", seed], mean)
    pd.testing.assert_frame_equal(with_averages(run, ["har", "transformer"]), run)


def test_an_average_asks_for_both_parts(capsys):
    with pytest.raises(SystemExit):
        main(["--models", "har", "har-log", "transformer+har-log"])
    assert "add transformer and har-log to --models" in capsys.readouterr().err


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
    assert not results[results["model"] == "ewma"].isna().any(axis=None)
    pairs = pd.read_csv(tmp_path / "run" / "pairs.csv")
    assert len(pairs) == 3 * 3 * 2
    headings = [line for line in report.splitlines() if line.startswith("#")]
    assert len(headings) == 3
    assert all("simulated" in heading for heading in headings)
    assert "say nothing about markets" in report
    assert (
        "volforecast.evaluate --models ewma har --baseline har --network-seeds 1 "
        "--data simulated --window expanding --assets 1 --days 1700 --seed 0`" in report
    )
    assert str(tmp_path) not in report
    assert "simulated data" in capsys.readouterr().out


def test_bitcoin_starts_on_the_first_day_of_the_sample(monkeypatch):
    times = pd.date_range("2016-12-30", "2017-01-04", freq="min", inclusive="left")
    close = 1000 * np.exp(np.random.default_rng(2).normal(scale=1e-3, size=len(times)))
    minutes = pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close}, index=times
    )
    monkeypatch.setattr(evaluate, "load_btcusd", lambda: (minutes, None))
    ((asset, history),) = bitcoin_histories().items()
    assert asset == "BTC/USD"
    assert list(history.index) == list(pd.date_range("2017-01-01", "2017-01-03"))
    # The second day by hand: 288 returns of 5 minutes, the first from its open.
    day = minutes.loc["2017-01-02"]
    prices = np.append(day["open"].iloc[0], day["close"].to_numpy()[4::5])
    assert len(prices) == 289
    expected = (np.diff(np.log(prices)) ** 2).sum()
    assert history["variance"].iloc[1] == pytest.approx(expected)


@pytest.fixture
def pretend_bitcoin(tmp_path, monkeypatch) -> pd.DataFrame:
    """Simulated prices under the name of the real ones, and an empty folder."""
    (history,) = simulated_histories(1, 1700, seed=8).values()
    monkeypatch.setattr(evaluate, "bitcoin_histories", lambda: {"BTC/USD": history})
    monkeypatch.chdir(tmp_path)
    return history


def test_results_on_bitcoin_name_both_authors_and_their_licences(pretend_bitcoin):
    main(["--data", "bitcoin", "--models", "ewma", "har"])
    folder = Path("results/bitcoin/expanding")
    report = (folder / "results.md").read_text(encoding="utf-8")
    for text in (
        "# Results on bitcoin data, expanding window",
        "## BTC/USD, QLIKE (bitcoin data, expanding window)",
        "Zielak (mczielinski), Bitcoin Historical Data, Kaggle",
        "github.com/ff137/bitstamp-btcusd-minute-data",
        "CC BY-SA 4.0",
        "CC BY 4.0",
        "one asset on one exchange",
        "--network-seeds 1 --data bitcoin --window expanding`.",
    ):
        assert text in report
    assert "simulated" not in report.lower()
    for name in ("forecasts", "results", "pairs"):
        assert (pd.read_csv(folder / f"{name}.csv")["data"] == "bitcoin").all()


def test_a_model_added_after_the_first_answer_is_exploratory_on_bitcoin(results):
    def note(data: str, name: str) -> bool:
        renamed = results.replace({"model": {"good": name}}).assign(data=data)
        return f"**Exploratory: `{name}`.**" in to_markdown(renamed, "har", "command")

    for name in ("har-log", "transformer-tuned", "transformer+har-log"):
        assert note("bitcoin", name)
    assert not note("bitcoin", "har-qlike")
    assert not note("simulated", "har-log")


def test_a_model_alone_runs_without_anything_to_compare(pretend_bitcoin):
    main(["--data", "bitcoin", "--models", "ewma", "--baseline", "ewma"])
    folder = Path("results/bitcoin/expanding")
    results = pd.read_csv(folder / "results.csv")
    assert tuple(results.columns) == RESULT_COLUMNS
    assert len(results) == 3 * 3 * 2
    assert results["dm_p_value"].isna().all()
    pairs = pd.read_csv(folder / "pairs.csv")
    assert tuple(pairs.columns) == PAIR_COLUMNS
    assert pairs.empty


def test_since_judges_the_shared_days_together(pretend_bitcoin):
    options = ["--data", "bitcoin", "--models", "ewma", "har"]
    main(options)
    whole = Path("results/bitcoin/expanding")
    before = {path.name: path.read_bytes() for path in whole.iterdir()}
    forecasts = pd.read_csv(whole / "forecasts.csv", parse_dates=["date"])
    made_on = forecasts["date"].drop_duplicates()
    day = made_on.iloc[10]
    options += ["--forecasts", str(whole / "forecasts.csv"), "--since"]
    main([*options, f"{day:%Y-%m-%d}"])

    folder = Path(f"results/bitcoin/expanding-since-{day:%Y-%m-%d}")
    assert {path.name: path.read_bytes() for path in whole.iterdir()} == before
    assert {path.name for path in folder.iterdir()} == {
        "results.csv",
        "pairs.csv",
        "results.md",
    }
    shared = forecasts[forecasts["date"] >= day]
    pairs = pd.read_csv(folder / "pairs.csv", parse_dates=["first_day", "last_day"])
    assert set(pairs["period"]) == {"all"}
    assert (pairs["days"] == len(made_on) - 10).all()
    assert (pairs["first_day"] == day).all()
    assert (pairs["last_day"] == made_on.iloc[-1]).all()
    losses = losses_by_hand(shared, horizon=5)
    row = one_row(pairs, horizon=5, loss="qlike")
    test = diebold_mariano(losses["ewma", 0], losses["har", 0], horizon=5)
    assert row["difference"] == pytest.approx(test.mean_difference)
    assert row["dm_p_value"] == pytest.approx(test.p_value)

    report = (folder / "results.md").read_text(encoding="utf-8")
    assert f"The forecasts were made from {day.day} {day:%B %Y} to " in report
    assert f"--window expanding --since {day:%Y-%m-%d}`" in report
    assert "turbulent" not in report.lower()
    assert "| Days ahead | Model | All (669 days) | 95% interval | Best" in report


def test_since_must_be_a_day_with_a_forecast(pretend_bitcoin, capsys):
    options = ["--data", "bitcoin", "--models", "ewma", "har", "--since"]
    first = pretend_bitcoin.index[999]
    for day in (pretend_bitcoin.index[998], pretend_bitcoin.index[-22]):
        with pytest.raises(SystemExit):
            main([*options, f"{day:%Y-%m-%d}"])
        assert f"from {first:%Y-%m-%d} to" in capsys.readouterr().err
    assert not Path("results").exists()


def test_options_of_simulated_prices_are_refused_on_real_ones(capsys):
    for option in ("--assets", "--days", "--seed"):
        with pytest.raises(SystemExit):
            main(["--data", "bitcoin", option, "1"])
        assert f"{option} is only for simulated prices" in capsys.readouterr().err


def test_the_command_has_the_four_splits_of_the_protocol():
    assert evaluate.SPLITS == {
        "expanding": WalkForward("expanding", 1000, 66),
        "rolling": WalkForward("rolling", 1000, 66),
        "expanding-2000": WalkForward("expanding", 2000, 66),
        "rolling-2000": WalkForward("rolling", 2000, 66),
    }


@pytest.mark.parametrize("folder", ["results/bitcoin/expanding", "anywhere", "."])
def test_git_ignores_the_daily_forecasts(folder):
    """They hold a daily series made from prices that must not be published."""
    root = Path(__file__).parents[1]
    if shutil.which("git") is None or not (root / ".git").exists():
        pytest.skip("not a git checkout")
    for name, status in (("forecasts.csv", 0), ("results.csv", 1)):
        command = ["git", "check-ignore", "-q", f"{folder}/{name}"]
        assert subprocess.run(command, cwd=root).returncode == status


def test_command_needs_the_baseline_among_the_models(capsys):
    with pytest.raises(SystemExit):
        main(["--models", "ewma"])
    assert "add the baseline har" in capsys.readouterr().err
    for option in ("--assets", "--network-seeds", "--processes"):
        with pytest.raises(SystemExit):
            main([option, "0"])
        assert f"{option} must be one or more" in capsys.readouterr().err


def test_forecasts_are_saved_even_if_the_sample_is_too_short_to_test(tmp_path):
    options = ["--models", "ewma", "har", "--assets", "1", "--days", "1060"]
    (tmp_path / "results.md").write_text("from an earlier run", encoding="utf-8")
    with pytest.raises(ValueError, match="too few"):
        main([*options, "--out", str(tmp_path)])
    assert len(pd.read_csv(tmp_path / "forecasts.csv")) == 39 * 3 * 2
    assert not (tmp_path / "results.md").exists()


def test_the_set_column_uses_the_90_percent_level(results):
    for p_value, answer in ((0.0999, "no"), (0.10, "yes"), (0.0, "no")):
        for statistic, shown in (
            ("max", f"{answer} / yes"),
            ("range", f"yes / {answer}"),
        ):
            sets = {"mcs_max_p_value": 0.5, "mcs_range_p_value": 0.5}
            sets[f"mcs_{statistic}_p_value"] = p_value
            report = to_markdown(results.assign(**sets), "har", "command")
            rows = [line.split("|") for line in report.splitlines() if "|" in line]
            assert {row[-2].strip() for row in rows} == {"In the 90% set", "---", shown}


def test_the_report_shows_the_interval_and_the_seeds(results):
    report = to_markdown(results, "har", "command")
    good, fair, har = (
        one_row(results, horizon=1, period="all", loss="qlike", model=name)
        for name in ("good", "fair", "har")
    )
    best, worst = good[["best_seed_loss", "worst_seed_loss"]] - har["mean_loss"]
    interval = f"{good['ci_low']:+.4f} to {good['ci_high']:+.4f}"
    assert f" | {interval} | {best:+.4f} to {worst:+.4f} | " in report
    interval = f"{fair['ci_low']:+.4f} to {fair['ci_high']:+.4f}"
    assert f" | {interval} |  | " in report
    assert "| 1 | har | baseline |  |  | baseline | baseline | " in report


def test_the_report_counts_the_warnings_of_each_model(results):
    report = to_markdown(results, "har", "command")
    assert "Warnings in the whole run: 4 from good." in report
    report = to_markdown(results.assign(warnings=0), "har", "command")
    assert "Warnings in the whole run: none." in report


@pytest.mark.parametrize(("p_value", "shown"), [(0.0004, "<0.001"), (0.0312, "0.031")])
def test_mse_is_shown_relative_to_the_baseline(results, p_value, shown):
    report = to_markdown(results.assign(dm_p_value=p_value), "har", "command")
    row = one_row(results, horizon=1, period="all", loss="mse", model="good")
    baseline = one_row(results, horizon=1, period="all", loss="mse", model="har")
    percentage = row["mean_loss"] / baseline["mean_loss"] - 1
    assert f"| 1 | good | {percentage:+.1%} ({shown}) |" in report


def test_three_seeds_give_the_same_files_twice_and_again_from_the_forecasts(
    tmp_path, monkeypatch
):
    """The transformer end to end, with a short training window to save time."""
    pytest.importorskip("torch", reason="needs the neural group")
    splits = WalkForward("expanding", train_days=250, refit_every=700)
    monkeypatch.setitem(evaluate.SPLITS, "expanding", splits)
    options = ["--models", "transformer", "har", "--network-seeds", "3"]
    options += ["--assets", "1", "--days", "950"]
    main([*options, "--processes", "4", "--out", str(tmp_path / "first")])
    main([*options, "--processes", "2", "--out", str(tmp_path / "second")])
    first, second = (
        {path.name: path.read_bytes() for path in (tmp_path / name).iterdir()}
        for name in ("first", "second")
    )
    assert set(first) == {"forecasts.csv", "results.csv", "pairs.csv", "results.md"}
    assert first == second

    results = pd.read_csv(tmp_path / "first" / "results.csv").set_index("model")
    network, classic = results.loc["transformer"], results.loc["har"]
    assert (network["seeds"] == 3).all()
    assert (network["best_seed_loss"] < network["worst_seed_loss"]).all()
    assert (classic["best_seed_loss"] == classic["worst_seed_loss"]).all()

    saved = str(tmp_path / "first" / "forecasts.csv")
    monkeypatch.setattr("volforecast.evaluate.make_run", None)
    main([*options, "--forecasts", saved, "--out", str(tmp_path / "again")])
    again = {path.name: path.read_bytes() for path in (tmp_path / "again").iterdir()}
    assert again == {name: first[name] for name in again}
    assert set(first) - set(again) == {"forecasts.csv"}
