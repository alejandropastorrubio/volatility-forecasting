import math

import numpy as np
import pandas as pd
import pytest

from volforecast.dm import MAX_TERMS, diebold_mariano
from volforecast.evaluate import compare
from volforecast.hindsight import (
    answers,
    by_year,
    daily_losses,
    garch_scale,
    levels,
    main,
    to_markdown,
)
from volforecast.losses import qlike
from volforecast.runs import RUN_COLUMNS
from volforecast.simulate import simulate_market
from volforecast.types import HORIZONS, make_history
from volforecast.verdict import CLASSIC, against, judge

N_DAYS = 800


@pytest.fixture(scope="module")
def run() -> pd.DataFrame:
    """The five classic models with one seed and the transformer with two.

    Every forecast is the truth times an error that lasts for weeks. HAR is twice
    too high on every day, and exact apart from that.
    """
    rng = np.random.default_rng(3)
    dates = pd.date_range("2019-09-27", periods=N_DAYS)
    truth = 1e-3 * np.exp(rng.normal(size=N_DAYS))
    models = [(name, 0) for name in CLASSIC] + [("transformer", 0), ("transformer", 1)]
    tables = []
    for horizon in HORIZONS:
        realised = truth * rng.chisquare(20, size=N_DAYS) / 20
        for name, seed in models:
            noise = pd.Series(rng.normal(size=N_DAYS)).ewm(alpha=0.05).mean()
            forecast = 2 * truth if name == "har" else truth * np.exp(noise.to_numpy())
            table = pd.DataFrame({"date": dates, "forecast": forecast})
            tables.append(
                table.assign(
                    realised=realised,
                    horizon=horizon,
                    model=name,
                    seed=seed,
                    data="bitcoin",
                    window="expanding",
                    asset="BTC/USD",
                    warnings=0,
                )
            )
    return pd.concat(tables, ignore_index=True)[list(RUN_COLUMNS)]


def test_with_the_cap_the_answers_are_those_of_the_published_tables(run):
    dates = pd.DatetimeIndex(run["date"].unique())
    turbulent = {"BTC/USD": pd.Series(np.arange(N_DAYS) % 160 < 40, index=dates)}
    _, pairs = compare(run, turbulent)
    published = judge(pairs).set_index("horizon")
    tests = against(pairs, "transformer", ["har-qlike"]).droplevel(["asset", "rival"])
    table = answers(run, MAX_TERMS)
    assert table["answer"].to_dict() == published["answer"].to_dict()
    assert table["p_value"].to_dict() == pytest.approx(tests["dm_p_value"].to_dict())


def test_without_the_cap_the_test_uses_more_waves(run):
    losses = daily_losses(run, 1)
    expected = diebold_mariano(
        losses["transformer"], losses["har-qlike"], 1, max_terms=math.inf
    )
    assert expected.degrees_of_freedom == 34  # 0.4 * 800^(2/3)
    table = answers(run, math.inf)
    assert table.loc[1, "p_value"] == pytest.approx(expected.p_value)
    assert table.loc[1, "p_value"] != pytest.approx(answers(run, 12).loc[1, "p_value"])
    assert (table["p_value_holm"] >= table["p_value"]).all()


def test_the_loss_of_a_day_is_the_mean_of_the_seeds(run):
    day = run["date"].iloc[5]
    rows = run[(run["date"] == day) & (run["horizon"] == 5)]
    rows = rows[rows["model"] == "transformer"]
    assert len(rows) == 2
    expected = qlike(rows["realised"].to_numpy(), rows["forecast"].to_numpy()).mean()
    assert daily_losses(run, 5).loc[day, "transformer"] == pytest.approx(expected)


def test_years_add_up_to_all_days(run):
    table = by_year(run)
    assert list(table.index) == ["2019", "2020", "2021", "all days", "all but 2020"]
    days = pd.DatetimeIndex(run["date"].unique()).year.value_counts()
    for horizon in HORIZONS:
        gaps = table[horizon]
        total = sum(gaps[str(year)] * count for year, count in days.items())
        assert gaps["all days"] == pytest.approx(total / N_DAYS)
        others = total - gaps["2020"] * days[2020]
        assert gaps["all but 2020"] == pytest.approx(others / (N_DAYS - days[2020]))


def test_a_forecast_that_is_only_too_high_loses_nothing_at_its_best_level(run):
    """Against a copy of itself at half the height, HAR has only a level error."""
    exact = run[run["model"] == "har"]
    exact = exact.assign(model="exact", forecast=exact["forecast"] / 2)
    table = levels(pd.concat([run, exact]), baseline="exact")
    har = table[table["model"] == "har"]
    # A forecast twice too high costs log(2) + 1/2 - 1 on average.
    assert har["gap"].to_numpy() == pytest.approx(math.log(2) - 0.5, abs=0.02)
    assert har["gap_at_best_level"].to_numpy() == pytest.approx(0, abs=1e-12)
    assert har["forecast_over_realised"].to_numpy() == pytest.approx(2, abs=0.1)


def test_garch_scale_on_a_case_worked_by_hand():
    dates = pd.date_range("2020-01-01", periods=5)
    # Squared returns of 1, 1, 1, 4 and 4, in units of 0.0001.
    close = np.exp([0.01, 0.01, 0.01, 0.02, 0.02])
    history = pd.DataFrame(
        {"open": 1.0, "close": close, "variance": [2e-4, 2e-4, 5e-4, 4e-4, 8e-4]},
        index=dates,
    )
    forecast = np.array([6e-4, 2e-4])
    rows = {"date": dates[2:4], "horizon": 1, "seed": 0}
    realised = history["variance"].iloc[3:].to_numpy()
    run = pd.concat(
        pd.DataFrame(rows).assign(model=name, forecast=k * forecast, realised=realised)
        for name, k in (("garch", 1), ("garch-scaled", 3))
    )
    found = garch_scale(run, history, refits=[1, 2])
    assert found["first"] == pytest.approx(2)  # (2 + 2) / (1 + 1)
    assert found["last"] == pytest.approx(3)  # (2 + 2 + 5) / 3
    assert found["forecast_days"] == pytest.approx(1.5)  # (4 + 8) / (4 + 4)
    assert found["over_squared_returns"] == pytest.approx(1)  # (6 + 2) / (4 + 4)
    # QLIKE changes by log(k) + (1/k - 1) * realised / forecast, on average.
    mean_ratio = (4 / 6 + 8 / 2) / 2
    assert found["gap"] == pytest.approx(math.log(3) - 2 / 3 * mean_ratio)
    expected = math.log(1.5) - 1 / 3 * mean_ratio
    assert found["gap_with_true_ratio"] == pytest.approx(expected)


def test_the_report_says_that_it_is_hindsight(run):
    market = simulate_market(N_DAYS + 300, seed=0)
    prices = market.prices.set_axis(pd.date_range("2019-01-01", periods=N_DAYS + 300))
    variance = (market.intraday_returns**2).sum(axis=1).set_axis(prices.index)
    report = to_markdown(run, make_history(prices, variance), refits=[270, 336])
    assert "none changes the answer" in report
    for heading in ("change to the test", "one year", "level", "scaling GARCH"):
        assert heading in report


def test_command_refuses_any_other_run(run, tmp_path, capsys):
    run.assign(window="rolling").to_csv(tmp_path / "forecasts.csv", index=False)
    with pytest.raises(SystemExit):
        main([str(tmp_path / "forecasts.csv")])
    assert "main run" in capsys.readouterr().err
