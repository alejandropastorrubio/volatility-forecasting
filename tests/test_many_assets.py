"""The command on simulated assets."""

import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch", reason="needs uv run --group neural")

from volforecast import many_assets  # noqa: E402
from volforecast.dm import diebold_mariano  # noqa: E402
from volforecast.losses import qlike  # noqa: E402
from volforecast.many_assets import (  # noqa: E402
    EVERY_ASSET,
    EVERYTHING,
    INSIDE,
    MODELS,
    analyse,
    make_forecasts,
    read_forecasts,
    simulated_groups,
    to_markdown,
    volare_groups,
)
from volforecast.panel import RIVALS  # noqa: E402
from volforecast.runs import forecast_days  # noqa: E402
from volforecast.splits import WalkForward  # noqa: E402
from volforecast.targets import forward_mean_variance  # noqa: E402
from volforecast.types import HORIZONS  # noqa: E402

ROOT = Path(__file__).parents[1]
SPLITS = WalkForward("expanding", train_days=260, refit_every=30)
SEEDS = 2
NETWORKS = ("linear", "lstm", "transformer")
KEYS = [
    (name, seed) for name in MODELS for seed in range(SEEDS if name in NETWORKS else 1)
]


@pytest.fixture(scope="module")
def few_days():
    return simulated_groups(n_days=330)


@pytest.fixture(scope="module")
def folder(few_days, tmp_path_factory):
    """Real models on a few days. Every network is the linear one, to save time."""
    folder = tmp_path_factory.mktemp("run") / "forecasts"
    with pytest.MonkeyPatch.context() as patch:
        linear = dict.fromkeys(NETWORKS, ("neural", "LinearNetwork"))
        patch.setattr(many_assets, "NETWORKS", linear)
        make_forecasts(few_days, SPLITS, SEEDS, folder, processes=2)
    return folder


@pytest.fixture(scope="module")
def groups():
    return simulated_groups(n_days=960)


@pytest.fixture(scope="module")
def read(groups):
    """Made-up forecasts on many days, because the tests need them."""
    rng = np.random.default_rng(0)
    tables = {}
    for histories in groups.values():
        for asset, history in histories.items():
            days = forecast_days(history, SPLITS)
            tables[asset] = {}
            for horizon in HORIZONS:
                target = forward_mean_variance(history["variance"], horizon).loc[days]
                level = target.rolling(20, min_periods=1).mean()
                table = {
                    key: level * np.exp(rng.normal(scale=0.3, size=len(days)))
                    for key in KEYS
                } | {("realised", 0): target}
                tables[asset][horizon] = pd.DataFrame(table).rename_axis(
                    columns=["model", "seed"]
                )
    return tables, pd.Series(0, index=list(MODELS))


@pytest.fixture(scope="module")
def found(groups, read):
    return analyse(groups, *read, SPLITS)


def test_every_model_seed_and_asset_is_there(few_days, folder):
    tables, warned = read_forecasts(few_days, SPLITS, SEEDS, folder)
    assets = [asset for histories in few_days.values() for asset in histories]
    assert list(tables) == assets
    # Six models of one asset, a pooled one and three networks with two seeds.
    assert len(list(folder.iterdir())) == 6 * len(assets) + (1 + 3 * SEEDS) * 3
    assert not list(folder.glob("unfinished*"))
    for table in tables.values():
        for horizon in HORIZONS:
            names = set(table[horizon].columns.unique("model"))
            assert names == {*MODELS, "realised"}
            assert len(table[horizon].columns) == 7 + 3 * SEEDS + 1
            assert np.isfinite(table[horizon].to_numpy()).all()
    assert set(warned.index) == set(MODELS)


def test_the_answer_follows_from_the_forecasts(groups, read, found):
    """The deciding difference, worked out again from the files."""
    tables, _ = read
    horizon, rival = 5, "har-log"
    of_groups = []
    for histories in groups.values():
        gaps = []
        for asset in histories:
            table = tables[asset][horizon]
            realised = table["realised", 0]
            ours = [qlike(realised, table["transformer", s]) for s in range(SEEDS)]
            gaps.append(sum(ours) / SEEDS - qlike(realised, table[rival, 0]))
        of_groups.append(sum(gaps) / len(gaps))
    daily = sum(of_groups) / len(of_groups)
    expected = diebold_mariano(daily, 0 * daily, horizon)
    tests = found["tests"].set_index(["scope", "period", "loss", "horizon", "rival"])
    row = tests.loc[(EVERYTHING, "all", "qlike", horizon, rival)]
    assert row["difference"] == pytest.approx(expected.mean_difference)
    assert row["p_value"] == pytest.approx(expected.p_value)
    assert row["days"] == len(daily)


def test_the_periods_add_up_to_the_whole(found):
    keys = ["scope", "loss", "horizon", "rival", "period"]
    tests = found["tests"].set_index(keys).sort_index()
    for scope in ("stocks", EVERYTHING):
        parts = tests["difference"].loc[scope, "qlike", 1, "garch"]
        # With a quarter of the days in the turbulent part of each asset.
        whole = 0.75 * parts["calm"] + 0.25 * parts["turbulent"]
        assert parts["all"] == pytest.approx(whole, rel=0.02, abs=1e-4)


def test_mse_does_not_depend_on_the_units_of_an_asset(groups, read):
    tables, _ = read
    table = next(iter(tables.values()))[1]
    inside = pd.Series(True, index=table.index)
    first = many_assets.losses_of(table, "mse", inside)
    second = many_assets.losses_of(table * 1e4, "mse", inside)
    pd.testing.assert_frame_equal(first, second)
    assert (first[INSIDE, 0] == 1).all()


def test_answers_cover_every_case_of_the_protocol(groups, found):
    answers = found["answers"]
    assets = [asset for histories in groups.values() for asset in histories]
    scopes = [EVERYTHING, *groups, EVERY_ASSET, *(f"without {a}" for a in assets)]
    expected = {(scope, h) for scope in [*scopes, *assets] for h in HORIZONS}
    assert set(zip(answers["scope"], answers["horizon"], strict=True)) == expected
    assert len(answers) == len(expected)
    assert set(answers["answer"]) <= {"wins", "loses", "cannot tell"}


def test_only_the_classic_models_decide(groups, read, found):
    """A network that beats the transformer does not make it lose."""
    tables, warned = read
    changed = {
        asset: {horizon: table.copy() for horizon, table in of_asset.items()}
        for asset, of_asset in tables.items()
    }
    for of_asset in changed.values():
        for table in of_asset.values():
            for seed in range(SEEDS):
                table["lstm", seed] = table["realised", 0].clip(lower=1e-12)
    again = analyse(groups, changed, warned, SPLITS)
    pd.testing.assert_frame_equal(again["answers"], found["answers"])
    lstm = again["tests"].query("rival == 'lstm' and period == 'all' and loss == 'mse'")
    assert (lstm["difference"] > 0).all()


def test_the_report_says_what_the_tables_say(groups, found):
    text = to_markdown(found, groups, "simulated", "expanding", "the command")
    assert "Simulated prices" in text and "`the command`" in text
    assert "**The transformer " in text
    answers = found["answers"].set_index(["scope", "horizon"])
    gaps = found["assets"].set_index(["horizon", "rival"])["difference"].sort_index()
    for horizon in HORIZONS:
        rival = answers.loc[(EVERYTHING, horizon), "best_rival"]
        larger = sum(gap > 0 for gap in gaps.loc[(horizon, rival)])
        days = "1 day" if horizon == 1 else f"{horizon} days"
        assert f"{larger} of 7 at {days} (`{rival}`)" in text
    for horizon in HORIZONS:
        words = many_assets.WORDS[answers.loc[(EVERYTHING, horizon), "answer"]]
        assert f"| {horizon} | {words} |" in text
    for name in (*RIVALS, "linear", "lstm"):
        assert f"`{name}`" in text
    assert "nan" not in text


def test_keep_runs_only_what_is_missing(few_days, folder, tmp_path, monkeypatch):
    linear = dict.fromkeys(NETWORKS, ("neural", "LinearNetwork"))
    monkeypatch.setattr(many_assets, "NETWORKS", linear)
    copy = tmp_path / "forecasts"
    copy.mkdir()
    for path in folder.iterdir():
        (copy / path.name).write_bytes(path.read_bytes())
    missing = copy / "transformer-seed-1-forex.csv.gz"
    missing.unlink()
    times = {path: path.stat().st_mtime_ns for path in copy.iterdir()}
    make_forecasts(few_days, SPLITS, SEEDS, copy, processes=1, keep=True)
    assert missing.exists()
    assert all(path.stat().st_mtime_ns == time for path, time in times.items())
    first, _ = read_forecasts(few_days, SPLITS, SEEDS, folder)
    again, _ = read_forecasts(few_days, SPLITS, SEEDS, copy)
    for asset, table in first.items():
        pd.testing.assert_frame_equal(again[asset][1], table[1])


def test_an_earlier_run_is_not_deleted(few_days, folder):
    before = sorted(folder.iterdir())
    with pytest.raises(FileExistsError, match="--keep"):
        make_forecasts(few_days, SPLITS, SEEDS, folder, processes=1)
    assert sorted(folder.iterdir()) == before


@pytest.mark.parametrize("out", ["results/volare/expanding", "somewhere/else"])
def test_git_ignores_the_forecasts_and_not_the_tables(out):
    """The forecasts hold the realised variance of each day, which is not ours."""

    def ignored(path):
        command = ["git", "check-ignore", "--quiet", path]
        return subprocess.run(command, cwd=ROOT).returncode == 0

    assert ignored(f"{out}/forecasts/har-seed-0-AAPL.csv.gz")
    assert not ignored(f"{out}/tests.csv")


def test_files_from_another_run_are_refused(few_days, folder):
    other = WalkForward("expanding", train_days=270, refit_every=30)
    with pytest.raises(ValueError, match="on every day"):
        read_forecasts(few_days, other, SEEDS, folder)
    changed = {
        name: {a: h.assign(variance=2 * h["variance"]) for a, h in histories.items()}
        for name, histories in few_days.items()
    }
    with pytest.raises(ValueError, match="other values"):
        read_forecasts(changed, SPLITS, SEEDS, folder)


def test_broken_days_leave_the_table(monkeypatch, groups):
    history = groups["stocks"]["simulated-0"].copy()
    low, variance = (history.columns.get_loc(name) for name in ("low", "variance"))
    history.iloc[[5, 9], low] *= 0.6
    # On the first day the jump is in the variance too. On the second it is not.
    history.iloc[5, variance] = 2 * np.log(0.6) ** 2

    report = SimpleNamespace(assets=pd.DataFrame({"days": [900]}, index=["x"]))
    monkeypatch.setattr(
        many_assets, "load_volare", lambda: ({"x": history}, {"stocks": report})
    )
    kept = volare_groups()["stocks"]["x"]
    assert list(history.index.difference(kept.index)) == [history.index[5]]
