from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch", reason="needs the neural group")

from volforecast import evaluate, sizes  # noqa: E402
from volforecast.splits import WalkForward  # noqa: E402

TWO_SIZES = [(8, 1), (16, 2)]


@pytest.fixture(scope="module")
def histories() -> dict[str, pd.DataFrame]:
    return evaluate.simulated_histories(1, 420, seed=0)


@pytest.fixture
def quick(monkeypatch) -> None:
    """300 days in place of 1,000, and one fit per size and seed."""
    monkeypatch.setattr(sizes, "DAYS", 300)
    monkeypatch.setattr(sizes, "SPLITS", WalkForward("expanding", 200, 100))


def test_no_day_that_judges_the_models_reaches_the_choice(histories, quick):
    """Every value after the first days changes, and no number of the table does."""
    ((asset, history),) = histories.items()
    changed = history.copy()
    changed.iloc[300:] *= 7
    before, after = (
        sizes.judge_sizes({asset: table}, "simulated", 2, TWO_SIZES, seeds=1)
        for table in (history, changed)
    )
    pd.testing.assert_frame_equal(before, after, check_exact=True)
    assert (before["last_day"] == history.index[299]).all()
    assert (before["days"] == 300 - 199 - 22).all()
    # The check can see a leak: one day earlier does change the numbers.
    changed.iloc[299:] *= 7
    leaked = sizes.judge_sizes({asset: changed}, "simulated", 2, TWO_SIZES, seeds=1)
    assert not np.isclose(leaked["qlike"], before["qlike"], rtol=1e-9).any()


def test_the_choice_ends_where_the_main_results_start():
    history = evaluate.simulated_histories(1, 1100, seed=0)["simulated-0"]
    first_forecast = evaluate.forecast_days(history, evaluate.SPLITS["expanding"])[0]
    assert history.index[sizes.DAYS - 1] == first_forecast


def test_the_best_size_is_first_and_each_size_is_its_own(histories, quick):
    table = sizes.judge_sizes(histories, "simulated", 2, TWO_SIZES, seeds=2)
    assert table["qlike"].is_monotonic_increasing
    by_horizon = table[["qlike_1", "qlike_5", "qlike_22"]]
    np.testing.assert_allclose(table["qlike"], by_horizon.mean(axis=1))
    assert table["qlike"].nunique() == 2
    parameters = table.set_index(["width", "layers"])["parameters"]
    # The second is the size of the main results, as the write-up says.
    assert parameters.to_dict() == {(8, 1): 1195, (16, 2): 5635}


def test_the_tuned_transformer_has_the_size_that_won():
    folder = Path(__file__).parents[1] / "results" / "bitcoin" / "exploratory"
    table = pd.read_csv(folder / "sizes.csv")
    assert set(zip(table["width"], table["layers"], strict=True)) == set(sizes.SIZES)
    assert (table["last_day"] == "2019-09-27").all() and (table["seeds"] == 5).all()
    best = table.loc[table["qlike"].idxmin()]
    assert evaluate.TUNED_SIZE == {"width": best["width"], "n_layers": best["layers"]}
