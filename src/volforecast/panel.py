"""The rule of ``docs/protocol-many-assets.md``: how 50 assets give one answer.

The losses of many assets on one day are not separate evidence, because markets
move together. So nothing here counts assets as if they were independent. The
losses are averaged over the assets first, day by day, and the Diebold-Mariano
test runs on the series that results. However strong the link between two assets,
it is already inside that series.

- ``mean_over_group`` averages the assets of a group.
- ``mean_over_groups`` averages the groups, each with the same weight.
- ``against_rivals`` tests the transformer against each classic model.
- ``decide`` turns those tests into an answer, corrected for the number of cases.
- ``headline`` turns the answers at each horizon into one sentence.

Every loss table here is for one horizon and has one column per model. The rule
lives in code so that nobody has to apply it by hand.
"""

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from volforecast.dm import diebold_mariano
from volforecast.verdict import CHALLENGER, LEVEL, holm

RIVALS = (
    "ewma",
    "har",
    "har-qlike",
    "har-log",
    "har-log-pooled",
    "garch",
    "garch-scaled",
)
"""The classic models. The transformer has to beat all of them to win."""


def mean_over_group(losses: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Average the loss of each model over the assets of a group, day by day.

    ``losses`` has one table per asset, with a row per date. Only the dates that
    every asset has are used, so each asset has the same weight on every day.
    """
    return _mean_on_shared_dates(losses)


def mean_over_groups(groups: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Average the tables of ``mean_over_group``, on the dates that all share.

    Each group counts the same, however many assets it has. With a weight per
    asset, 40 shares that move together would decide the answer for everything.
    """
    return _mean_on_shared_dates(groups)


def _mean_on_shared_dates(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    first, *others = tables.values()
    dates, models = first.index, set(first.columns)
    for table in others:
        if set(table.columns) != models:
            raise ValueError("every table must have the same models")
        dates = dates.intersection(table.index)
    if dates.empty:
        raise ValueError("no date is in every table")
    dates = dates.sort_values()
    aligned = [table.loc[dates, first.columns] for table in tables.values()]
    values = np.mean([table.to_numpy(dtype=float) for table in aligned], axis=0)
    if not np.isfinite(values).all():
        raise ValueError("a loss is missing or infinite")
    return pd.DataFrame(values, index=dates, columns=first.columns)


def against_rivals(
    losses: pd.DataFrame,
    horizon: int,
    rivals: Sequence[str] = RIVALS,
    model: str = CHALLENGER,
) -> pd.DataFrame:
    """Test ``model`` against each rival. One row per rival.

    ``difference`` is the mean loss of ``model`` minus that of the rival: below
    zero, ``model`` is better. ``ci_low`` and ``ci_high`` are its 95% interval, and
    ``p_value`` is two-sided.
    """
    rows = {}
    for rival in rivals:
        test = diebold_mariano(losses[model], losses[rival], horizon)
        quantile = stats.t.isf(LEVEL / 2, test.degrees_of_freedom)
        margin = quantile * test.standard_error
        rows[rival] = {
            "difference": test.mean_difference,
            "ci_low": test.mean_difference - margin,
            "ci_high": test.mean_difference + margin,
            "p_value": test.p_value,
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("rival")


def decide(
    tests: Mapping[object, pd.DataFrame],
    correct: Callable[[Sequence[float]], np.ndarray] = holm,
) -> pd.DataFrame:
    """The answer in each case, corrected for the number of cases.

    ``tests`` has the table of ``against_rivals`` of each case, such as each
    horizon. Its p-values are two-sided. Winning and losing have a direction, so
    each rival gives two one-sided p-values here, and each of the two claims has
    its own 5% chance of being a mistake. In each case:

    - ``win_p_value`` is the largest p-value of "the transformer is better" over
      the rivals. A win needs every rival beaten, so it needs no correction for
      the number of rivals.
    - ``lose_p_value`` is the smallest p-value of "the rival is better" after
      Holm's correction for all rivals.

    ``correct`` then corrects each of the two over the cases. The answer is
    ``wins`` or ``loses`` if the corrected value is below 5%, and ``cannot tell``
    otherwise. Both cannot happen at once: a rival cannot be better and worse. A
    missing number raises ``ValueError``.
    """
    rows = {}
    for case, table in tests.items():
        # max() would skip a missing number, and a win needs every rival beaten.
        if table[["difference", "p_value"]].isna().any(axis=None):
            raise ValueError(f"a difference or a p-value is missing in {case}")
        half = table["p_value"] / 2
        ours_better = half.where(table["difference"] < 0, 1 - half)
        rows[case] = {
            "win_p_value": ours_better.max(),
            "lose_p_value": holm(1 - ours_better).min(),
            "best_rival": table["difference"].idxmax(),
        }
    answers = pd.DataFrame.from_dict(rows, orient="index")
    for side in ("win", "lose"):
        answers[f"{side}_p_value_corrected"] = correct(answers[f"{side}_p_value"])
    answers["answer"] = np.select(
        [
            answers["win_p_value_corrected"] < LEVEL,
            answers["lose_p_value_corrected"] < LEVEL,
        ],
        ["wins", "loses"],
        "cannot tell",
    )
    return answers


def headline(deciding: Sequence[str], groups: Mapping[str, Sequence[str]]) -> str:
    """One sentence from the answers of ``decide``, one per horizon.

    ``deciding`` has those of all groups together, which give the verdict.
    ``groups`` has those of each group on its own. The sentence names every group
    with an answer against the verdict, so a good average cannot hide it.
    """
    wins, loses = "wins" in deciding, "loses" in deciding
    if wins and loses:
        verdict, against = "is better at some horizons and worse at others", ()
    elif wins:
        verdict, against = "is better than the classic models", ("loses",)
    elif loses:
        verdict, against = "is worse than the best classic model", ("wins",)
    else:
        verdict = "cannot be told apart from the best classic model"
        against = ("wins", "loses")
    exceptions = [
        f"it {answer} in {name}"
        for name, answers in groups.items()
        for answer in against
        if answer in answers
    ]
    but = f", but {' and '.join(exceptions)}" if exceptions else ""
    return f"The transformer {verdict}{but}."


def false_discovery(p_values: Sequence[float]) -> np.ndarray:
    """Benjamini and Hochberg's correction, in the order given.

    Among the cases below 5% after it, at most 5% are expected to be mistakes. It
    is for counting assets, where Holm's correction for 50 would find very few.
    """
    return stats.false_discovery_control(np.asarray(p_values, dtype=float))
