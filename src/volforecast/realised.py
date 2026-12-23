"""Daily variance estimated from intraday prices."""

import numpy as np
import pandas as pd


def realised_variance(bars: pd.DataFrame, every: int = 5) -> pd.Series:
    """Sum of squared log returns inside each day, sampled every few bars.

    ``bars`` has the columns ``open`` and ``close`` and one row per bar, in
    ascending order. Its index holds the time at which each bar starts, so a
    bar belongs to the day in which it starts. Bars labelled by their end would
    put the last one of a day on the next day.

    ``every`` is the number of bars in one return. With one-minute bars, 5
    gives 5-minute returns. Longer returns are noisier. Shorter ones pick up
    more of the noise in traded prices, such as the bounce between bid and ask,
    which pushes the estimate up.

    The first return of a day starts at its open and the last ends at its
    close, even if fewer than ``every`` bars are left, so days can differ in
    length. Missing bars are not detected here: whoever prepares the bars must
    drop or report incomplete days.
    """
    if every < 1:
        raise ValueError("every must be one bar or more")
    _check_bars(bars)
    day = bars.index.normalize()
    by_day = bars.groupby(day)
    position = by_day.cumcount().to_numpy()
    is_last = np.append(day[1:] != day[:-1], True)
    sampled = ((position + 1) % every == 0) | is_last

    end = np.log(bars["close"].to_numpy(dtype=float)[sampled])
    day_open = np.log(by_day["open"].transform("first").to_numpy(dtype=float)[sampled])
    starts_day = position[sampled] < every
    start = np.where(starts_day, day_open, np.roll(end, 1))
    squared = pd.Series((end - start) ** 2, index=day[sampled])
    variance = squared.groupby(level=0).sum()
    return variance.rename("realised_variance").rename_axis(bars.index.name)


def _check_bars(bars: pd.DataFrame) -> None:
    if len(bars) == 0:
        raise ValueError("there are no bars")
    index = bars.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is not None:
        raise ValueError("bars need a timezone-naive DatetimeIndex")
    if not (index.is_unique and index.is_monotonic_increasing):
        raise ValueError("bars must be in ascending order without repeats")
    values = bars[["open", "close"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("bar prices must be positive and finite")
