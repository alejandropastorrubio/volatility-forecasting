import hashlib

import numpy as np
import pandas as pd
import pytest

from volforecast.download import (
    BTCUSD_FILES,
    MINUTES_PER_DAY,
    RemoteFile,
    clean_minutes,
    daily_prices,
    fetch,
    intraday_returns,
)

START = pd.Timestamp("2024-02-28")


@pytest.fixture
def raw() -> pd.DataFrame:
    """Three days of minutes in the publisher's format, from a random walk."""
    rng = np.random.default_rng(0)
    n = 3 * MINUTES_PER_DAY
    close = 100 * np.exp(rng.normal(scale=1e-3, size=n).cumsum())
    open_ = np.concatenate([[100.0], close[:-1]])
    return pd.DataFrame(
        {
            "timestamp": int(START.timestamp()) + 60 * np.arange(n),
            "open": open_,
            "high": np.maximum(open_, close) * 1.0001,
            "low": np.minimum(open_, close) * 0.9999,
            "close": close,
            "volume": rng.exponential(size=n),
        }
    )


@pytest.fixture
def remote(tmp_path) -> RemoteFile:
    """A file served from disk, so the tests need no network."""
    source = tmp_path / "server" / "prices.csv"
    source.parent.mkdir()
    source.write_text("timestamp\n0\n")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    return RemoteFile("prices.csv", source.as_uri(), digest)


def test_fetch_saves_the_file_and_then_reuses_it(remote, tmp_path):
    path = fetch(remote, tmp_path / "raw")
    assert path.read_text() == "timestamp\n0\n"
    gone = RemoteFile(remote.name, "file:///does/not/exist", remote.sha256)
    assert fetch(gone, tmp_path / "raw") == path


def test_fetch_replaces_a_damaged_copy(remote, tmp_path):
    path = fetch(remote, tmp_path / "raw")
    path.write_text("cut sho")
    assert fetch(remote, tmp_path / "raw").read_text() == "timestamp\n0\n"


def test_fetch_refuses_a_file_that_changed_and_leaves_nothing(remote, tmp_path):
    changed = RemoteFile(remote.name, remote.url, "0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        fetch(changed, tmp_path / "raw")
    assert list((tmp_path / "raw").iterdir()) == []


def test_sources_point_to_a_fixed_commit():
    for file in BTCUSD_FILES:
        assert file.url.startswith("https://")
        assert "/main/" not in file.url
        assert len(file.sha256) == 64


def test_clean_data_gives_an_empty_report(raw):
    minutes, report = clean_minutes(raw)
    assert len(minutes) == len(raw)
    assert (report.repeated, report.bad, report.missing) == (0, 0, 0)
    assert report.incomplete_days.empty
    assert report.stops.empty
    assert report.quiet_by_year.to_dict() == {2024: 0.0}


def test_gaps_and_bad_rows_are_reported_and_their_days_left_out(raw):
    broken = raw.copy()
    broken.loc[5, "high"] = broken.loc[5, "low"] / 2
    broken.loc[6, "close"] = np.nan
    broken.loc[7, "low"] = 0.0
    broken.loc[9, "low"] = broken.loc[9, "high"]
    broken = broken.drop(index=[MINUTES_PER_DAY + 10, MINUTES_PER_DAY + 11])
    minutes, report = clean_minutes(broken)
    assert (report.repeated, report.bad, report.missing) == (0, 4, 2)
    assert list(report.incomplete_days) == list(pd.date_range(START, periods=2))
    assert list(daily_prices(minutes).index) == [START + pd.Timedelta(days=2)]
    assert "2024-02-28, 2024-02-29" in str(report)


def test_stops_are_runs_without_a_trade_whether_filled_or_absent(raw):
    raw.loc[100:158, "volume"] = 0.0  # 59 minutes: too short to report
    raw.loc[200:259, "volume"] = 0.0  # 60 minutes
    raw.loc[1400:1499, "volume"] = 0.0  # 100 minutes across midnight, 20 absent
    _, report = clean_minutes(raw.drop(index=range(1450, 1470)))
    minute = pd.Timedelta(minutes=1)
    expected = {START + 200 * minute: 60, START + 1400 * minute: 100}
    assert report.stops.to_dict() == expected
    assert report.quiet_by_year.loc[2024] == pytest.approx(219 / len(raw))


def test_no_row_of_a_repeated_minute_is_kept(raw):
    minutes, report = clean_minutes(pd.concat([raw, raw.iloc[[3]]]))
    assert (report.repeated, report.missing) == (1, 0)
    assert START + pd.Timedelta(minutes=3) not in minutes.index
    assert list(report.incomplete_days) == [START]


def test_a_day_that_is_absent_altogether_is_reported(raw):
    middle = slice(MINUTES_PER_DAY, 2 * MINUTES_PER_DAY - 1)
    _, report = clean_minutes(raw.drop(index=raw.loc[middle].index))
    assert report.missing == MINUTES_PER_DAY
    assert list(report.incomplete_days) == [START + pd.Timedelta(days=1)]


@pytest.mark.parametrize("bad", [30.0, np.nan])
def test_times_that_are_not_whole_minutes_are_refused(raw, bad):
    raw["timestamp"] = raw["timestamp"].astype(float)
    raw.loc[0, "timestamp"] += bad
    with pytest.raises(ValueError, match="start of a minute"):
        clean_minutes(raw)


def test_order_of_the_rows_does_not_matter(raw):
    expected, _ = clean_minutes(raw)
    shuffled, _ = clean_minutes(raw.sample(frac=1, random_state=0))
    pd.testing.assert_frame_equal(shuffled, expected)


def test_a_day_runs_from_midnight_to_midnight_utc(raw):
    raw.loc[MINUTES_PER_DAY - 1, "high"] = 1000.0  # 23:59 of the first day
    raw.loc[MINUTES_PER_DAY, "low"] = 1.0  # 00:00 of the second
    prices = daily_prices(clean_minutes(raw)[0])
    assert list(prices.index) == list(pd.date_range(START, periods=3))
    first, second = raw.iloc[:MINUTES_PER_DAY], raw.iloc[MINUTES_PER_DAY:]
    assert prices["high"].iloc[0] == 1000.0
    assert prices["low"].iloc[1] == 1.0
    assert prices["high"].iloc[1] < 1000.0
    assert prices["low"].iloc[0] > 1.0
    assert prices["open"].iloc[0] == first["open"].iloc[0]
    assert prices["close"].iloc[0] == first["close"].iloc[-1]
    assert prices["open"].iloc[1] == second["open"].iloc[0]


@pytest.mark.parametrize("step", [1, 5, 30])
def test_intraday_returns_match_a_plain_loop(raw, step):
    minutes, _ = clean_minutes(raw)
    returns = intraday_returns(minutes, step)
    assert returns.shape == (3, MINUTES_PER_DAY // step)
    expected = np.empty(returns.shape)
    for day in range(3):
        rows = raw.iloc[day * MINUTES_PER_DAY : (day + 1) * MINUTES_PER_DAY]
        before = rows["open"].iloc[0]
        for k in range(returns.shape[1]):
            after = rows["close"].iloc[(k + 1) * step - 1]
            expected[day, k] = np.log(after / before)
            before = after
    np.testing.assert_allclose(returns, expected, atol=1e-12)


def test_intraday_returns_add_up_to_the_open_to_close_return(raw):
    minutes, _ = clean_minutes(raw)
    prices = daily_prices(minutes)
    returns = intraday_returns(minutes)
    assert returns.index.equals(prices.index)
    expected = np.log(prices["close"] / prices["open"])
    np.testing.assert_allclose(returns.sum(axis=1), expected, atol=1e-12)


def test_later_minutes_do_not_change_earlier_days(raw):
    end = 2 * MINUTES_PER_DAY
    changed = raw.copy()
    changed.loc[end:, ["open", "high", "low", "close"]] *= 7
    for build in (daily_prices, intraday_returns):
        before = build(clean_minutes(raw)[0]).iloc[:2]
        for other in (raw.iloc[:end], changed):
            after = build(clean_minutes(other)[0]).iloc[:2]
            pd.testing.assert_frame_equal(before, after, check_freq=False)


def test_step_must_divide_the_day(raw):
    with pytest.raises(ValueError, match="step"):
        intraday_returns(clean_minutes(raw)[0], step=7)
