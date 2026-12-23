"""Download one-minute BTC/USD prices and turn them into the shared price table.

    uv run python -m volforecast.download

downloads two files (150 MB) into ``data/raw/``, which git ignores, and prints
what is missing or wrong in them. ``docs/data-sources.md`` explains the choice of
source, its licence and what has not been checked about it.

The files come from a fixed commit and must match the SHA-256 recorded here, so
every run uses the same prices.

A day runs from midnight to midnight UTC. A day is used only if all its 1,440
minutes are present and valid. Other days are left out and reported, never
filled in. The publisher has already filled minutes without trades with a flat
price and zero volume: they count as valid here, and the report says how many
there are and when trading stopped for an hour or more.
"""

import argparse
import hashlib
import os
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from volforecast.types import PRICE_COLUMNS, check_prices

RAW_DIR = Path("data/raw")
SAMPLE_START = pd.Timestamp("2017-01-01")
"""First day of the main sample. In every year before 2017, at least 24% of the
minutes have no trade. Fixed before any model was run on these prices."""

MINUTES_PER_DAY = 24 * 60
STOP_MINUTES = 60
"""A run of this many minutes without a trade is reported as a stop."""


@dataclass(frozen=True)
class RemoteFile:
    """A file to download, the name to save it under and its SHA-256."""

    name: str
    url: str
    sha256: str


_COMMIT = "5c8865a1954bcf3cbf0df64189fae1b21525aefc"
_DATA = (
    "https://raw.githubusercontent.com/ff137/bitstamp-btcusd-minute-data/"
    f"{_COMMIT}/data"
)
BTCUSD_FILES = (
    RemoteFile(
        "btcusd_history.csv.gz",
        f"{_DATA}/historical/btcusd_bitstamp_1min_2012-2025.csv.gz",
        "1be152060b39327b669cbed236eeb283191fadaf3862f76c1e974be54ceb1a20",
    ),
    RemoteFile(
        "btcusd_updates.csv",
        f"{_DATA}/updates/btcusd_bitstamp_1min_latest.csv",
        "d082dabb8ba944d5c12f481c240f8c42b4c24c07b32c85b1c3469b9d148ed846",
    ),
)


@dataclass(frozen=True)
class Report:
    """What was found in the minutes, before anything was left out.

    ``stops`` holds the length in minutes of every run of ``STOP_MINUTES`` or
    more without a trade, indexed by its first minute.
    """

    rows: int
    first: pd.Timestamp
    last: pd.Timestamp
    repeated: int
    bad: int
    missing: int
    incomplete_days: pd.DatetimeIndex
    quiet_by_year: pd.Series
    stops: pd.Series

    def __str__(self) -> str:
        days = ", ".join(f"{day:%Y-%m-%d}" for day in self.incomplete_days[:20])
        if len(self.incomplete_days) > 20:
            days += ", ..."
        lines = [
            f"rows: {self.rows:,} from {self.first} to {self.last} UTC",
            f"repeated minutes: {self.repeated:,}",
            f"rows with missing or contradictory prices: {self.bad:,}",
            f"minutes absent between the first and the last: {self.missing:,}",
            f"days left out as incomplete: {len(self.incomplete_days):,} {days}",
            "by year: share of minutes without a trade, stops of an hour or more",
        ]
        stops_by_year = self.stops.groupby(self.stops.index.year).size()
        for year, share in self.quiet_by_year.items():
            lines.append(f"  {year}: {share:6.1%} {stops_by_year.get(year, 0):6,}")
        return "\n".join(lines)


def fetch(file: RemoteFile, raw_dir: Path = RAW_DIR) -> Path:
    """Download a file unless a correct copy is there. Refuse a wrong SHA-256."""
    target = raw_dir / file.name
    if target.exists() and _sha256(target) == file.sha256:
        return target
    raw_dir.mkdir(parents=True, exist_ok=True)
    # Save under another name first, so a broken download never looks finished.
    handle, name = tempfile.mkstemp(dir=raw_dir, prefix=f"{file.name}.")
    partial = Path(name)
    try:
        with (
            os.fdopen(handle, "wb") as output,
            urllib.request.urlopen(file.url, timeout=60) as response,
        ):
            shutil.copyfileobj(response, output)
        found = _sha256(partial)
        if found != file.sha256:
            raise ValueError(
                f"{file.url} has SHA-256 {found}, expected {file.sha256}. "
                "The file changed or the download was cut short."
            )
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def load_btcusd(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, Report]:
    """Download BTC/USD if needed and return its valid minutes and the report."""
    paths = [fetch(file, raw_dir) for file in BTCUSD_FILES]
    return clean_minutes(pd.concat([pd.read_csv(path) for path in paths]))


def clean_minutes(raw: pd.DataFrame) -> tuple[pd.DataFrame, Report]:
    """Index minutes by time, leave out what is wrong and report it.

    ``raw`` has the columns ``timestamp`` (Unix seconds at the start of the
    minute), ``open``, ``high``, ``low``, ``close`` and ``volume``. If a minute
    is repeated, none of its rows is kept: there is no way to know which is right.
    """
    columns = ["timestamp", *PRICE_COLUMNS, "volume"]
    if raw.empty or not set(columns) <= set(raw.columns):
        raise ValueError(f"expected rows with the columns {columns}")
    minutes = raw[columns].astype(float)
    seconds = minutes.pop("timestamp")
    if not (np.isfinite(seconds) & (seconds % 60 == 0)).all():
        raise ValueError("every timestamp must be the start of a minute")
    minutes.index = pd.to_datetime(seconds.astype("int64").to_numpy(), unit="s")
    minutes = minutes.sort_index()

    repeated = minutes.index.duplicated(keep=False)
    bad = _is_bad(minutes)
    valid = minutes[~(repeated | bad)]

    first, last = minutes.index[0], minutes.index[-1]
    every_minute = pd.date_range(first, last, freq="min")
    all_days = pd.date_range(first.normalize(), last.normalize(), freq="D")
    per_day = valid.groupby(valid.index.normalize()).size()
    per_day = per_day.reindex(all_days, fill_value=0)
    # A minute that is absent has no trade either.
    traded = every_minute.isin(minutes.index[minutes["volume"] > 0])
    quiet = pd.Series(~traded, index=every_minute)
    report = Report(
        rows=len(minutes),
        first=first,
        last=last,
        repeated=minutes.index[repeated].nunique(),
        bad=int(bad.sum()),
        missing=len(every_minute) - minutes.index.nunique(),
        incomplete_days=all_days[per_day < MINUTES_PER_DAY],
        quiet_by_year=quiet.groupby(every_minute.year).mean(),
        stops=_find_stops(quiet),
    )
    return valid, report


def daily_prices(minutes: pd.DataFrame) -> pd.DataFrame:
    """Daily open, high, low and close of every complete day."""
    complete = _complete_days(minutes)
    prices = complete.groupby(complete.index.normalize()).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    )
    return check_prices(prices)


def intraday_returns(minutes: pd.DataFrame, step: int = 5) -> pd.DataFrame:
    """Log returns over ``step`` minutes: one row per complete day.

    Same layout as ``simulate.SimulatedMarket.intraday_returns``. The first
    return starts at the day's open, so each row adds up to that day's
    open-to-close return and nothing crosses midnight.
    """
    if step < 1 or MINUTES_PER_DAY % step:
        raise ValueError("step must divide the 1,440 minutes of a day")
    complete = _complete_days(minutes)
    days = complete.index[::MINUTES_PER_DAY].normalize()
    close = np.log(complete["close"].to_numpy()).reshape(len(days), MINUTES_PER_DAY)
    open_ = np.log(complete["open"].to_numpy()[::MINUTES_PER_DAY])
    ends = np.column_stack([open_, close[:, step - 1 :: step]])
    return pd.DataFrame(np.diff(ends, axis=1), index=days)


def _complete_days(minutes: pd.DataFrame) -> pd.DataFrame:
    index = minutes.index
    if not (index.is_unique and index.is_monotonic_increasing):
        raise ValueError("minutes must be unique and in ascending order")
    size = pd.Series(1, index=index).groupby(index.normalize()).transform("size")
    return minutes[(size == MINUTES_PER_DAY).to_numpy()]


def _is_bad(minutes: pd.DataFrame) -> np.ndarray:
    prices = minutes[list(PRICE_COLUMNS)].to_numpy()
    open_, high, low, close = prices.T
    consistent = (high >= np.maximum(open_, close)) & (low <= np.minimum(open_, close))
    return ~(np.isfinite(prices).all(axis=1) & (prices > 0).all(axis=1) & consistent)


def _find_stops(quiet: pd.Series) -> pd.Series:
    """Length of each long run of quiet minutes. ``quiet`` has every minute."""
    edges = np.diff(np.concatenate([[0], quiet.to_numpy(dtype=int), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    stops = pd.Series(ends - starts, index=quiet.index[starts], name="minutes")
    return stops[stops >= STOP_MINUTES]


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download BTC/USD and check it.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    minutes, report = load_btcusd(parser.parse_args().raw_dir)
    print(report)
    prices = daily_prices(minutes)
    sample = prices[SAMPLE_START:]
    longest = report.stops[SAMPLE_START:].nlargest(1)
    print(f"complete days: {len(prices):,}")
    print(
        f"main sample: {len(sample):,} days, "
        f"{sample.index[0]:%Y-%m-%d} to {sample.index[-1]:%Y-%m-%d}, "
        f"longest stop {longest.iloc[0]:,} minutes from {longest.index[0]}"
    )


if __name__ == "__main__":
    main()
