"""Download daily prices and realised variance of 50 assets from VOLARE.

    uv run python -m volforecast.volare

logs in, downloads three ZIP files (43 MB) into ``data/raw/volare/``, which git
ignores, and prints what is missing or odd in them. The login comes from the
environment variables ``VOLARE_USERNAME`` and ``VOLARE_PASSWORD``. Without them,
files that are already in the folder still load. ``docs/data-sources.md`` says
what the terms allow and what a day is in each group.

VOLARE replaces its files every month and offers only the last version. So that
every run uses the same data, days after ``SAMPLE_END`` are left out, and the
rest must match a fingerprint recorded here. A new month therefore changes
nothing, and a correction of old days is refused until somebody looks at it.

Rows that cannot be right are left out and counted. Days that look broken but
could be real are reported and kept: which ones to use is for the protocol to
say, not for the code that reads them.

A server can repeat a login in its answer, and a download link is itself a key
for 15 minutes. So no error here quotes an address, an answer or the error
underneath it.
"""

import argparse
import hashlib
import http.client
import json
import os
import shutil
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from volforecast.types import PRICE_COLUMNS, make_history

RAW_DIR = Path("data/raw/volare")
SAMPLE_END = pd.Timestamp("2026-11-30")
"""Last day used. Fixed before any model was run on these files."""

SITE = "https://volare.unime.it"
USERNAME_VARIABLE = "VOLARE_USERNAME"
PASSWORD_VARIABLE = "VOLARE_PASSWORD"

MAX_TABLE_BYTES = 500_000_000
"""No table is read if it says it is larger than this. The largest has 76 MB."""

SPIKE = 0.25
"""A day is reported if its high or low is this far, in logs, beyond both its open
and its close. Chosen by looking at the files: the smallest of the 13 days found is
at 0.28, and the next one, Boeing on 17 March 2020, is a real move of 0.20."""

QUIET = 0.05
"""A day is reported as quiet if its variance is under this share of the usual one."""
USUAL_DAYS = 22

_COLUMNS = {
    "date": "date",
    "symbol": "asset",
    "asset_type": "group",
    "open_price": "open",
    "high_price": "high",
    "low_price": "low",
    "close_price": "close",
    "rv5": "variance",
}
"""Columns that are read, and what they are called here. ``rv5`` is the sum of
squared 5-minute returns, the measure that ``realised.py`` computes."""


class VolareError(Exception):
    """VOLARE did not give the files, or they are not what was recorded."""


@dataclass(frozen=True)
class Source:
    """One file: its group of assets, and the fingerprint of what is used from it."""

    group: str
    assets: tuple[str, ...]
    fingerprint: str

    @property
    def file_name(self) -> str:
        return f"realized_variance_{self.group}.zip"


SOURCES = (
    Source(
        "stocks",
        (
            *("AAPL", "ADBE", "AMD", "AMGN", "AMZN", "AXP", "BA", "CAT", "CRM", "CSCO"),
            *("CVX", "DIS", "GE", "GOOGL", "GS", "HD", "HON", "IBM", "JNJ", "JPM"),
            *("KO", "MCD", "META", "MMM", "MRK", "MSFT", "NFLX", "NKE", "NVDA", "ORCL"),
            *("PG", "PM", "SHW", "TRV", "TSLA", "UNH", "V", "VZ", "WMT", "XOM"),
        ),
        "1ba8672ade0b9b47ec6b406b8ce521c95ffe9777cfc4158ca5b8b9753d03e657",
    ),
    Source(
        "futures",
        ("C", "CL", "ES", "GC", "NG"),
        "3291258ad4e00e01e4b311c06ea199f1f0977074ec8e3737797cd2ee36f8ce57",
    ),
    Source(
        "forex",
        ("AUDUSD", "EURUSD", "GBPUSD", "USDCAD", "USDJPY"),
        "2025c55ed307fcfbe8792ca2114ded0eb48cecdaec25292097145479f95bd948",
    ),
)


@dataclass(frozen=True)
class Report:
    """What was found in one file.

    ``assets`` has one row per asset: its days, the first and the last, the days
    that another asset of the group has and it does not, its longest gap in
    calendar days, and the day with the largest variance, with its share of the
    sum over all days. ``spikes`` and ``quiet`` are what ``find_spikes`` and
    ``find_quiet_days`` give, for every asset.
    """

    group: str
    last_in_file: pd.Timestamp
    left_out_as_later: int
    absent_assets: tuple[str, ...]
    unknown_assets: tuple[str, ...]
    repeated: int
    bad: int
    assets: pd.DataFrame
    spikes: pd.DataFrame
    quiet: pd.DataFrame
    fingerprint: str
    as_recorded: bool

    def __str__(self) -> str:
        columns = {
            "days": "{:,}".format,
            "first": "{:%Y-%m-%d}".format,
            "last": "{:%Y-%m-%d}".format,
            "largest_day": "{:%Y-%m-%d}".format,
            "its_share": "{:.1%}".format,
        }
        lines = [
            f"{self.group}: {self.assets['days'].sum():,} rows used, file up to "
            f"{self.last_in_file:%Y-%m-%d}",
            f"rows after {SAMPLE_END:%Y-%m-%d}, left out: {self.left_out_as_later:,}",
            f"assets expected and absent: {', '.join(self.absent_assets) or 'none'}",
            f"assets not expected: {', '.join(self.unknown_assets) or 'none'}",
            f"asset and day repeated, left out: {self.repeated:,}",
            f"rows with missing or contradictory values, left out: {self.bad:,}",
            self.assets.to_string(formatters=columns),
            f"days with a high or low far beyond open and close: {len(self.spikes)}",
        ]
        for spike in self.spikes.itertuples():
            reaches = "is also in" if spike.in_variance else "is not in"
            lines.append(
                f"  {spike.asset} {spike.date:%Y-%m-%d}: {spike.side} "
                f"{spike.size:.2f} beyond, {reaches} the variance"
            )
        lines.append(
            f"days with under {QUIET:.0%} of the usual variance: {len(self.quiet)}"
        )
        for day in self.quiet.itertuples():
            lines.append(f"  {day.asset} {day.date:%Y-%m-%d}: {day.of_usual:.1%}")
        same = "are the ones" if self.as_recorded else "are NOT the ones"
        lines.append(f"values up to {SAMPLE_END:%Y-%m-%d} {same} recorded, SHA-256")
        lines.append(f"  {self.fingerprint}")
        return "\n".join(lines)


def load_volare(
    raw_dir: Path = RAW_DIR, sources: tuple[Source, ...] = SOURCES
) -> tuple[dict[str, pd.DataFrame], dict[str, Report]]:
    """Return the history of each asset and a report on each group.

    Downloads the files that are not in ``raw_dir``. Refuses values that differ
    from the recorded ones.
    """
    histories, reports = _load(raw_dir, sources)
    for report in reports.values():
        if not report.as_recorded:
            raise VolareError(
                f"the {report.group} up to {SAMPLE_END:%Y-%m-%d} are not the ones "
                "recorded, so older results cannot be repeated with them. "
                "docs/data-sources.md says what to do"
            )
    return histories, reports


def _load(
    raw_dir: Path, sources: tuple[Source, ...]
) -> tuple[dict[str, pd.DataFrame], dict[str, Report]]:
    fetch(raw_dir, sources)
    histories, reports = {}, {}
    for source in sources:
        table = read_archive(raw_dir / source.file_name)
        group, reports[source.group] = clean(table, source)
        histories |= group
    return histories, reports


def fetch(raw_dir: Path = RAW_DIR, sources: tuple[Source, ...] = SOURCES) -> None:
    """Download the files that are absent or damaged. Log in only if there are any."""
    wanted = [s for s in sources if not _is_archive(raw_dir / s.file_name)]
    if not wanted:
        return
    token = _log_in()
    raw_dir.mkdir(parents=True, exist_ok=True)
    for source in wanted:
        _download(source, token, raw_dir / source.file_name)


def read_archive(path: Path) -> pd.DataFrame:
    """Read the only table in a ZIP file, without extracting anything to disk."""
    with zipfile.ZipFile(path) as archive:
        with archive.open(_find_table(archive)) as file:
            table = pd.read_csv(file)
    missing = set(_COLUMNS) - set(table.columns)
    if missing:
        raise VolareError(f"{path.name} lacks the columns {sorted(missing)}")
    table = table[list(_COLUMNS)].rename(columns=_COLUMNS)
    if table[["date", "asset"]].isna().any(axis=None):
        raise VolareError(f"{path.name} has a row without its asset or its day")
    table["date"] = pd.to_datetime(table["date"], format="%Y-%m-%d")
    return table


def clean(
    table: pd.DataFrame, source: Source
) -> tuple[dict[str, pd.DataFrame], Report]:
    """Split a table by asset, leave out rows that cannot be right, and report.

    If an asset has a day twice, neither row is kept: there is no way to know
    which is right.
    """
    if table.empty or set(table["group"]) != {source.group}:
        raise VolareError(f"the file of {source.group} holds something else")
    last_in_file = table["date"].max()
    found = set(table["asset"])
    known = table[table["asset"].isin(source.assets)]
    used = known[known["date"] <= SAMPLE_END].sort_values(["asset", "date"])

    repeated = used.duplicated(["asset", "date"], keep=False)
    bad = _is_bad(used)
    valid = used[~(repeated | bad)]
    histories = {}
    for asset, rows in valid.groupby("asset"):
        rows = rows.set_index("date")
        histories[asset] = make_history(rows[list(PRICE_COLUMNS)], rows["variance"])
    if not histories:
        raise VolareError(f"the file of {source.group} has no valid row to use")

    every_day = pd.DatetimeIndex(used["date"].unique())
    fingerprint = _fingerprint(used)
    report = Report(
        group=source.group,
        last_in_file=last_in_file,
        left_out_as_later=len(known) - len(used),
        absent_assets=tuple(sorted(set(source.assets) - set(histories))),
        unknown_assets=tuple(sorted(found - set(source.assets))),
        repeated=len(used[repeated].drop_duplicates(["asset", "date"])),
        bad=int(bad.sum()),
        assets=pd.DataFrame(
            {asset: _describe(h, every_day) for asset, h in histories.items()}
        ).T.infer_objects(),
        spikes=_of_each(histories, find_spikes),
        quiet=_of_each(histories, find_quiet_days),
        fingerprint=fingerprint,
        as_recorded=fingerprint == source.fingerprint,
    )
    return histories, report


def find_spikes(history: pd.DataFrame) -> pd.DataFrame:
    """Days when the price went far beyond both its open and its close, and back.

    One wrong quote does this. So could a real crash that recovers within the day,
    and nothing in daily data tells them apart. The distance must be over ``SPIKE``
    and over the move from open to close, so a day that falls and stays down is not
    one. Each day is judged by its own row only.

    ``in_variance`` says whether the spike is in the variance too. Going there and
    back adds twice the square of the distance if a 5-minute return ends there, and
    nothing if none does. The line is drawn at half of that.
    """
    log = np.log(history[list(PRICE_COLUMNS)])
    above = log["high"] - log[["open", "close"]].max(axis=1)
    below = log[["open", "close"]].min(axis=1) - log["low"]
    size = np.maximum(above, below)
    days = (size > SPIKE) & (size > (log["close"] - log["open"]).abs())
    spikes = pd.DataFrame(
        {
            "date": history.index,
            "side": np.where(above > below, "high", "low"),
            "size": size.to_numpy(),
            "in_variance": (history["variance"] > size**2).to_numpy(),
        }
    )
    return spikes[days.to_numpy()].reset_index(drop=True)


def find_quiet_days(history: pd.DataFrame) -> pd.DataFrame:
    """Days whose variance is under ``QUIET`` of the usual one, as on some holidays.

    The usual one is the median of the ``USUAL_DAYS`` days before, so no day is
    judged by a later one, and the first days are not judged at all.
    """
    usual = history["variance"].rolling(USUAL_DAYS).median().shift()
    of_usual = history["variance"] / usual
    quiet = of_usual[of_usual < QUIET]
    return pd.DataFrame({"date": quiet.index, "of_usual": quiet.to_numpy()})


def _of_each(
    histories: dict[str, pd.DataFrame], find: Callable[[pd.DataFrame], pd.DataFrame]
) -> pd.DataFrame:
    found = [find(history).assign(asset=asset) for asset, history in histories.items()]
    return pd.concat(found, ignore_index=True)


def _describe(history: pd.DataFrame, every_day: pd.DatetimeIndex) -> dict:
    days, variance = history.index, history["variance"]
    gaps = days[1:] - days[:-1]
    return {
        "days": len(days),
        "first": days[0],
        "last": days[-1],
        "absent": len(every_day.difference(days)),
        "longest_gap": gaps.max().days if len(gaps) else 0,
        "largest_day": variance.idxmax(),
        "its_share": variance.max() / variance.sum(),
    }


def _is_bad(table: pd.DataFrame) -> np.ndarray:
    """Values that are missing, not above zero, or in the wrong order.

    A variance of zero counts too: QLIKE divides by it.
    """
    values = table[[*PRICE_COLUMNS, "variance"]].to_numpy(dtype=float)
    open_, high, low, close, _ = values.T
    consistent = (high >= np.maximum(open_, close)) & (low <= np.minimum(open_, close))
    return ~(np.isfinite(values).all(axis=1) & (values > 0).all(axis=1) & consistent)


def _fingerprint(table: pd.DataFrame) -> str:
    """SHA-256 of the values used, to six significant digits.

    Not of the file, which changes every month. Six digits, so that computing the
    same day again on another machine does not count as a correction.
    """
    columns = ["asset", "date", *PRICE_COLUMNS, "variance"]
    text = table.sort_values(columns)[columns].to_csv(
        index=False, float_format="%.6g", date_format="%Y-%m-%d", lineterminator="\n"
    )
    return hashlib.sha256(text.encode()).hexdigest()


def _find_table(archive: zipfile.ZipFile) -> zipfile.ZipInfo:
    tables = [i for i in archive.infolist() if i.filename.lower().endswith(".csv")]
    if len(tables) != 1:
        raise VolareError(f"expected one table in the ZIP file, found {len(tables)}")
    if tables[0].file_size > MAX_TABLE_BYTES:
        raise VolareError("the table in the ZIP file is too large to be the right one")
    return tables[0]


def _is_archive(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as archive:
            _find_table(archive)
    except (OSError, zipfile.BadZipFile, VolareError):
        return False
    return True


@dataclass(frozen=True)
class _Secret:
    """A login token or a signed link. Printing it does not show it."""

    text: str = field(repr=False)


def _log_in() -> _Secret:
    names = (USERNAME_VARIABLE, PASSWORD_VARIABLE)
    unset = [name for name in names if not os.environ.get(name)]
    if unset:
        raise VolareError(
            f"set {' and '.join(unset)} to download from {SITE}, "
            "where an account is free"
        )
    return _ask_text(
        f"the login with {' and '.join(names)}",
        lambda: urllib.request.Request(
            f"{SITE}/api/auth/token",
            data=urllib.parse.urlencode(
                {
                    "username": os.environ[USERNAME_VARIABLE],
                    "password": os.environ[PASSWORD_VARIABLE],
                }
            ).encode(),
        ),
        "access_token",
    )


def _download(source: Source, token: _Secret, target: Path) -> None:
    """Ask for a link, which works for 15 minutes, and save what it gives."""
    link = _ask_text(
        f"asking for the link to the {source.group}",
        lambda: urllib.request.Request(
            f"{SITE}/api/financial-data/volatility/download/pregenerated/"
            f"{source.group}",
            headers={"Authorization": f"Bearer {token.text}"},
        ),
        "download_url",
    )
    address = _find_address(link)
    if address is None:
        raise VolareError(f"the link to the {source.group} leads to another site")

    # Save under another name first, so a broken download never looks finished.
    handle, name = tempfile.mkstemp(dir=target.parent, prefix=f"{target.name}.")
    partial = Path(name)
    try:
        with os.fdopen(handle, "wb") as output:
            _ask(
                f"the download of the {source.group}",
                lambda: urllib.request.Request(address.text),
                lambda response: shutil.copyfileobj(response, output),
            )
        if not _is_archive(partial):
            raise VolareError(
                f"the download of the {source.group} gave no ZIP file with one table"
            )
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def _find_address(link: _Secret) -> _Secret | None:
    """The full address of a link, or None if it is not one of this site."""
    try:
        address = urllib.parse.urljoin(SITE, link.text)
    except ValueError:
        return None
    return _Secret(address) if address.startswith(f"{SITE}/") else None


def _ask_text(
    what: str, make_request: Callable[[], urllib.request.Request], name: str
) -> _Secret:
    """Send a request and return one text of its JSON answer."""

    def read(response) -> _Secret | None:
        answer = json.load(response)
        text = answer.get(name) if isinstance(answer, dict) else None
        return _Secret(text) if isinstance(text, str) else None

    found = _ask(what, make_request, read)
    if found is None:
        raise VolareError(f"{what} failed: the answer has no {name}")
    return found


def _ask[T](
    what: str,
    make_request: Callable[[], urllib.request.Request],
    read: Callable[..., T],
) -> T:
    """Send a request and return what ``read`` makes of the response.

    Any error, also one while the request is made, is replaced by one that gives
    its type and nothing else. The new one is raised after the original is over,
    because a traceback would print that one too.
    """
    try:
        with _open(make_request()) as response:
            return read(response)
    except urllib.error.HTTPError as error:
        error.close()
        problem = f"HTTP status {error.code}"
    except urllib.error.URLError as error:
        problem = type(error.reason).__name__
    except Exception as error:
        problem = type(error).__name__
    raise VolareError(f"{what} failed: {problem}")


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """Following one would send the token to wherever it leads."""

    def redirect_request(self, *args) -> None:
        return None


def _open(request: urllib.request.Request) -> http.client.HTTPResponse:
    return urllib.request.build_opener(_NoRedirects).open(request, timeout=60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download VOLARE and check it.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    try:
        _, reports = _load(parser.parse_args().raw_dir, SOURCES)
    except VolareError as error:
        raise SystemExit(f"error: {error}") from None
    print("\n\n".join(str(report) for report in reports.values()))
    if not all(report.as_recorded for report in reports.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
