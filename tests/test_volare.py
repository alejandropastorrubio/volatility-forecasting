import hashlib
import io
import json
import socket
import subprocess
import traceback
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volforecast import volare
from volforecast.types import check_history
from volforecast.volare import (
    PASSWORD_VARIABLE,
    SAMPLE_END,
    SITE,
    SOURCES,
    USERNAME_VARIABLE,
    Source,
    VolareError,
    clean,
    fetch,
    find_quiet_days,
    find_spikes,
    load_volare,
    read_archive,
)

USERNAME = "someone@example.org"
PASSWORD = "not-a-real-password-7391"
TOKEN = "not-a-real-token-5520"
SIGNATURE = "not-a-real-signature-8846"
SECRETS = (USERNAME, urllib.parse.quote(USERNAME), PASSWORD, TOKEN, SIGNATURE)

DAYS = pd.bdate_range("2026-09-01", "2026-12-04")
"""The last four are after SAMPLE_END, as in the file of the next month."""
MEASURES = ("pr", "gkr", "rr5", "rv1", "rv5", "rv5_ss", "medrv5", "rk", "rq5")


@pytest.fixture(autouse=True)
def no_network_and_a_false_login(monkeypatch):
    """No test reaches the network or sees the real login, whatever goes wrong."""

    def refuse(*args, **kwargs):
        raise AssertionError("a test tried to use the network")

    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setenv(USERNAME_VARIABLE, USERNAME)
    monkeypatch.setenv(PASSWORD_VARIABLE, PASSWORD)


def make_table(source: Source, days: pd.DatetimeIndex = DAYS) -> pd.DataFrame:
    """Random prices in the publisher's columns, in the publisher's order."""
    rng = np.random.default_rng(0)
    parts = []
    for asset in source.assets:
        n = len(days)
        open_ = 100 * np.exp(rng.normal(scale=0.01, size=n).cumsum())
        close = open_ * np.exp(rng.normal(scale=0.01, size=n))
        part = pd.DataFrame(
            {
                "date": days.strftime("%Y-%m-%d"),
                "symbol": asset,
                "asset_type": source.group,
                "open_price": open_,
                "close_price": close,
                "high_price": np.maximum(open_, close) * 1.005,
                "low_price": np.minimum(open_, close) * 0.995,
            }
        )
        # Every measure has its own values, so reading the wrong one is noticed.
        parts.append(
            part.assign(**{name: rng.uniform(5e-5, 2e-4, n) for name in MEASURES})
        )
    table = pd.concat(parts, ignore_index=True)
    return table.assign(index="DOW30, S&P500") if source.group == "stocks" else table


def make_zip(table: pd.DataFrame, group: str = "stocks") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            f"realized_variance_{group}_20261204.csv", table.to_csv(index=False)
        )
        archive.writestr("README.txt", "# VOLARE Database Download\n")
    return buffer.getvalue()


def recorded(source: Source, table: pd.DataFrame, tmp_path: Path) -> Source:
    """The source with the fingerprint of this table."""
    path = tmp_path / "to-record.zip"
    path.write_bytes(make_zip(table, source.group))
    found = clean(read_archive(path), source)[1].fingerprint
    return Source(source.group, source.assets, found)


class FakeVolare:
    """Answers like the site, and writes down what it was asked."""

    def __init__(self, files: dict[str, bytes]):
        self.files = files
        self.asked = []

    def __call__(self, request: urllib.request.Request) -> io.BytesIO:
        path = request.full_url.removeprefix(SITE)
        self.asked.append(path.split("?")[0])
        if path == "/api/auth/token":
            sent = urllib.parse.parse_qs(request.data.decode())
            assert sent == {"username": [USERNAME], "password": [PASSWORD]}
            return as_json({"access_token": TOKEN, "token_type": "bearer"})
        group = path.split("?")[0].rsplit("/", 1)[1]
        if path.startswith("/api/financial-data/volatility/download/pregenerated/"):
            assert request.get_header("Authorization") == f"Bearer {TOKEN}"
            return as_json({"download_url": f"/s3-data/{group}?X={SIGNATURE}"})
        # The link is signed, so the token has no business there.
        assert path == f"/s3-data/{group}?X={SIGNATURE}"
        assert request.get_header("Authorization") is None
        return io.BytesIO(self.files[group])


def as_json(value) -> io.BytesIO:
    return io.BytesIO(json.dumps(value).encode())


@pytest.fixture(scope="module")
def made_once() -> tuple[dict[str, pd.DataFrame], dict[str, bytes]]:
    tables = {source.group: make_table(source) for source in SOURCES}
    return tables, {group: make_zip(table, group) for group, table in tables.items()}


@pytest.fixture
def tables(made_once) -> dict[str, pd.DataFrame]:
    return {group: table.copy() for group, table in made_once[0].items()}


@pytest.fixture
def server(made_once, monkeypatch) -> FakeVolare:
    server = FakeVolare(dict(made_once[1]))
    monkeypatch.setattr(volare, "_open", server)
    return server


def test_the_three_files_give_a_history_for_each_of_the_50_assets(
    server, tables, tmp_path
):
    sources = tuple(recorded(s, tables[s.group], tmp_path) for s in SOURCES)
    histories, reports = load_volare(tmp_path / "raw", sources)
    assert list(histories) == [asset for s in SOURCES for asset in s.assets]
    assert len(histories) == 50
    for source in SOURCES:
        assert tuple(reports[source.group].assets.index) == source.assets
        for asset in source.assets:
            check_history(histories[asset])
            assert histories[asset].index[-1] == SAMPLE_END
    raw = tables["futures"].query("symbol == 'GC'").iloc[3]
    row = histories["GC"].loc[raw["date"]]
    names = ["open_price", "high_price", "low_price", "close_price", "rv5"]
    np.testing.assert_allclose(row.to_numpy(), raw[names].to_numpy(dtype=float))


def test_files_already_there_need_no_login(server, tmp_path, monkeypatch):
    fetch(tmp_path)
    assert server.asked.count("/api/auth/token") == 1
    assert len(list(tmp_path.iterdir())) == 3
    asked = len(server.asked)
    monkeypatch.delenv(PASSWORD_VARIABLE)
    fetch(tmp_path)
    assert len(server.asked) == asked


def test_only_a_damaged_file_is_downloaded_again(server, tmp_path):
    fetch(tmp_path)
    damaged = tmp_path / "realized_variance_forex.zip"
    damaged.write_bytes(damaged.read_bytes()[:1000])
    server.asked.clear()
    fetch(tmp_path)
    assert server.asked[-1] == "/s3-data/forex"
    assert len(server.asked) == 3
    assert zipfile.is_zipfile(damaged)


@pytest.mark.parametrize("content", [b"<html>maintenance</html>", b""])
def test_something_that_is_not_the_zip_is_refused_and_not_kept(
    server, tmp_path, content
):
    server.files["stocks"] = content
    with pytest.raises(VolareError, match="gave no ZIP file"):
        fetch(tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("unset", [[USERNAME_VARIABLE], [PASSWORD_VARIABLE]])
def test_without_a_login_the_error_names_the_variable(
    server, tmp_path, monkeypatch, unset
):
    for name in unset:
        monkeypatch.setenv(name, "")
    with pytest.raises(VolareError, match=f"^set {unset[0]} to download"):
        fetch(tmp_path)
    assert server.asked == []


def refused(status: int):
    """An answer like that of FastAPI, which repeats what it was sent."""

    def answer(request):
        body = f'{{"detail": "bad {USERNAME} {PASSWORD} {TOKEN} {SIGNATURE}"}}'
        raise urllib.error.HTTPError(
            request.full_url, status, f"No {PASSWORD}", {}, io.BytesIO(body.encode())
        )

    return answer


def broken(error: Exception):
    def answer(request):
        raise error

    return answer


EVERYTHING = f"{USERNAME} {PASSWORD} {TOKEN} {SIGNATURE}"
ANSWERS = {
    "wrong login": refused(401),
    "refused as malformed": refused(422),
    "no connection": broken(urllib.error.URLError(OSError(EVERYTHING))),
    "cut short": broken(ConnectionResetError(EVERYTHING)),
    "invalid header": broken(ValueError(EVERYTHING)),
    "not JSON": lambda request: io.BytesIO(EVERYTHING.encode()),
    "JSON without the text": lambda request: as_json({"detail": EVERYTHING}),
    "JSON of another shape": lambda request: as_json([EVERYTHING]),
    "text of another type": lambda request: as_json(
        {"access_token": [EVERYTHING], "download_url": {"a": EVERYTHING}}
    ),
}


@pytest.mark.parametrize("step", ["login", "link", "file"])
@pytest.mark.parametrize("answer", ANSWERS)
def test_no_output_holds_the_login_the_token_or_the_link(
    server, tmp_path, monkeypatch, capfd, caplog, step, answer
):
    """Whatever fails, and even with the variables of every function printed."""
    address = {"login": "/api/auth/token", "link": "/pregenerated/", "file": "/s3-data"}

    def open_url(request):
        if address[step] in request.full_url:
            return ANSWERS[answer](request)
        return server(request)

    monkeypatch.setattr(volare, "_open", open_url)
    monkeypatch.setattr("sys.argv", ["volare", "--raw-dir", str(tmp_path / "raw")])
    with pytest.raises(VolareError) as caught:
        fetch(tmp_path / "raw")
    assert_nothing_leaks(caught.value)
    with pytest.raises(SystemExit) as stopped:
        volare.main()
    printed = capfd.readouterr()
    output = [str(stopped.value), printed.out, printed.err, caplog.text]
    for secret in SECRETS:
        assert secret not in "\n".join(output)
    assert str(stopped.value).startswith("error: ")
    assert list((tmp_path / "raw").glob("*")) == []


@pytest.mark.parametrize("name", [USERNAME_VARIABLE, PASSWORD_VARIABLE])
def test_a_login_that_cannot_be_sent_is_not_shown(
    server, tmp_path, monkeypatch, capfd, name
):
    """A byte that is not UTF-8 stops the request before it is sent."""
    monkeypatch.setenv(name, f"{PASSWORD}\udcff")
    with pytest.raises(VolareError, match="failed: UnicodeEncodeError$") as caught:
        fetch(tmp_path)
    assert server.asked == []
    assert_nothing_leaks(caught.value)


def assert_nothing_leaks(error: Exception) -> None:
    """Look at the error as the traceback of pytest --showlocals shows it.

    The frames are those of the module, without the one of the test.
    """
    assert error.__context__ is None
    shown = traceback.TracebackException(
        type(error), error, error.__traceback__.tb_next, capture_locals=True
    )
    text = "\n".join([*shown.format(), repr(error)])
    for secret in (*SECRETS, "udcff"):
        assert secret not in text


def test_a_run_that_works_does_not_print_the_login_either(
    server, tmp_path, monkeypatch, capfd
):
    monkeypatch.setattr("sys.argv", ["volare", "--raw-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as stopped:
        volare.main()
    assert stopped.value.code == 1  # made-up values are not the ones recorded
    printed = capfd.readouterr()
    assert "stocks: " in printed.out
    for secret in SECRETS:
        assert secret not in printed.out + printed.err


@pytest.mark.parametrize(
    "link",
    [
        "https://example.org/file.zip",
        "//example.org/file.zip",
        "https://volare.unime.it@example.org/file.zip",
        "https://volare.unime.it.example.org/file.zip",
        "http://volare.unime.it/file.zip",
        "file:///etc/hostname",
        "https://[volare.unime.it/file.zip",
        "https://volare.unime.it\u2100/file.zip",
    ],
)
def test_a_link_to_another_place_is_not_followed(server, tmp_path, monkeypatch, link):
    def open_url(request):
        if "/pregenerated/" in request.full_url:
            return as_json({"download_url": link})
        assert request.full_url == f"{SITE}/api/auth/token"
        return server(request)

    link += f"?X={SIGNATURE}"
    monkeypatch.setattr(volare, "_open", open_url)
    with pytest.raises(VolareError, match="leads to another site") as caught:
        fetch(tmp_path)
    assert_nothing_leaks(caught.value)
    assert link not in str(caught.value)


def test_a_redirect_is_an_error_because_it_would_carry_the_token(tmp_path, monkeypatch):
    asked = []

    class Redirects(urllib.request.HTTPSHandler):
        def https_open(self, request):
            asked.append(request.full_url)
            headers = {"location": "https://example.org/"}
            response = urllib.response.addinfourl(io.BytesIO(), headers, SITE, 302)
            response.msg = "Found"
            return response

    build = urllib.request.build_opener
    monkeypatch.setattr(
        urllib.request, "build_opener", lambda *handlers: build(Redirects, *handlers)
    )
    with pytest.raises(VolareError, match="HTTP status 302"):
        fetch(tmp_path)
    assert asked == [f"{SITE}/api/auth/token"]


FUTURES = next(source for source in SOURCES if source.group == "futures")


def clean_futures(table: pd.DataFrame, tmp_path: Path):
    path = tmp_path / "futures.zip"
    path.write_bytes(make_zip(table, "futures"))
    return clean(read_archive(path), FUTURES)


def test_a_clean_file_gives_a_clean_report(tables, tmp_path):
    histories, report = clean_futures(tables["futures"], tmp_path)
    used = (DAYS <= SAMPLE_END).sum()
    assert (report.repeated, report.bad) == (0, 0)
    assert report.absent_assets == report.unknown_assets == ()
    assert report.last_in_file == DAYS[-1]
    assert report.left_out_as_later == 5 * (len(DAYS) - used)
    assert report.spikes.empty
    assert report.quiet.empty
    assert (report.assets["days"] == used).all()
    assert (report.assets["absent"] == 0).all()
    assert (report.assets["longest_gap"] == 3).all()
    variance = histories["ES"]["variance"]
    largest = report.assets.loc["ES"]
    assert variance[largest["largest_day"]] == variance.max()
    assert largest["its_share"] == pytest.approx(variance.max() / variance.sum())


def test_rows_that_cannot_be_right_are_left_out_and_counted(tables, tmp_path):
    table = tables["futures"]
    table.loc[0, "high_price"] = table.loc[0, "low_price"] / 2
    table.loc[1, "close_price"] = np.nan
    table.loc[2, "rv5"] = 0.0
    table.loc[3, "rv5"] = np.inf
    table.loc[4, "open_price"] = -1.0
    table = pd.concat([table, table.iloc[[10]].assign(rv5=1e-4)])
    histories, report = clean_futures(table, tmp_path)
    assert (report.repeated, report.bad) == (1, 5)
    left = DAYS[DAYS <= SAMPLE_END].delete([0, 1, 2, 3, 4, 10])
    assert list(histories["C"].index) == list(left)
    assert report.assets.loc["C", "absent"] == 6
    assert (report.assets["absent"].drop("C") == 0).all()


def test_gaps_and_other_assets_are_reported(tables, tmp_path):
    table = tables["futures"]
    of_gold = table.index[table["symbol"] == "GC"]
    table.loc[table["symbol"] == "NG", "symbol"] = "NQ"
    table = table.drop(index=of_gold[5:10])  # a week, from Tuesday to Monday
    histories, report = clean_futures(table, tmp_path)
    assert report.absent_assets == ("NG",)
    assert report.unknown_assets == ("NQ",)
    assert "NQ" not in histories
    gold = report.assets.loc["GC"]
    assert (gold["absent"], gold["longest_gap"]) == (5, 8)
    assert "assets expected and absent: NG" in str(report)


def test_a_day_is_quiet_against_the_22_days_before(tables, tmp_path):
    table = tables["futures"]
    of_oil = table.index[table["symbol"] == "CL"]
    before = table.loc[of_oil[8:30], "rv5"].median()
    # The first of them has only 21 days before it, too few to tell.
    table.loc[of_oil[[21, 30]], "rv5"] = 0.04 * before
    before = table.loc[of_oil[8:30], "rv5"].median()
    histories, report = clean_futures(table, tmp_path)
    assert list(report.quiet["asset"]) == ["CL"]
    assert list(report.quiet["date"]) == [DAYS[30]]
    found = report.quiet["of_usual"].iloc[0]
    assert found == pytest.approx(table.loc[of_oil[30], "rv5"] / before)
    assert DAYS[30] in histories["CL"].index


def test_an_asset_without_a_valid_row_is_reported_as_absent(tables, tmp_path):
    table = tables["futures"]
    table.loc[table["symbol"] == "NG", "rv5"] = 0.0
    histories, report = clean_futures(table, tmp_path)
    assert report.absent_assets == ("NG",)
    assert "NG" not in histories


def test_spikes_are_reported_and_kept(tables, tmp_path):
    table = tables["futures"]
    first = table.index[table["symbol"] == "CL"][0]
    body = table[["open_price", "close_price"]]
    # Down to half and back, seen by a 5-minute return and then not seen.
    table.loc[[first, first + 1], "low_price"] = body.min(axis=1) / 2
    table.loc[first, "rv5"] = 2 * np.log(2) ** 2
    table.loc[first + 2, "high_price"] = body.max(axis=1)[first + 2] * 1.5
    # A day that falls by half and stays there, going a little lower on the way.
    table.loc[first + 3, "close_price"] = table.loc[first + 3, "open_price"] / 2
    table.loc[first + 3, "low_price"] = table.loc[first + 3, "close_price"] / 1.5
    table.loc[first + 3, "rv5"] = np.log(2) ** 2
    histories, report = clean_futures(table, tmp_path)
    spikes = report.spikes
    assert list(spikes["asset"]) == ["CL"] * 3
    assert list(spikes["date"]) == list(DAYS[:3])
    assert list(spikes["side"]) == ["low", "low", "high"]
    assert list(spikes["in_variance"]) == [True, False, False]
    np.testing.assert_allclose(spikes["size"], np.log([2, 2, 1.5]), atol=1e-9)
    assert len(histories["CL"]) == (DAYS <= SAMPLE_END).sum()
    assert f"CL {DAYS[1]:%Y-%m-%d}: low 0.69 beyond, is not in" in str(report)


def test_later_days_do_not_change_what_is_said_of_a_day(tables, tmp_path):
    table = tables["futures"]
    table.loc[[7, 30], "low_price"] /= 2
    table.loc[[25, 31], "rv5"] /= 1000
    history = clean_futures(table, tmp_path)[0]["C"]
    for find in (find_spikes, find_quiet_days):
        everything = find(history)
        assert len(everything) == 2
        for end in (5, 8, 26, 31, 32):
            known = everything[everything["date"] <= history.index[end - 1]]
            pd.testing.assert_frame_equal(find(history.iloc[:end]), known)


def test_a_new_month_changes_nothing(tables, tmp_path):
    table = tables["futures"]
    shorter = table[table["date"] <= f"{SAMPLE_END:%Y-%m-%d}"]
    before, of_before = clean_futures(shorter, tmp_path)
    after, of_after = clean_futures(table, tmp_path)
    assert of_before.fingerprint == of_after.fingerprint
    assert of_after.left_out_as_later > of_before.left_out_as_later == 0
    for asset, history in before.items():
        pd.testing.assert_frame_equal(after[asset], history)


@pytest.mark.parametrize("column", ["rv5", "low_price"])
def test_a_correction_of_an_old_day_is_refused(
    server, tables, tmp_path, column, monkeypatch
):
    source = recorded(FUTURES, tables["futures"], tmp_path)
    load_volare(tmp_path / "raw", (source,))
    changed = tables["futures"].copy()
    changed.loc[3, column] *= 0.9999
    path = tmp_path / "raw" / source.file_name
    path.write_bytes(make_zip(changed, "futures"))
    with pytest.raises(VolareError, match="not the ones recorded"):
        load_volare(tmp_path / "raw", (source,))


def test_the_order_of_the_rows_and_the_last_digits_do_not_matter(tables, tmp_path):
    table = tables["futures"]
    expected, report = clean_futures(table, tmp_path)
    shuffled = table.sample(frac=1, random_state=0)
    shuffled["rv5"] *= 1 + 1e-15
    histories, of_shuffled = clean_futures(shuffled, tmp_path)
    assert of_shuffled.fingerprint == report.fingerprint
    for asset, history in expected.items():
        pd.testing.assert_frame_equal(histories[asset], history)


def test_the_file_of_another_group_is_refused(tables, tmp_path):
    with pytest.raises(VolareError, match="futures holds something else"):
        clean_futures(tables["forex"], tmp_path)


@pytest.mark.parametrize("column", ["date", "symbol"])
def test_a_row_without_its_asset_or_its_day_is_refused(tables, tmp_path, column):
    tables["futures"].loc[3, column] = None
    with pytest.raises(VolareError, match="without its asset or its day"):
        clean_futures(tables["futures"], tmp_path)


def test_a_file_without_a_valid_row_is_refused(tables, tmp_path):
    with pytest.raises(VolareError, match="no valid row"):
        clean_futures(tables["futures"].assign(rv5=0.0), tmp_path)


def test_a_file_without_a_column_is_refused(tables, tmp_path):
    with pytest.raises(VolareError, match="lacks the columns.*rv5"):
        clean_futures(tables["futures"].drop(columns="rv5"), tmp_path)


def test_reading_a_zip_extracts_nothing(tables, tmp_path):
    folder = tmp_path / "a" / "b"
    folder.mkdir(parents=True)
    with zipfile.ZipFile(folder / "file.zip", "w") as archive:
        archive.writestr("../escaped.csv", tables["futures"].to_csv(index=False))
        archive.writestr("../escaped.txt", "text")
    assert len(read_archive(folder / "file.zip")) == len(tables["futures"])
    files = [path for path in tmp_path.rglob("*") if path.is_file()]
    assert files == [folder / "file.zip"]


def test_a_zip_with_two_tables_or_a_huge_one_is_refused(tables, tmp_path, monkeypatch):
    path = tmp_path / "file.zip"
    path.write_bytes(make_zip(tables["futures"]))
    monkeypatch.setattr(volare, "MAX_TABLE_BYTES", 1000)
    with pytest.raises(VolareError, match="too large"):
        read_archive(path)
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("another.csv", "date\n")
    with pytest.raises(VolareError, match="found 2"):
        read_archive(path)


def test_the_recorded_sources_are_complete():
    assert [len(source.assets) for source in SOURCES] == [40, 5, 5]
    assert len({asset for source in SOURCES for asset in source.assets}) == 50
    for source in SOURCES:
        assert source.assets == tuple(sorted(source.assets))
        assert len(source.fingerprint) == len(hashlib.sha256().hexdigest())


def test_git_ignores_the_files():
    root = Path(__file__).parent.parent
    if not (root / ".git").exists():
        pytest.skip("not a git checkout")
    name = SOURCES[0].file_name
    paths = [str(volare.RAW_DIR / name), name, f"elsewhere/{name}"]
    paths.append("elsewhere/realized_variance_stocks_20261130.csv")
    found = subprocess.run(
        ["git", "check-ignore", *paths], cwd=root, capture_output=True, text=True
    )
    assert found.stdout.split() == paths
