import csv
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from volforecast.export import MODELS, export, main, to_script
from volforecast.figures import RUNS
from volforecast.verdict import CLASSIC, judge

ROOT = Path(__file__).parents[1]
PUBLISHED = ROOT / "results" / "bitcoin"
WEB = ROOT / "web"


def content_of(script: str) -> dict:
    """The data as a browser reads them, without the comments and the name."""
    _, text = script.split("const RESULTS = ")
    return json.loads(text.removesuffix(";\n"))


@pytest.fixture(scope="module")
def page() -> dict:
    return content_of((WEB / "data.js").read_text(encoding="utf-8"))


@pytest.fixture
def runs() -> dict[str, pd.DataFrame]:
    return {name: pd.read_csv(PUBLISHED / name / "pairs.csv") for name in RUNS}


def test_every_number_of_the_page_is_in_a_published_table(page):
    """Both ways: each row of the tables is there, and there is nothing else."""
    expected = {}
    for name in RUNS:
        with open(PUBLISHED / name / "pairs.csv", newline="") as file:
            for row in csv.DictReader(file):
                if row["loss"] == "qlike":
                    key = (name, row["horizon"], row["period"])
                    key += (row["model_a"], row["model_b"])
                    columns = ("difference", "ci_low", "ci_high", "dm_p_value")
                    expected[key] = [float(row[column]) for column in columns]
                    days = page["runs"][name]["days"][row["period"]]
                    assert days == int(row["days"])
    found = {
        (name, *cell.split(), *pair.split()): numbers
        for name, run in page["runs"].items()
        for cell, pairs in run["pairs"].items()
        for pair, numbers in pairs.items()
    }
    assert len(expected) == 4 * 3 * 3 * 28
    assert found.keys() == expected.keys()
    for key, numbers in expected.items():
        assert found[key] == pytest.approx(numbers, abs=1e-8), key
        # What the page shows must not depend on having been rounded before.
        assert [f"{n:.3f}" for n in found[key]] == [f"{n:.3f}" for n in numbers], key


def test_the_answers_are_those_of_the_rule(page, runs):
    for name, pairs in runs.items():
        expected = judge(pairs).set_index("horizon")["answer"]
        shown = page["runs"][name]["answers"]
        assert shown == {str(horizon): expected[horizon] for horizon in expected.index}


def test_a_test_below_5_percent_and_an_interval_without_zero_are_the_same(page):
    """The page says both in one sentence, so they must never disagree."""
    for run in page["runs"].values():
        for pairs in run["pairs"].values():
            for _, low, high, p_value in pairs.values():
                assert (p_value < 0.05) == (low > 0 or high < 0)


def test_the_page_introduces_every_model(page):
    in_tables = {
        model
        for run in page["runs"].values()
        for pairs in run["pairs"].values()
        for pair in pairs
        for model in pair.split()
    }
    assert set(page["models"]) == set(MODELS) == in_tables
    formulas = {name for name, model in page["models"].items() if model["formula"]}
    assert formulas == set(CLASSIC)
    text = (WEB / "index.html").read_text(encoding="utf-8")
    assert (len(in_tables), len(formulas)) == (8, 5)
    assert "eight models" in text and "Five are" in text


def test_the_committed_data_are_up_to_date(tmp_path):
    main(["--results", str(PUBLISHED), "--out", str(tmp_path / "new" / "data.js")])
    new = (tmp_path / "new" / "data.js").read_text(encoding="utf-8")
    assert new == (WEB / "data.js").read_text(encoding="utf-8")


def test_the_script_holds_what_was_exported(runs):
    content = export(runs)
    assert content_of(to_script(content)) == content


def test_refuses_tables_that_do_not_belong_together(runs):
    simulated = runs["rolling"].assign(data="simulated")
    with pytest.raises(ValueError):
        export(runs | {"rolling": simulated})
    twice = pd.concat([runs["rolling"], runs["rolling"].iloc[:1]])
    with pytest.raises(ValueError):
        export(runs | {"rolling": twice})


def test_the_page_needs_no_server_and_no_other_site():
    text = (WEB / "index.html").read_text(encoding="utf-8")
    loaded = re.findall(r'<(?:script|img|iframe)[^>]*\ssrc="([^"]+)"', text)
    loaded += [
        re.search(r'href="([^"]+)"', tag)[1] for tag in re.findall(r"<link[^>]*>", text)
    ]
    loaded.remove("data:,")
    assert sorted(loaded) == ["data.js", "page.js", "style.css"]
    assert {path.name for path in WEB.iterdir()} == {"index.html", *loaded}
    for name in loaded:
        code = (WEB / name).read_text(encoding="utf-8")
        assert not re.search(r"https?:|//\w+\.|fetch\(|import|url\(", code), name
