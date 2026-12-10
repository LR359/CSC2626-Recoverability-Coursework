"""wmdata v3 card and report (spec 2026-11-15, "Amendment 2026-11-22 (k)", "Validator, card, report")."""
import contextlib
import io
import os
import sys

import pytest

TESTS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TESTS)
for p in (ROOT, TESTS):
    if p not in sys.path:
        sys.path.insert(0, p)

from test_wmdata_fred import build_fred_fixture  # noqa: E402
from test_wmdata_rcx import build_rcx_fixture  # noqa: E402
from wmdata import build, card, report  # noqa: E402


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("v3")
    out = tmp / "out"
    build.build(None, str(build_fred_fixture(tmp / "fred")), str(out), rcx_root=str(build_rcx_fixture(tmp / "rcx")))
    return out


def test_report_and_card_are_written(built, tmp_path):
    report.main([str(built), "--out", str(tmp_path)])
    rep = (tmp_path / report.REPORT_FILE).read_text(encoding="utf-8")
    text = (tmp_path / card.CARD_FILE).read_text(encoding="utf-8")
    assert report.REPORT_FILE == "WM_COVERAGE_REPORT_V3.md" and card.CARD_FILE == "WM_DATASET_V3.md"
    for words in ("Runs per case", "Histories, worlds", "Alignment", "Decision point and history length",
                  "Pass rules", "| RC10 | kent |", "| RC01 | victor |"):
        assert words in rep, words
    for words in ("## Changes in v3", "Units correction", "accel_lat_f", "policy_obs", "Sharded sequence files",
                  "No audit arrays", "## The two engines", "kent-v1", "## Loading examples", "sequence_file",
                  "RC02"):
        assert words in text, words


def test_case_rows_count_the_fixture(built):
    rows = {x["case"]: x for x in report.case_rows(card.load(built))}
    rc10 = rows["RC10"]
    assert (rc10["runs"], rc10["current_valid"], rc10["with_sequence"], rc10["histories"]) == (6, 6, 5, 3)
    assert rc10["decision_step_source"] == {"cue": 4, "preroll_end": 2} and rc10["ended_before_decision"] == 1
    assert rc10["multi_world_histories"] == 1 and rc10["alignment"]["aligned"] == 1
    rc01 = rows["RC01"]
    assert rc01["superseded"] == 1 and rc01["invalid_label"] == 1 and rc01["alignment"]["misaligned"] == 1


def test_card_loading_examples_run_on_the_built_dataset(built, capsys):
    for title, code in card.EXAMPLES:
        src = code.replace('D = "data/wm_dataset_v3"', f"D = {str(built)!r}")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            exec(compile(src, title, "exec"), {})
        assert out.getvalue().strip(), title
