"""Tests for the chapter 17 Workbench (Volume II)."""
import pathlib
import subprocess
import sys

import wb2_17_a_cost as cm
import wb2_17_b_portfolio_runner as pr

HERE = pathlib.Path(__file__).parent


def test_cost_output_matches_expected():
    out = subprocess.run([sys.executable, str(HERE / "wb2_17_a_cost.py")], capture_output=True, text=True, check=True).stdout
    assert out.rstrip() == (HERE / "expected" / "wb2_17_a_cost.txt").read_text(encoding="utf-8").rstrip()


def test_break_even_is_where_costs_meet():
    a = cm.ASSUME
    e = cm.break_even_error(a)
    assert abs(cm.build(dict(a, error_rate=e)) - cm.human(a)) < 1e-6


def test_parts_add_up():
    assert abs(sum(cm.build(cm.ASSUME, True).values()) - cm.build(cm.ASSUME)) < 1e-9


def test_runner_knows_every_chapter():
    chapters = {p.name for p in pr.BOOK.glob("ch[0-9][0-9]") if (p / "workbench").is_dir() and p.name != "ch17"}
    assert chapters <= set(pr.THREAD)
