"""Tests for the chapter 11 Workbench (Volume II). No model is needed: the model's answers are replayed from
expected/recorded (run on the author's PC with a local server)."""
import hashlib
import json
import pathlib
import subprocess
import sys

import pytest

import rules11 as r
import wb2_11_a_eval as ev
import wb2_11_b_review as rv

HERE = pathlib.Path(__file__).parent
INPUTS = "29223b14926576f9a84eef5103cb11214670ccf8ae18d335db10623338588917"


def run(script):
    return subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True, check=True, cwd=HERE).stdout


def inputs_hash():
    h = hashlib.sha256()
    for d in ("text_plain", "text_layout"):
        for f in sorted((HERE / d).glob("*.txt")):
            h.update(f.read_bytes())
    for f in ("truth11.csv", "lines11.csv"):
        h.update((HERE / f).read_bytes())
    return h.hexdigest()


@pytest.mark.parametrize("name", ["wb2_11_a_eval", "wb2_11_b_review", "make_invoices11", "export11"])
def test_outputs_match_expected(name):
    assert run(name + ".py").rstrip() == (HERE / "expected" / (name + ".txt")).read_text(encoding="utf-8").rstrip()


def test_invoices_are_reproducible():
    """make_invoices11 rewrites the PDF files and their texts; the texts and the truth must not change."""
    run("make_invoices11.py")
    assert inputs_hash() == INPUTS


def test_recorded_run_matches_its_checksum_and_covers_every_invoice():
    rec = HERE / "expected" / "recorded"
    sums = json.loads((rec / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for name, digest in sums.items():
        assert hashlib.sha256((rec / name).read_bytes()).hexdigest() == digest, name
    keys = set(ev.model_records())
    truth, _ = ev.load()
    assert keys == {(t["file"], m) for t in truth for m in ("plain", "layout")}


def test_amounts_and_dates_in_both_conventions():
    assert r.parse_amount("1.234,56") == r.parse_amount("1,234.56") == r.parse_amount("1234.56") == "1234.56"
    assert r.normalise("date", "02.01.2026") == r.normalise("date", "2026-01-02") == "2026-01-02"
    assert r.normalise("net", "") == ""


def test_validation_rules_flag_an_inconsistent_record_and_pass_a_consistent_one():
    good = {"invoice_no": "KM-2624", "date": "2026-05-27", "net": "100.00", "vat": "20.00", "total": "120.00",
            "items": [("a", "1", "100.00", "100.00")]}
    assert r.validate(good) == []
    bad = dict(good, total="121.00")
    assert r.validate(bad)


def test_error_kinds():
    t = {"invoice_no": "KM-2624", "date": "2026-05-27", "supplier": "Kestrel Metals GmbH", "net": "4035.71",
         "vat": "807.14", "total": "4842.85", "po_number": "PO-595"}
    assert ev.kind("po_number", "", "PO-595", t) == "missing"
    assert ev.kind("po_number", "PO-1", "", dict(t, po_number="")) == "spurious"
    assert ev.kind("total", "4035.71", "4842.85", t) == "wrong field"
    assert ev.kind("invoice_no", "KM-Z624", "KM-2624", t) == "other"


def test_bookings_hold_the_planted_differences():
    truth, _ = ev.load()
    book, skip, swap = rv.bookings(truth)
    assert len(skip) == 4 and len(swap) == 3 and len(book) == len(truth) - 4 + 2
    bmap = {b["invoice_no"]: b["total"] for b in book}
    for t in truth:
        if t["file"] in swap:
            assert bmap[t["invoice_no"]] != t["total"] and sorted(bmap[t["invoice_no"]]) == sorted(t["total"])


def test_confidence_takes_only_the_values_of_the_score():
    _, _, conf, _, _ = rv.confidence()
    allowed = {round(k / 8, 9) for k in range(8)} | {round(1 + k / 8, 9) for k in range(8)}
    assert {round(c, 9) for c in conf.values()} <= allowed
