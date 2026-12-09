"""Tests for the chapter 15 Workbench (Volume II): saved outputs, the request schema, percentiles and the API."""
import pathlib
import subprocess
import sys

import pytest

import helpdesk_api as api
import wb2_15_a_contract as ct
import wb2_15_b_trace as tr
import wb2_15_c_incident as inc

HERE = pathlib.Path(__file__).parent


def run(script):
    return subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True, check=True, cwd=HERE).stdout


@pytest.mark.parametrize("name", ["wb2_15_a_contract", "wb2_15_b_trace", "wb2_15_c_incident", "export15"])
def test_outputs_match_expected(name):
    assert run(name + ".py").rstrip() == (HERE / "expected" / (name + ".txt")).read_text(encoding="utf-8").rstrip()


def test_schema_check():
    assert api.check("/v1/refund-decision", {"ticket_id": "T0001", "amount": "10.00"}) == []
    assert api.check("/v1/refund-decision", {"ticket_id": "T0001", "amount": True})
    assert api.check("/v1/answer", {"question": "x" * 501})
    assert api.check("/v1/answer", {"question": "x", "debug": 1})


def test_nearest_rank_percentile():
    xs = list(range(1, 101))
    assert tr.percentile(xs, 50) == 50 and tr.percentile(xs, 95) == 95 and tr.percentile(xs, 100) == 100
    assert tr.percentile([7, 1, 3], 50) == 3 and tr.percentile([5], 99) == 5


def test_refund_store_refuses_a_repeat():
    srv, a, port = api.serve(0)
    try:
        first = ct.call(port, "POST", "/v1/refund-decision", {"ticket_id": "T0022", "amount": "50.00"})[1]["decision"]
        second = ct.call(port, "POST", "/v1/refund-decision", {"ticket_id": "T0022", "amount": "50.00"})[1]["decision"]
    finally:
        srv.shutdown()
    assert (first, second) == ("auto", "refuse")


def test_incident_controls():
    refunds, pa, pb, pc, dec = inc.controls(inc.timeline())
    assert (len(refunds), pa, pb, pc) == (11, 550, 100, 50.0)


def test_pins_are_exact():
    lines = [x for x in (HERE / "requirements15.txt").read_text(encoding="utf-8").splitlines() if x and not x.startswith("#")]
    assert lines and all("==" in x for x in lines)
    # the pins must match the CI file of the book's repository, or the requirements file of the companion repository
    pinfiles = [q / ".github" / "workflows" / "ci.yml" for q in HERE.parents] + [q / "requirements.txt" for q in HERE.parents]
    pins = next((f.read_text(encoding="utf-8") for f in pinfiles if f.exists()), None)
    assert pins is not None and all(x in pins for x in lines)
    lock = [x for x in (HERE / "requirements15.lock").read_text(encoding="utf-8").splitlines() if x and not x.startswith("#")]
    assert all("==" in x for x in lock) and set(lines) <= set(lock)


def test_405_names_the_allowed_method():
    import urllib.error
    import urllib.request
    srv, a, port = api.serve(0)
    try:
        for method, path, allow in (("GET", "/v1/answer", "POST"), ("POST", "/health", "GET")):
            req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=b"{}" if method == "POST" else None, method=method)
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(req, timeout=10)
            assert e.value.code == 405 and e.value.headers["Allow"] == allow
    finally:
        srv.shutdown()
