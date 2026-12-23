"""The evaluation's summary line."""
from evaluate import summary


def run(outcome, act=1, floors=10):
    return {"outcome": outcome, "act": act, "floors_climbed": floors}


def test_the_summary_leaves_host_errors_out_of_the_averages():
    line = summary([run("victory", 3, 48), run("defeat", 1, 12), {"outcome": "host_error"}])
    assert "runs    2" in line and "floors  30.0" in line
    assert "wins  50.0%" in line and "act 3  50.0%" in line
    assert "errors 1" in line


def test_the_summary_of_nothing_finished_is_not_a_crash():
    assert "errors 1" in summary([{"outcome": "host_error"}])
