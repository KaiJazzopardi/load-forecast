import pytest

from load_forecast.calendar_kb import (
    BRIDGE_PROVENANCE_CQ,
    CQ,
    NS,
    build_task_calendar,
)


@pytest.fixture(scope="module")
def calendar_graph():
    return build_task_calendar()


def test_calendar_answers_forecast_week_holiday_question(calendar_graph):
    results = calendar_graph.query(CQ["CQ1 · non-working days in the week of 2 Nov 2019"], initNs=NS)
    assert [tuple(map(str, row)) for row in results] == [
        ("2019-11-03", "Separation from Colombia"),
        ("2019-11-04", "Flag Day"),
        ("2019-11-05", "Colón Day"),
    ]


def test_calendar_answers_planned_school_term_question(calendar_graph):
    results = calendar_graph.query(CQ["CQ2 · is school in session on 15 Apr 2020?"], initNs=NS)
    assert [tuple(map(str, row)) for row in results] == [("2020-03-02", "2020-05-29")]


def test_calendar_answers_bridge_provenance_question(calendar_graph):
    results = calendar_graph.query(BRIDGE_PROVENANCE_CQ, initNs=NS)
    # Expected pairs from the source flags, applying the notebook's R1 rule.
    assert [tuple(map(str, row)) for row in results] == [
        ("2015-11-02", "2015-11-03", "Separation from Colombia"),
        ("2015-11-06", "2015-11-05", "Colón Day"),
        ("2015-11-09", "2015-11-10", "Uprising of Los Santos"),
        ("2015-12-07", "2015-12-08", "Mothers' Day"),
        ("2016-11-11", "2016-11-10", "Uprising of Los Santos"),
        ("2016-12-09", "2016-12-08", "Mothers' Day"),
        ("2017-08-14", "2017-08-15", "Foundation of Panama City"),
        ("2017-11-27", "2017-11-28", "Independence from Spain"),
        ("2018-01-08", "2018-01-09", "Martyrs' Day"),
        ("2018-04-30", "2018-05-01", "Labour Day"),
        ("2019-08-16", "2019-08-15", "Foundation of Panama City"),
        ("2019-11-29", "2019-11-28", "Independence from Spain"),
        ("2019-12-23", "2019-12-24", "Christmas Eve"),
        ("2019-12-30", "2019-12-31", "New Year's Eve"),
        ("2020-01-10", "2020-01-09", "Martyrs' Day"),
    ]
