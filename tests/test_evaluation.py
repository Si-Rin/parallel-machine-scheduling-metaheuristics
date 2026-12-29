import pytest

from src.evaluation import best_at, holm, mean_curve


def test_holm_matches_hand_computation():
    # sorted p: 0.01, 0.03, 0.04 -> 3*0.01, max(.03*... ) ... = 0.03, 0.06, 0.06
    assert holm([0.04, 0.01, 0.03]) == pytest.approx([0.06, 0.03, 0.06])


def test_holm_caps_at_one_and_keeps_order():
    assert holm([0.9, 0.8]) == [1.0, 1.0]
    assert holm([0.5]) == [0.5]


def test_best_at_is_a_step_function():
    trace = [(3, 100), (10, 90), (50, 80)]
    assert best_at(trace, 3) == 100 and best_at(trace, 9) == 100
    assert best_at(trace, 10) == 90 and best_at(trace, 49) == 90
    assert best_at(trace, 50) == 80 and best_at(trace, 5000) == 80
    assert best_at(trace, 1) == 100            # before the first entry: the first value


def test_mean_curve_in_percent_of_the_lower_bound():
    traces = [[(3, 110), (20, 100)], [(3, 220), (30, 200)]]
    assert mean_curve(traces, [100, 200], [3, 20, 30]) == pytest.approx([10.0, 5.0, 0.0])
