import pytest

from chess_reinforce.evaluation.elo import elo_difference, estimate, expected_score


def test_even_score_is_zero():
    assert elo_difference(0.5) == 0


def test_three_quarters_is_about_191():
    assert elo_difference(0.75) == pytest.approx(190.85, abs=0.01)


@pytest.mark.parametrize("score", [0.05, 0.3, 0.5, 0.75, 0.99])
def test_expected_score_inverts_elo_difference(score):
    assert expected_score(elo_difference(score)) == pytest.approx(score)


@pytest.mark.parametrize("score", [0.1, 0.25, 0.4])
def test_losing_mirrors_winning(score):
    assert elo_difference(1 - score) == pytest.approx(-elo_difference(score))


@pytest.mark.parametrize("score", [0.0, 1.0, -0.1, 1.1])
def test_undefined_outside_open_interval(score):
    with pytest.raises(ValueError):
        elo_difference(score)


def test_even_match_interval_is_centred():
    elo = estimate(wins=10, draws=0, losses=10)
    assert elo.difference == pytest.approx(0)
    assert elo.low == pytest.approx(-elo.high)
    assert elo.low < 0 < elo.high
    assert not elo.is_bound


def test_more_games_narrow_the_interval():
    few, many = estimate(10, 0, 10), estimate(50, 0, 50)
    assert many.high - many.low < few.high - few.low


def test_draws_narrow_the_interval():
    decisive, drawish = estimate(10, 0, 10), estimate(5, 10, 5)
    assert drawish.score == decisive.score
    assert drawish.high - drawish.low < decisive.high - decisive.low


def test_interval_is_asymmetric_away_from_even():
    elo = estimate(wins=15, draws=0, losses=5)
    assert elo.high - elo.difference > elo.difference - elo.low


def test_zero_score_is_a_finite_lower_side_bound():
    elo = estimate(wins=0, draws=0, losses=50)
    assert elo.is_bound
    assert elo.score == 0
    assert -1000 < elo.difference < 0


def test_no_games_is_an_error():
    with pytest.raises(ValueError):
        estimate(0, 0, 0)
