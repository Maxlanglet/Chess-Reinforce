import math
from dataclasses import dataclass


def expected_score(elo_difference: float) -> float:
    return 1 / (1 + 10 ** (-elo_difference / 400))


def elo_difference(score: float) -> float:
    if not 0 < score < 1:
        raise ValueError(f"score must be strictly between 0 and 1, got {score}")
    return -400 * math.log10((1 / score) - 1)


@dataclass(frozen=True)
class EloEstimate:
    games: int
    score: float
    difference: float
    low: float
    high: float
    is_bound: bool


def estimate(wins: int, draws: int, losses: int, z: float = 1.96) -> EloEstimate:
    games = wins + draws + losses
    if games == 0:
        raise ValueError("no games played")

    score = (wins + 0.5 * draws) / games
    variance = (wins * (1 - score) ** 2 + draws * (0.5 - score) ** 2 + losses * score**2) / games
    standard_error = math.sqrt(variance / games)

    edge = 0.5 / games
    if not edge < score < 1 - edge:
        # rule of three: with no points (or no losses) in N games, the 95% bound on the score is about 3 / N
        bound = min(3 / games, 0.5)
        difference = elo_difference(bound if score < 0.5 else 1 - bound)
        return EloEstimate(games, score, difference, difference, difference, is_bound=True)

    return EloEstimate(
        games=games,
        score=score,
        difference=elo_difference(score),
        low=elo_difference(max(score - z * standard_error, edge)),
        high=elo_difference(min(score + z * standard_error, 1 - edge)),
        is_bound=False,
    )
