import pytest
import torch

from chess_reinforce.evaluation.match import MatchResult
from chess_reinforce.models.alphazero_network import AlphaZeroNetwork
from chess_reinforce.training.alphazero_config import AlphaZeroConfig
from chess_reinforce.training.gating import evaluate_candidate, should_promote


def tiny_config(baseline_pairs: int = 1) -> AlphaZeroConfig:
    return AlphaZeroConfig.model_validate(
        {
            "self_play": {"max_plies": 10},
            "evaluation": {"pairs": 1, "num_simulations": 4, "opening_plies": 2, "baseline_pairs": baseline_pairs},
        }
    )


def tiny_network(seed: int) -> AlphaZeroNetwork:
    torch.manual_seed(seed)
    return AlphaZeroNetwork(channels=8, num_layers=1).eval()


@pytest.mark.parametrize(("wins", "draws", "losses", "promoted"), [(11, 0, 9, True), (10, 0, 10, False), (5, 2, 3, True), (0, 20, 0, False)])
def test_promotion_threshold(wins: int, draws: int, losses: int, promoted: bool) -> None:
    result = MatchResult("candidate", "best", wins=wins, draws=draws, losses=losses)

    assert should_promote(result, threshold=0.55) is promoted


def test_a_candidate_losing_to_the_anchor_is_not_promoted() -> None:
    gate = MatchResult("candidate", "best", wins=12, losses=8)  # 60% vs best
    anchor = MatchResult("candidate", "anchor", wins=3, draws=4, losses=13)  # 25% vs the iteration-0 net

    assert should_promote(gate, threshold=0.55) is True
    assert should_promote(gate, threshold=0.55, anchor=anchor, anchor_threshold=0.5) is False
    assert should_promote(gate, threshold=0.55, anchor=MatchResult("candidate", "anchor", wins=8, draws=8), anchor_threshold=0.5) is True


def test_report_contains_the_anchor_when_one_is_played() -> None:
    config = tiny_config(baseline_pairs=0)
    report = evaluate_candidate(tiny_network(0), tiny_network(1), config, seed=0, anchor=tiny_network(2))

    assert report.anchor is not None
    assert report.anchor.games == 2
    assert len(report.games) == 4  # gate pair + anchor pair
    assert "eval/anchor/score" in report.as_metrics()


def test_no_anchor_by_default() -> None:
    report = evaluate_candidate(tiny_network(0), tiny_network(1), tiny_config(baseline_pairs=0), seed=0)

    assert report.anchor is None
    assert "eval/anchor/score" not in report.as_metrics()


def test_report_contains_the_gate_and_the_baselines() -> None:
    report = evaluate_candidate(tiny_network(0), tiny_network(1), tiny_config(), seed=0)
    metrics = report.as_metrics()

    assert report.gate.games == 2
    assert set(report.baselines) == {"random", "material"}
    assert len(report.games) == 2 + 2 + 2
    assert {"eval/best/score", "eval/random/score", "eval/material/score", "time/eval_seconds"} <= set(metrics)


def test_no_baselines_when_disabled() -> None:
    report = evaluate_candidate(tiny_network(0), tiny_network(1), tiny_config(baseline_pairs=0), seed=0)

    assert report.baselines == {}
    assert len(report.games) == 2


def test_evaluation_does_not_change_the_networks() -> None:
    candidate, best = tiny_network(0), tiny_network(1)
    before = [p.clone() for p in candidate.parameters()] + [p.clone() for p in best.parameters()]

    evaluate_candidate(candidate, best, tiny_config(), seed=0)

    after = list(candidate.parameters()) + list(best.parameters())
    assert all(torch.equal(b, a) for b, a in zip(before, after, strict=True))
    assert not candidate.training and not best.training
