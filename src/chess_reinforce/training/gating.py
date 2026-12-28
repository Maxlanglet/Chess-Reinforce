import time
from dataclasses import dataclass, field
from pathlib import Path

from chess_reinforce.agents.material_agent import MaterialAgent
from chess_reinforce.agents.mcts_agent import MCTSAgent
from chess_reinforce.agents.random_agent import RandomAgent
from chess_reinforce.algorithms.evaluator import NetworkEvaluator
from chess_reinforce.evaluation.match import MatchResult, PlayedGame, play_match
from chess_reinforce.game import record_to_pgn
from chess_reinforce.models.alphazero_network import AlphaZeroNetwork
from chess_reinforce.training.alphazero_config import AlphaZeroConfig

CANDIDATE = "candidate"


def match_metrics(prefix: str, result: MatchResult) -> dict[str, float]:
    return {
        f"{prefix}/score": result.score,
        f"{prefix}/wins": float(result.wins),
        f"{prefix}/draws": float(result.draws),
        f"{prefix}/losses": float(result.losses),
        f"{prefix}/unfinished": float(result.unfinished),
    }


@dataclass(frozen=True)
class EvaluationReport:
    gate: MatchResult  # candidate vs best
    anchor: MatchResult | None = None  # candidate vs the iteration-0 network, when an anchor was played
    baselines: dict[str, MatchResult] = field(default_factory=dict)
    games: list[PlayedGame] = field(default_factory=list)
    seconds: float = 0.0

    def as_metrics(self) -> dict[str, float]:
        metrics = match_metrics("eval/best", self.gate)
        if self.anchor is not None:
            metrics |= match_metrics("eval/anchor", self.anchor)
        for label, result in self.baselines.items():
            metrics |= match_metrics(f"eval/{label}", result)
        return metrics | {"time/eval_seconds": self.seconds}


def should_promote(gate: MatchResult, threshold: float, anchor: MatchResult | None = None, anchor_threshold: float = 0.5) -> bool:
    """The candidate must beat best, and hold its ground against the fixed anchor (the iteration-0 network)."""
    if gate.score < threshold:
        return False

    return anchor is None or anchor.score >= anchor_threshold


def mcts_agent(network: AlphaZeroNetwork, config: AlphaZeroConfig, seed: int) -> MCTSAgent:
    """No Dirichlet noise and temperature 0: MCTSAgent always plays its most visited move."""
    mcts_config = config.mcts.model_copy(update={"num_simulations": config.evaluation.num_simulations})
    return MCTSAgent(NetworkEvaluator(network), mcts_config, seed)


def evaluate_candidate(
    candidate: AlphaZeroNetwork,
    best: AlphaZeroNetwork,
    config: AlphaZeroConfig,
    seed: int,
    anchor: AlphaZeroNetwork | None = None,
) -> EvaluationReport:
    """Candidate vs best decides promotion; the anchor (iteration-0 weights) detects drift; random and material give an absolute reference."""
    start = time.perf_counter()
    candidate.eval()
    best.eval()
    settings = config.evaluation
    max_plies = config.self_play.max_plies
    agent = mcts_agent(candidate, config, seed)

    gate, games = play_match(
        agent,
        mcts_agent(best, config, seed),
        settings.pairs,
        max_plies,
        agent_label=CANDIDATE,
        opponent_label="best",
        seed=seed,  # fresh openings at every evaluation
        opening_plies=settings.opening_plies,
    )

    anchor_result: MatchResult | None = None
    if anchor is not None:
        anchor.eval()
        anchor_result, anchor_games = play_match(
            agent,
            mcts_agent(anchor, config, seed),
            settings.pairs,
            max_plies,
            agent_label=CANDIDATE,
            opponent_label="anchor",
            seed=seed,
            opening_plies=settings.opening_plies,
        )
        games += anchor_games

    baselines: dict[str, MatchResult] = {}
    if settings.baseline_pairs:
        opponents = {"random": RandomAgent(config.seed), "material": MaterialAgent(seed=config.seed)}
        for label, opponent in opponents.items():
            result, played = play_match(
                agent,
                opponent,
                settings.baseline_pairs,
                max_plies,
                agent_label=CANDIDATE,
                opponent_label=label,
                seed=config.seed,  # the same openings every evaluation, so the curves compare networks, not openings
                opening_plies=settings.opening_plies,
            )
            baselines[label] = result
            games += played

    return EvaluationReport(gate, anchor_result, baselines, games, time.perf_counter() - start)


def save_eval_games(path: Path, games: list[PlayedGame]) -> None:
    with path.open("w") as file:
        for game in games:
            print(record_to_pgn(game.record, game.white, game.black, game.opening), file=file, end="\n\n")
