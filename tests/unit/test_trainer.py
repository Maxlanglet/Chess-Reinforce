from pathlib import Path

import chess
import pytest
import torch
from sample_datasets import make_dataset

from chess_reinforce.agents.factory import build_agent
from chess_reinforce.evaluation.match import MatchResult
from chess_reinforce.game import GameRecord
from chess_reinforce.training import trainer
from chess_reinforce.training.alphazero_config import AlphaZeroConfig, load_config
from chess_reinforce.training.gating import EvaluationReport
from chess_reinforce.training.replay_buffer import MixedBatchSource
from chess_reinforce.training.self_play_workers import SelfPlayPool
from chess_reinforce.training.trainer import SelfPlayStats, build_batch_source, build_network, game_seed, train

CPU = torch.device("cpu")

SMOKE = """
iterations = 2
steps_per_iteration = 2

[network]
channels = 8
num_layers = 1

[mcts]
num_simulations = 4

[self_play]
games_per_iteration = 2
max_plies = 12
sampling_plies = 4

[buffer]
capacity = 100
min_size = 8

[learner]
batch_size = 8
warmup_steps = 1

[evaluation]
every = 1
pairs = 1
num_simulations = 4
opening_plies = 2
baseline_pairs = 1
"""


def smoke(tmp_path: Path, *overrides: str) -> tuple[AlphaZeroConfig, Path]:
    source = tmp_path / "smoke.toml"
    source.write_text(SMOKE)
    return load_config(source, [f'output_dir="{(tmp_path / "runs").as_posix()}"', *overrides]), source


def load(path: Path) -> dict:
    return torch.load(path, map_location=CPU, weights_only=True)


# End to end


def test_smoke_run_writes_everything(tmp_path: Path) -> None:
    run_dir = train(*smoke(tmp_path), device=CPU)

    assert (run_dir / "config.toml").exists()
    assert (run_dir / "config.resolved.json").exists()
    assert (run_dir / "games" / "iteration_0001.pgn").read_text().count("[Event ") == 2
    assert any(run_dir.glob("events.out.tfevents*"))
    assert load(run_dir / "checkpoint_0002.pt")["steps_done"] == 4  # 2 iterations x 2 steps


def test_checkpoint_plays_as_an_mcts_agent(tmp_path: Path) -> None:
    run_dir = train(*smoke(tmp_path), device=CPU)
    agent = build_agent(f"mcts:{run_dir / 'checkpoint_0002.pt'}@4", seed=0, device=CPU)
    board = chess.Board()

    assert agent.select_action(board) in board.legal_moves


def test_no_training_until_the_buffer_reaches_min_size(tmp_path: Path) -> None:
    run_dir = train(*smoke(tmp_path, "buffer.min_size=100"), device=CPU)  # 2 iterations x 2 games x <= 12 plies < 100

    assert load(run_dir / "checkpoint_0002.pt")["steps_done"] == 0


def test_warm_start_loads_the_checkpoint_weights(tmp_path: Path) -> None:
    run_dir = train(*smoke(tmp_path), device=CPU)
    checkpoint = run_dir / "checkpoint_0002.pt"
    config, _ = smoke(tmp_path, f'init_checkpoint="{checkpoint.as_posix()}"', "seed=123")

    network = build_network(config, CPU)

    saved = load(checkpoint)["network"]
    assert all(torch.equal(saved[name], value) for name, value in network.state_dict().items())


# Supervised mix


def test_build_batch_source_without_a_mix_is_the_buffer(tmp_path: Path) -> None:
    config, _ = smoke(tmp_path)
    buffer = trainer.ReplayBuffer(config.buffer.capacity)

    assert build_batch_source(config, buffer) is buffer


def test_build_batch_source_with_a_mix_wraps_the_dataset(tmp_path: Path, records) -> None:
    dataset_dir = make_dataset(tmp_path / "data", records, shard_size=10)
    config, _ = smoke(tmp_path, f'supervised_mix.directory="{dataset_dir.as_posix()}"')
    buffer = trainer.ReplayBuffer(config.buffer.capacity)

    source = build_batch_source(config, buffer)

    assert isinstance(source, MixedBatchSource)
    assert source.fraction == config.supervised_mix.fraction


def test_finetune_run_with_a_supervised_mix_trains(tmp_path: Path, records) -> None:
    dataset_dir = make_dataset(tmp_path / "data", records, shard_size=10)
    run_dir = train(*smoke(tmp_path, f'supervised_mix.directory="{dataset_dir.as_posix()}"', "buffer.min_size=8"), device=CPU)

    assert load(run_dir / "checkpoint_0002.pt")["steps_done"] == 4  # the mix never blocks training the way an empty buffer does


# Self-play statistics


def record(outcome: chess.Outcome | None, plies: int = 10) -> GameRecord:
    return GameRecord(moves=(chess.Move.null(),) * plies, outcome=outcome, truncated=outcome is None)


def test_self_play_stats_count_results_and_endings() -> None:
    records = [
        record(chess.Outcome(chess.Termination.CHECKMATE, chess.WHITE)),
        record(chess.Outcome(chess.Termination.STALEMATE, None)),
        record(chess.Outcome(chess.Termination.THREEFOLD_REPETITION, None)),
        record(None, plies=30),
    ]

    stats = SelfPlayStats.from_records(records, seconds=2.0)
    metrics = stats.as_metrics()

    assert (stats.white_wins, stats.black_wins, stats.draws, stats.unfinished) == (1, 0, 2, 1)
    assert stats.draw_rate == pytest.approx(0.5)
    assert stats.zero_z_rate == pytest.approx(0.75)
    assert metrics["self_play/game_length"] == pytest.approx(15.0)
    assert metrics["self_play/end/checkmate"] == 1.0
    assert metrics["self_play/end/max_plies"] == 1.0
    assert metrics["self_play/end/fifty_moves"] == 0.0  # logged even when absent


def test_game_seeds_are_reproducible_and_distinct() -> None:
    seeds = [game_seed(0, iteration, game) for iteration in range(3) for game in range(50)]

    assert len(set(seeds)) == len(seeds)
    assert seeds == [game_seed(0, iteration, game) for iteration in range(3) for game in range(50)]
    assert game_seed(1, 0, 0) != game_seed(0, 0, 1000)


def fixed_result(wins: int, losses: int, anchor_wins: int | None = None, anchor_losses: int | None = None):
    def evaluate(candidate, best, config, seed, anchor=None) -> EvaluationReport:
        anchor_result = None
        if anchor is not None and anchor_wins is not None:
            anchor_result = MatchResult("candidate", "anchor", wins=anchor_wins, losses=anchor_losses or 0)
        return EvaluationReport(gate=MatchResult("candidate", "best", wins=wins, losses=losses), anchor=anchor_result)

    return evaluate


def same_weights(a: dict, b: dict) -> bool:
    return all(torch.equal(a[name], b[name]) for name in a)


def test_winning_candidate_becomes_best(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trainer, "evaluate_candidate", fixed_result(wins=2, losses=0))
    run_dir = train(*smoke(tmp_path, "evaluation.gating=true"), device=CPU)

    best = load(run_dir / "best.pt")
    assert best["iteration"] == 2
    assert same_weights(best["network"], load(run_dir / "checkpoint_0002.pt")["network"])


def test_losing_candidate_leaves_best_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trainer, "evaluate_candidate", fixed_result(wins=0, losses=2))
    config, source = smoke(tmp_path, "evaluation.gating=true")
    run_dir = train(config, source, device=CPU)

    best = load(run_dir / "best.pt")
    assert best["iteration"] == 0
    assert same_weights(best["network"], build_network(config, CPU).state_dict())  # the initial weights
    assert load(run_dir / "checkpoint_0002.pt")["steps_done"] == 4  # the candidate kept training


def test_self_play_uses_best_not_the_candidate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trainer, "evaluate_candidate", fixed_result(wins=0, losses=2))
    players = []
    original = trainer.run_self_play

    def spy(network, config, iteration, pool=None):
        players.append(network)
        return original(network, config, iteration, pool)

    monkeypatch.setattr(trainer, "run_self_play", spy)
    config, source = smoke(tmp_path, "evaluation.gating=true")
    train(config, source, device=CPU)

    initial = build_network(config, CPU).state_dict()
    assert all(player is players[0] for player in players)
    assert same_weights(players[0].state_dict(), initial)  # never promoted, so never trained


def test_without_gating_the_latest_network_always_plays(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trainer, "evaluate_candidate", fixed_result(wins=0, losses=2))
    run_dir = train(*smoke(tmp_path, "evaluation.gating=false"), device=CPU)
    assert load(run_dir / "best.pt")["iteration"] == 2


def test_one_pass_alone_does_not_promote_with_consecutive_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results = [fixed_result(wins=2, losses=0), fixed_result(wins=0, losses=2)]  # pass, then fail
    calls = iter(results * 2)
    monkeypatch.setattr(trainer, "evaluate_candidate", lambda *args, **kwargs: next(calls)(*args, **kwargs))
    config, source = smoke(tmp_path, "evaluation.gating=true", "evaluation.consecutive_passes=2", "iterations=4")
    run_dir = train(config, source, device=CPU)

    assert load(run_dir / "best.pt")["iteration"] == 0  # the pass was never followed by a second one


def test_two_consecutive_passes_promote(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trainer, "evaluate_candidate", fixed_result(wins=2, losses=0, anchor_wins=2, anchor_losses=0))
    run_dir = train(*smoke(tmp_path, "evaluation.gating=true", "evaluation.consecutive_passes=2", "iterations=2"), device=CPU)
    # iterations=2 gives 2 evaluations, both passing: promotion needs the counter to reach 2

    assert load(run_dir / "best.pt")["iteration"] == 2


def test_a_candidate_losing_to_the_anchor_is_never_promoted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trainer, "evaluate_candidate", fixed_result(wins=2, losses=0, anchor_wins=0, anchor_losses=2))
    run_dir = train(*smoke(tmp_path, "evaluation.gating=true"), device=CPU)

    assert load(run_dir / "best.pt")["iteration"] == 0  # 100% vs best but 0% vs the iteration-0 net


def test_evaluation_games_are_saved(tmp_path: Path) -> None:
    run_dir = train(*smoke(tmp_path), device=CPU)

    assert (run_dir / "best.pt").exists()
    assert (run_dir / "games" / "eval_0001.pgn").read_text().count("[Event ") == 2 + 2 * 3  # gate pair + anchor pair + 2 baseline pairs


def test_worker_pool_plays_reproducible_games() -> None:
    config = AlphaZeroConfig.model_validate({"network": {"channels": 8, "num_layers": 1}, "mcts": {"num_simulations": 4}, "self_play": {"games_per_iteration": 3, "max_plies": 10, "workers": 2}})
    network = build_network(config, CPU).eval()
    seeds = [game_seed(config.seed, 0, index) for index in range(3)]

    with SelfPlayPool(config, CPU) as pool:
        first, mean_batch = pool.play(network, seeds)
        second, _ = pool.play(network, seeds)

    assert len(first) == 3
    assert [game.record for game in first] == [game.record for game in second]
    assert 1.0 <= mean_batch <= 2.0  # worker 0 plays 2 games, worker 1 plays 1


def test_training_runs_with_workers(tmp_path: Path) -> None:
    run_dir = train(*smoke(tmp_path, "self_play.workers=2"), device=CPU)
    assert (run_dir / "checkpoint_0002.pt").exists()
