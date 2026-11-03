import chess
import torch

from chess_reinforce.agents.factory import build_agent
from chess_reinforce.training.ppo_trainer import run_iteration, train
from chess_reinforce.training.rollout import collect_games
from chess_reinforce.training.session import create_session
from chess_reinforce.training.training_config import PPOConfig


def small_config(tmp_path, **overrides) -> PPOConfig:
    settings = dict(
        iterations=3,
        games_per_iteration=4,
        max_plies=40,
        channels=16,
        num_layers=2,
        minibatch_size=32,
        eval_every=1,
        eval_pairs=1,
        checkpoint_every=2,
        output_dir=tmp_path,
    )
    return PPOConfig(**(settings | overrides))


def test_train_writes_config_checkpoints_and_logs(tmp_path):
    run_dir = train(small_config(tmp_path))
    names = {path.name for path in run_dir.iterdir()}
    assert "config.json" in names
    assert {"checkpoint_0002.pt", "checkpoint_0003.pt"} <= names
    assert any(name.startswith("events.out.tfevents") for name in names)
    checkpoint = torch.load(run_dir / "checkpoint_0003.pt", weights_only=True)
    assert checkpoint["model"] == "actor_critic"
    assert checkpoint["iteration"] == 3


def test_checkpoint_loads_as_playable_agent(tmp_path):
    run_dir = train(small_config(tmp_path, iterations=1))
    agent = build_agent(f"policy:{run_dir / 'checkpoint_0001.pt'}", seed=0, device=torch.device("cpu"))
    board = chess.Board()
    assert agent.select_action(board) in board.legal_moves


def test_all_truncated_batch_is_skipped(tmp_path):
    config = small_config(tmp_path, max_plies=10)
    stats = run_iteration(0, create_session(config, "actor_critic"), config)
    assert stats.skipped
    assert stats.diagnostics == {}

def test_rollout_keeps_one_outcome_and_length_per_game(tmp_path):
    config = small_config(tmp_path, games_per_iteration=4)
    session = create_session(config, "actor_critic")
    rollout = collect_games(session.network, iteration=0, config=config, device=session.device)
    assert len(rollout.outcomes) == len(rollout.lengths) == config.games_per_iteration
    assert sum(rollout.lengths) == rollout.num_positions

def test_decisive_batch_updates_weights_and_reports_diagnostics(tmp_path):
    config = small_config(tmp_path, max_plies=400, games_per_iteration=8)
    session = create_session(config, "actor_critic")
    before = [p.detach().clone() for p in session.network.parameters()]
    for iteration in range(20):
        stats = run_iteration(iteration, session, config)
        if not stats.skipped:
            break
    else:
        raise AssertionError("no decisive game in 20 iterations")
    after = list(session.network.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after, strict=True))
    assert 1 <= stats.epochs_run <= config.ppo_epochs
    assert {"approx_kl", "clip_fraction", "explained_variance", "value_loss", "grad_norm"} <= set(stats.diagnostics)
