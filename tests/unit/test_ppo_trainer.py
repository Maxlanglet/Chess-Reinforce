import chess
import pytest
import torch

from chess_reinforce.agents.factory import build_agent
from chess_reinforce.training.opponent_pool import OpponentPool
from chess_reinforce.training.ppo_trainer import bootstrap_last_value, run_iteration, train
from chess_reinforce.training.rollout import collect_games
from chess_reinforce.training.session import create_session, load_initial_weights, save_checkpoint
from chess_reinforce.training.training_config import PPOConfig, SelfPlayConfig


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


def test_rollout_keeps_one_outcome_and_length_per_game(tmp_path):
    config = small_config(tmp_path, games_per_iteration=4)
    session = create_session(config, "actor_critic")
    rollout = collect_games(session.network, iteration=0, config=config, device=session.device)
    assert len(rollout.outcomes) == len(rollout.lengths) == config.games_per_iteration
    assert sum(rollout.lengths) == rollout.num_positions


def test_bootstrap_uses_critic_only_when_truncated():
    values = torch.tensor([0.1, 0.4, 0.7])
    assert bootstrap_last_value(values, truncated=True) == pytest.approx(0.7)
    assert bootstrap_last_value(values, truncated=False) == 0.0


def small_self_play_config(tmp_path, **overrides) -> SelfPlayConfig:
    return SelfPlayConfig(**(small_config(tmp_path).model_dump() | overrides))


def test_all_truncated_batch_still_updates(tmp_path):
    config = small_config(tmp_path, max_plies=10)
    session = create_session(config, "actor_critic")
    before = [p.detach().clone() for p in session.network.parameters()]
    stats = run_iteration(0, session, config)
    assert stats.epochs_run >= 1
    assert any(not torch.equal(b, a) for b, a in zip(before, session.network.parameters(), strict=True))


def test_update_changes_weights_and_reports_diagnostics(tmp_path):
    config = small_config(tmp_path, games_per_iteration=8)
    session = create_session(config, "actor_critic")
    before = [p.detach().clone() for p in session.network.parameters()]
    stats = run_iteration(0, session, config)
    assert any(not torch.equal(b, a) for b, a in zip(before, session.network.parameters(), strict=True))
    assert 1 <= stats.epochs_run <= config.ppo_epochs
    assert {"approx_kl", "clip_fraction", "explained_variance", "value_loss", "grad_norm"} <= set(stats.diagnostics)


def test_self_play_game_gives_two_opposite_trajectories(tmp_path):
    config = small_self_play_config(tmp_path, games_per_iteration=1, self_play_prob=1.0)
    session = create_session(config, "actor_critic")
    pool = OpponentPool(config, session.run_dir, session.device)
    rollout = collect_games(session.network, iteration=0, config=config, device=session.device, pool=pool)

    assert len(rollout.lengths) == 2
    assert rollout.outcomes[0] == -rollout.outcomes[1]
    assert rollout.num_positions == rollout.total_plies
    assert set(rollout.results) == {"self"}


def test_every_game_is_recorded_once_per_opponent(tmp_path):
    config = small_self_play_config(tmp_path, games_per_iteration=6, self_play_prob=0.5, pool_baselines=("random",))
    session = create_session(config, "actor_critic")
    pool = OpponentPool(config, session.run_dir, session.device)
    rollout = collect_games(session.network, iteration=0, config=config, device=session.device, pool=pool)
    assert sum(result.games for result in rollout.results.values()) == config.games_per_iteration


def test_warm_start_copies_checkpoint_weights(tmp_path):
    config = small_config(tmp_path)
    source = create_session(config, "actor_critic")
    path = save_checkpoint(source, 1)
    target = create_session(small_config(tmp_path, seed=1), "actor_critic")
    load_initial_weights(target, path)
    for a, b in zip(source.network.parameters(), target.network.parameters(), strict=True):
        assert torch.equal(a, b)


def test_self_play_training_runs_end_to_end(tmp_path):
    config = small_self_play_config(tmp_path, iterations=3, pool_baselines=("random",), eval_opening_plies=2)
    run_dir = train(config)
    assert (run_dir / "checkpoint_0003.pt").exists()
