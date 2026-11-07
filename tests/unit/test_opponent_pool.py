from pathlib import Path

import torch

from chess_reinforce.agents.policy_agent import PolicyAgent
from chess_reinforce.models.actor_critic import ActorCriticNetwork
from chess_reinforce.training.opponent_pool import OpponentPool
from chess_reinforce.training.session import create_session, save_checkpoint
from chess_reinforce.training.training_config import SelfPlayConfig

CPU = torch.device("cpu")


def config(tmp_path, **overrides) -> SelfPlayConfig:
    return SelfPlayConfig(**({"output_dir": tmp_path, "channels": 16, "num_layers": 2} | overrides))


def learner() -> PolicyAgent:
    return PolicyAgent(ActorCriticNetwork(channels=16, num_layers=2), seed=0)


def touch_checkpoints(directory: Path, iterations: list[int]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for iteration in iterations:
        (directory / f"checkpoint_{iteration:04d}.pt").touch()


def test_empty_pool_falls_back_to_self(tmp_path):
    pool = OpponentPool(config(tmp_path, self_play_prob=0.0), tmp_path, CPU)
    assert pool.sample(learner(), seed=0).is_self


def test_same_seed_same_opponent(tmp_path):
    pool = OpponentPool(config(tmp_path, self_play_prob=0.5, pool_baselines=("random", "material")), tmp_path, CPU)
    agent = learner()
    first = [pool.sample(agent, seed).label for seed in range(30)]
    second = [pool.sample(agent, seed).label for seed in range(30)]
    assert first == second
    assert {"self", "random", "material"} <= set(first)


def test_only_the_latest_checkpoints_are_kept(tmp_path):
    touch_checkpoints(tmp_path, [50 * i for i in range(1, 11)])
    pool = OpponentPool(config(tmp_path, pool_size=3), tmp_path, CPU)
    assert [path.name for path in pool.checkpoints()] == ["checkpoint_0400.pt", "checkpoint_0450.pt", "checkpoint_0500.pt"]


def test_current_run_comes_after_pool_dirs(tmp_path):
    old_run, current_run = tmp_path / "z_old", tmp_path / "a_current"  # names sort the "wrong" way on purpose
    touch_checkpoints(old_run, [500])
    touch_checkpoints(current_run, [50])
    pool = OpponentPool(config(tmp_path, pool_dirs=(old_run,), pool_size=1), current_run, CPU)
    assert pool.checkpoints() == [current_run / "checkpoint_0050.pt"]


def test_loaded_networks_are_cached(tmp_path):
    cfg = config(tmp_path)
    session = create_session(cfg, "actor_critic")
    path = save_checkpoint(session, 1)
    pool = OpponentPool(cfg, session.run_dir, CPU)
    assert pool._network(path) is pool._network(path)
