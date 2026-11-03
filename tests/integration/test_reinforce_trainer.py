import torch

from chess_reinforce.training.reinforce_trainer import run_iteration, setup, train
from chess_reinforce.training.training_config import TrainConfig


def small_config(tmp_path, **overrides) -> TrainConfig:
    settings = dict(
        iterations=3,
        games_per_iteration=4,
        max_plies=40,
        eval_every=1,
        eval_pairs=1,
        checkpoint_every=2,
        output_dir=tmp_path,
    )
    return TrainConfig(**(settings | overrides))


def test_train_writes_config_checkpoints_and_logs(tmp_path):
    run_dir = train(small_config(tmp_path))
    names = {path.name for path in run_dir.iterdir()}
    assert "config.json" in names
    assert {"checkpoint_0002.pt", "checkpoint_0003.pt"} <= names
    assert any(name.startswith("events.out.tfevents") for name in names)


def test_every_game_is_counted_once(tmp_path):
    config = small_config(tmp_path)
    stats = run_iteration(0, setup(config), config)
    assert stats.wins + stats.draws + stats.losses + stats.unfinished == config.games_per_iteration


def test_all_truncated_batch_is_skipped(tmp_path):
    config = small_config(tmp_path, max_plies=10)
    stats = run_iteration(0, setup(config), config)
    assert stats.skipped and stats.loss is None


def test_decisive_batch_updates_weights(tmp_path):
    config = small_config(tmp_path, max_plies=400, games_per_iteration=8)
    session = setup(config)
    before = [p.detach().clone() for p in session.network.parameters()]
    for iteration in range(20):
        if not run_iteration(iteration, session, config).skipped:
            break
    else:
        raise AssertionError("no decisive game in 20 iterations")
    after = list(session.network.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after, strict=True))
